from dataclasses import dataclass


@dataclass
class ExecutionClock:
    # Simulated physical time in seconds
    elapsed_time: float = 0.0

    def advance(self, duration: float):

        if duration < 0:
            raise ValueError("Time cannot move backwards")

        self.elapsed_time += duration

    def advance_batch(self, shots: int, shot_time: float):

        if shots < 0 or shot_time < 0:
            raise ValueError("Invalid batch duration")

        self.advance(shots * shot_time)


@dataclass
class CalibrationTiming:
    # Measured calibration computation (seconds)
    time_detector_processing: float = 0.0
    time_gradient: float = 0.0
    time_adam: float = 0.0

    # Hardware control update latency (seconds)
    time_power_420_update: float = 0.0
    time_power_1015_update: float = 0.0
    time_detuning_update: float = 0.0

    time_gradient_uncertainty: float = 0.0
    time_software_control_application: float = 0.0
    time_stim_circuit_rebuild: float = 0.0
    time_matching_decoder_build: float = 0.0

    def processing_time(self):
        """Measured computation eligible for inclusion in the modeled clock."""
        return (
            self.time_detector_processing
            + self.time_gradient
            + self.time_gradient_uncertainty
            + self.time_adam
        )


def syndrome_round_time(locs, config):

    total_time = 0.0

    for t in range(locs.stage_num):
        # Time spent performing parallel two-qubit gates
        if locs.light[t]:
            total_time += config.gate_block_time(t)

        # Identify atoms that move during this stage
        moved_data, moved_x, moved_z = locs.moved_atoms(t)

        if len(moved_data) + len(moved_x) + len(moved_z) > 0:
            # Parallel movement duration is determined
            # by the longest movement distance
            distance = max(edge.distance() for edge in locs.moved_edges(t))

            total_time += config.move_time(distance)

            # Transfer before and after movement
            total_time += 2 * config.time_transfer

    return total_time


def memory_shot_time(locs, config, *, shot_overhead=0.0):

    round_time = syndrome_round_time(locs, config)

    # Initial syndrome round plus additional repeated rounds
    num_rounds = 1 + config.repeat_time

    # Additional preparation, reset, and readout time applies once per shot.
    return num_rounds * round_time + shot_overhead
