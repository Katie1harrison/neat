"""
the class of 'StimNoiseSimulator' to build noise stim circuit and decoder it
"""

from concurrent.futures import ProcessPoolExecutor
from math import exp
from time import perf_counter
from typing import List, Optional, Tuple

from neat.calibration.gate_error_amplification import (
    amplified_gate_error,
)
import numpy as np
from beliefmatching import detector_error_model_to_check_matrices
import pymatching
from galois import FieldArray
from ldpc.bplsd_decoder import BpLsdDecoder
from loguru import logger
from numpy import atleast_1d, sqrt, where
from stim import (  # pylint: disable=E0611
    Circuit,
    CircuitInstruction,
    CircuitRepeatBlock,
    target_rec,
)
from tqdm import tqdm

from neat.decoder.config import AtomDecoderConfig
from neat.grid import AtomLocations
from neat.scheduler import CodeLayout, Qubit, Schedule


_GLOBAL_DECODER = None
_GLOBAL_OBS = None


def _init_decoder_worker(check_matrix, observables_matrix, priors):
    """Initializer: run once per worker process."""
    global _GLOBAL_DECODER, _GLOBAL_OBS

    _GLOBAL_OBS = observables_matrix
    _GLOBAL_DECODER = BpLsdDecoder(
        check_matrix,
        channel_probs=priors,
        max_iter=20,
        lsd_order=14,
        bp_method="product_sum",
        lsd_method="lsd_cs",
        schedule="serial",
    )


def _decode_batch_worker(args):
    """Decode a batch of shots using the per-process global decoder."""
    syndrome_slice, actual_slice = args

    global _GLOBAL_DECODER, _GLOBAL_OBS
    bplsd = _GLOBAL_DECODER
    observables_matrix = _GLOBAL_OBS

    successful_decodes = 0
    successful_decodes_logical = 0

    # Loop over shots in this chunk
    for i in range(syndrome_slice.shape[0]):
        corr = bplsd.decode(syndrome_slice[i])
        parity = (observables_matrix @ corr) % 2

        # word success
        if (parity == actual_slice[i]).all():
            successful_decodes += 1

        # logical success per observable
        successful_decodes_logical += (parity == actual_slice[i]).sum()

    return successful_decodes, successful_decodes_logical


class AtomMemoryStimSimulator:
    """A simulator to simulate stim noisy circuit and decoder
    to protect memory logic state|0>"""

    def __init__(
        self,
        layout: CodeLayout,
        logical_ops: FieldArray,
        config: Optional[AtomDecoderConfig] = None,
    ) -> None:
        """Initialize the simulator for a given code layout and logical operators."""

        # there are two different kind of return type
        # for qldpc.CSSCode.get_logical_ops()
        # one shape is (2,k,2*n) in older version (before 0.0.21)
        # one shape is (2*k,2*n) in newest version
        # here we only consider the first case and
        # add check func to handle the second case
        self.layout: CodeLayout = layout

        self.z_operators = self._extract_z_operators(logical_ops)
        self.config: AtomDecoderConfig = config or AtomDecoderConfig()
        self.schedule: Optional[Schedule] = None
        self.locs: Optional[AtomLocations] = None

        self.circuit: Optional[Circuit] = None
        self.matching_decoder_build_wall_time = 0.0

        logger.debug(
            "Initialized StimNoiseSimulator with {} qubits",
            self.layout.num_qubits,
        )

    def _extract_z_operators(self, operators: FieldArray) -> FieldArray:
        if len(operators.shape) == 2:
            double_k, double_n = operators.shape
            return operators.reshape(2, double_k // 2, double_n)[1]
        elif len(operators.shape) == 3:
            return operators[1]
        else:
            raise ValueError(f"a wrong operators with shape={len(operators.shape)}")

    def _initialize_circuit(self) -> None:
        """
        initial the data qubit in |0>
        """
        self.circuit = Circuit()
        self.circuit.append("R", self.layout.data_qubits)
        self.circuit.append(
            "X_ERROR",
            self.layout.data_qubits,
            self.config.error_reset,
        )
        # x error for fail to reset the state of data qubits

        self.circuit.append("R", self.layout.ancillas)
        self.circuit.append("TICK")

    def _get_single_two_qubit_error(self):

        # Three-parameter coupled Rydberg noise model
        if self.config.coupled_rydberg_model is not None:
            return float(
                self.config.coupled_rydberg_model.two_qubit_errors(
                    np.asarray(self.config.rydberg_optimal_controls)
                )
            )

        if self.config.rydberg_model is not None:
            return self.config.rydberg_model.two_qubit_error()

        return self.config.error_2q

    def _get_two_qubit_error(self, stage):

        single_error = self._get_single_two_qubit_error()

        depth = self.config.depth_for_stage(stage)

        if depth == 1:
            return single_error

        model = self.config.coupled_rydberg_model

        if model is None:
            raise ValueError("Amplification requires the coupled Rydberg model")

        return amplified_gate_error(
            single_gate_error=single_error,
            baseline_error=model.baseline_error,
            depth=depth,
        )

    def _build_syndrome_measurement_circuit(self, circuit: Circuit) -> None:
        """Construct the stabilizer measurement portion of the circuit."""

        def apply_idle(idle_time, idle_qubits):
            p_x = 0.25 * (1 - exp(-idle_time * 1.0 / self.config.t2))
            p_y = p_x
            p_z = 0.5 * (1 - exp(-idle_time * 1.0 / self.config.t2)) - p_x
            circuit.append("PAULI_CHANNEL_1", idle_qubits, (p_x, p_y, p_z))

        def apply_move_error(moved_qubits: List[Qubit], move_time: float):
            # add transfer error
            circuit.append(
                "DEPOLARIZE1",
                moved_qubits,
                self.config.error_transfer,
            )

            apply_idle(
                move_time + 2 * self.config.time_transfer,
                self.layout.all_qubits,
            )

            circuit.append(
                "DEPOLARIZE1",
                moved_qubits,
                self.config.error_transfer,
            )

        circuit.append("H", self.layout.x_ancillas)
        circuit.append("TICK")

        for t in range(self.locs.stage_num):
            # apply gate
            if self.locs.light[t]:
                layer = self.schedule[t]

                active_qubits = layer.qubits
                idle_qubits = set(self.layout.all_qubits)
                idle_qubits.difference_update(active_qubits)

                circuit.append("CX", active_qubits)
                error_2q = self._get_two_qubit_error(t)

                circuit.append(
                    "DEPOLARIZE2",
                    active_qubits,
                    error_2q,
                )

                # Spectator Rydberg excitation errors
                if idle_qubits:
                    circuit.append(
                        "DEPOLARIZE1",
                        sorted(idle_qubits),
                        self.config.spectator_block_error(t),
                    )
                ######

                apply_idle(
                    self.config.gate_block_time(t),
                    self.layout.all_qubits,
                )
                circuit.append("TICK")

            # moved qubit
            moved_data, moved_x, moved_z = self.locs.moved_atoms(t)
            moved_qubits = (
                [self.layout.data_qubits[q] for q in moved_data]
                + [self.layout.x_ancillas[a] for a in moved_x]
                + [self.layout.z_ancillas[b] for b in moved_z]
            )
            if len(moved_qubits) == 0:
                continue
            apply_move_error(
                moved_qubits=moved_qubits,
                move_time=self.config.move_time(
                    max([edge.distance() for edge in self.locs.moved_edges(t)])
                ),
            )

        circuit.append("H", self.layout.x_ancillas)
        circuit.append("TICK")

        circuit.append("X_ERROR", self.layout.ancillas, self.config.error_measure)
        circuit.append("MR", self.layout.ancillas)

        circuit.append("X_ERROR", self.layout.ancillas, self.config.error_measure)

    def _add_z_detectors(self, circuit: Circuit) -> None:
        """Append only Z detectors to ``circuit``."""
        detector_shift = 0
        z_detector_flag = 0

        for ancilla in self.layout.ancillas[::-1]:
            detector_shift -= 1
            if ancilla in self.layout.z_ancillas:
                local_index = (
                    self.layout.num_x_ancilla - 1 - ancilla % self.layout.num_x_ancilla
                )
                circuit.append(
                    "DETECTOR",
                    [target_rec(detector_shift)],
                    [z_detector_flag, local_index, 0],
                )
                # Problem: check the z_detector_flag here

    def _add_zx_detectors(self, circuit: Circuit) -> None:
        """Append both Z and X detectors to ``circuit``."""
        detector_shift = 0
        for ancilla in self.layout.ancillas[::-1]:
            detector_shift -= 1
            if ancilla in self.layout.z_ancillas:
                z_detector_flag = 0
                local_index = (
                    self.layout.num_z_ancilla - 1 - ancilla % self.layout.num_z_ancilla
                )
                circuit.append(
                    "DETECTOR",
                    [
                        target_rec(detector_shift),
                        target_rec(detector_shift - self.layout.num_ancilla),
                    ],
                    [z_detector_flag, local_index, 0],
                )
            elif ancilla in self.layout.x_ancillas:
                x_detector_flag = 1
                local_index = (
                    self.layout.num_x_ancilla - 1 - ancilla % self.layout.num_x_ancilla
                )
                circuit.append(
                    "DETECTOR",
                    [
                        target_rec(detector_shift),
                        target_rec(detector_shift - self.layout.num_ancilla),
                    ],
                    [x_detector_flag, local_index, 0],
                )

    def _build_repeat_block(self) -> Circuit:
        repeat_block = Circuit()
        repeat_block.append("TICK")
        self._build_syndrome_measurement_circuit(circuit=repeat_block)
        repeat_block.append("SHIFT_COORDS", [], [0, 0, 1])

        self._add_zx_detectors(circuit=repeat_block)

        return repeat_block

    def _add_data_measurements(self, circuit: Circuit):
        # measure all data qubits
        circuit.append(
            "X_ERROR",
            self.layout.data_qubits,
            self.config.error_measure,
        )
        circuit.append("M", self.layout.data_qubits)

        detector_shift_list = [
            (-self.layout.num_qubits + i) for i in range(self.layout.num_qubits)
        ]
        for i, qubit in enumerate(self.layout.all_qubits):
            if qubit in self.layout.z_ancillas:
                record_targets = [target_rec(detector_shift_list[i])]

                # one stabilizer check - many data qubits
                relate_data_qubits = self.schedule.related_qubits(qubit)
                for check_qubit in relate_data_qubits:
                    record_targets.append(
                        target_rec(
                            detector_shift_list[
                                self.layout.all_qubits.index(check_qubit)
                            ]
                        )
                    )
                local_index = (
                    self.layout.num_z_ancilla - 1 - qubit % self.layout.num_z_ancilla
                )
                z_detector_flag = 0
                circuit.append(
                    "DETECTOR",
                    record_targets,
                    [z_detector_flag, local_index, 1],
                )
        return detector_shift_list

    def _validate_schedule(self) -> None:
        for t, layer in enumerate(self.schedule):
            for gate in layer:
                if gate.control in self.layout.x_ancillas:
                    assert gate.target in self.layout.data_qubits
                    q = self.layout.data_qubits.index(gate.target)
                    a = self.layout.x_ancillas.index(gate.control)
                    assert (
                        self.locs.data_locations[q][t]
                        == self.locs.x_visit_locations[a][t]
                    )
                elif gate.control in self.layout.data_qubits:
                    assert gate.target in self.layout.z_ancillas
                    q = self.layout.data_qubits.index(gate.control)
                    a = self.layout.z_ancillas.index(gate.target)
                    assert (
                        self.locs.data_locations[q][t]
                        == self.locs.z_visit_locations[a][t]
                    )
                else:
                    raise ValueError(
                        f"wrong schedule, a gate {gate} not is x or z correct"
                    )

    def rebuild_circuit(self) -> None:
        """Regenerate the Stim circuit for the bound schedule and current noise."""
        if self.schedule is None or self.locs is None:
            raise ValueError("Load a schedule before building the circuit")

        logger.debug(
            f"Building circuit with {len(self.schedule)}"
            f"layers with {self.config.repeat_time}"
        )

        self._initialize_circuit()
        self._build_syndrome_measurement_circuit(circuit=self.circuit)

        self._add_z_detectors(self.circuit)

        repeat_block = self._build_repeat_block()
        self.circuit.append(CircuitRepeatBlock(self.config.repeat_time, repeat_block))

        detector_shift_list = self._add_data_measurements(circuit=self.circuit)

        for k, z_operator in enumerate(self.z_operators):
            record_targets = []
            logical_z_operator = atleast_1d(z_operator)
            data_qubits = [
                self.layout.data_qubits[j - self.layout.num_data]
                for j in where(logical_z_operator == 1)[0]
            ]
            for i, qubit in enumerate(self.layout.all_qubits):
                if qubit in data_qubits:
                    record_targets.append(target_rec(detector_shift_list[i]))
            self.circuit.append(
                CircuitInstruction("OBSERVABLE_INCLUDE", record_targets, [k])
            )

        logger.debug(
            "Finished building circuit",
        )

    def decode(self, shots: int = 1000, decoder_worker: int = 1, detector_output=None):
        if not self.circuit:
            raise ValueError("circuit is not be constructed")

        logger.debug(f"Decoding {shots} shots with {decoder_worker} worker")

        sampler = self.circuit.compile_detector_sampler()
        syndrome_matrix, actual_observables = sampler.sample(
            shots=shots,
            separate_observables=True,
        )

        if detector_output is not None:
            coordinates = self.circuit.get_detector_coordinates()

            np.savez_compressed(
                detector_output,
                detectors=syndrome_matrix,
                coordinates=np.array(
                    [coordinates[i] for i in range(syndrome_matrix.shape[1])]
                ),
                actual_observables=actual_observables,
            )

        detector_cost = syndrome_matrix.mean()

        print("Global detector cost:", detector_cost)

        # print("Syndrome matrix shape:", syndrome_matrix.shape)
        # print("Syndrome matrix type:", syndrome_matrix.dtype)
        # print("First five shots:")
        # print(syndrome_matrix[:5])

        print("Total detector events:", syndrome_matrix.sum())

        print("Events per detector:")
        print(syndrome_matrix.sum(axis=0))

        print("Shots containing detector events:")
        print(syndrome_matrix.any(axis=1).sum())

        self.matching_decoder_build_wall_time = 0.0
        build_start = perf_counter()
        model = self.circuit.detector_error_model()
        model_build_time = perf_counter() - build_start

        print("Detector coordinates:")

        for detector_id, coords in self.circuit.get_detector_coordinates().items():
            print(detector_id, coords)

        # -----------------------------------------------------------------------
        # Matching decoder fast path
        # -----------------------------------------------------------------------
        if self.config.matching_decode:
            build_start = perf_counter()
            dem = self.circuit.detector_error_model(decompose_errors=True)
            MWPM = pymatching.Matching.from_detector_error_model(dem)
            self.matching_decoder_build_wall_time = model_build_time + (
                perf_counter() - build_start
            )
            pred = MWPM.decode_batch(syndrome_matrix)

            K = model.num_observables
            ler = (pred ^ actual_observables).sum() / (shots * K)
            wer = (pred ^ actual_observables).all(axis=1).sum() / shots

            wer_std = sqrt(wer * (1 - wer) / shots)
            ler_std = sqrt(ler * (1 - ler) / (shots * K))
            return wer, ler, wer_std, ler_std

        # -----------------------------------------------------------------------
        # BP+LSD decoder path (parallelizable)
        # -----------------------------------------------------------------------
        matrices = detector_error_model_to_check_matrices(
            model,
            allow_undecomposed_hyperedges=True,
        )

        successful_decodes_word = 0
        successful_decodes_logical = 0
        K = matrices.observables_matrix.shape[0]

        # Decide whether to parallelize (avoid overhead for very small jobs)
        min_shots_for_parallel = 10_000  # tune this based on timing
        use_parallel = decoder_worker > 1 and shots >= min_shots_for_parallel

        if use_parallel:
            # ------------------ Parallel branch: ProcessPoolExecutor -------------
            target_chunks = decoder_worker * 4  # more chunks for load balance
            chunk_size = max(1, (shots + target_chunks - 1) // target_chunks)

            chunks = []
            for start in range(0, shots, chunk_size):
                end = min(start + chunk_size, shots)
                chunks.append(
                    (
                        syndrome_matrix[start:end],
                        actual_observables[start:end],
                    )
                )

            with ProcessPoolExecutor(
                max_workers=decoder_worker,
                initializer=_init_decoder_worker,
                initargs=(
                    matrices.check_matrix,
                    matrices.observables_matrix,
                    matrices.priors,
                ),
            ) as executor:
                for succ, succ_logical in executor.map(_decode_batch_worker, chunks):
                    successful_decodes_word += succ
                    successful_decodes_logical += succ_logical

        else:
            # ------------------ Sequential branch (no process overhead) ----------
            bplsd = BpLsdDecoder(
                matrices.check_matrix,
                channel_probs=matrices.priors,
                max_iter=20,
                lsd_order=14,
                bp_method="product_sum",
                lsd_method="lsd_cs",
                schedule="serial",
            )
            obs = matrices.observables_matrix

            for i in range(shots):
                corr = bplsd.decode(syndrome_matrix[i])
                parity = (obs @ corr) % 2

                if (parity == actual_observables[i]).all():
                    successful_decodes_word += 1

                successful_decodes_logical += (parity == actual_observables[i]).sum()

        # -----------------------------------------------------------------------
        # Aggregate statistics
        # -----------------------------------------------------------------------
        wer = (shots - successful_decodes_word) / shots
        ler = (shots * K - successful_decodes_logical) / (shots * K)

        logger.info("Decoded circuit: WER {:.3f}, LER {:.3f}", wer, ler)

        wer_std = sqrt(wer * (1 - wer) / shots)
        ler_std = sqrt(ler * (1 - ler) / (shots * K))

        return wer, ler, wer_std, ler_std

    def cal_rough_fid(self) -> float:
        rough_fid = 1

        assert self.locs is not None

        qubit_num = len(self.schedule.qubits)
        busy_time = [
            0 for _ in range(qubit_num)
        ]  # the time that a qubit is performing gates or atom transfers
        whole_time = 0

        for t in range(self.locs.stage_num):
            if self.locs.light[t]:
                # 2q gate
                layer = self.schedule[t]
                error_2q = self._get_two_qubit_error(t)
                rough_fid *= (1 - error_2q) ** len(layer.gates)

                active_qubit = layer.qubits
                rough_fid *= (1 - self.config.spectator_block_error(t)) ** (
                    qubit_num - len(active_qubit)
                )

                # update busy time about gate
                for q in active_qubit:
                    busy_time[q] += self.config.gate_block_time(t)

                whole_time += self.config.gate_block_time(t)

            moved_data, moved_x, moved_z = self.locs.moved_atoms(t)
            moved_qubits = (
                [self.layout.data_qubits[q] for q in moved_data]
                + [self.layout.x_ancillas[a] for a in moved_x]
                + [self.layout.z_ancillas[b] for b in moved_z]
            )

            if len(moved_qubits) == 0:
                continue
            move_time = self.config.move_time(
                max([edge.distance() for edge in self.locs.moved_edges(t)])
            )
            # transfer fidelity
            rough_fid *= (1 - self.config.error_transfer) ** (len(moved_qubits) * 2)
            # update busy time about transfer
            for q in moved_qubits:
                busy_time[q] += self.config.time_transfer * 2

            whole_time += 2 * self.config.time_transfer + move_time

        # idle_error
        idle_time = [whole_time - t for t in busy_time]
        for t in idle_time:
            rough_fid *= 1 - t / self.config.t2

        return rough_fid

    def load_schedule(self, schedule: Schedule, locs: AtomLocations) -> None:
        """Bind and validate the compiled gates and atom trajectories."""
        logger.debug("update simulator with {} layers", len(schedule))
        logger.info(f"atom simulate config: {self.config}")
        self.schedule = schedule
        self.locs = locs
        self.circuit = None

        self._validate_schedule()

    def update_simulator(self, schedule: Schedule, locs: AtomLocations) -> float:
        """Simulate a compiled schedule and return its rough fidelity."""
        self.load_schedule(schedule, locs)
        self.rebuild_circuit()

        return self.cal_rough_fid()
