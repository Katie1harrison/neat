"""Configuration utilities for the Stim-based decoder."""

from dataclasses import dataclass, fields
from neat.calibration.rydberg_error_model import RydbergErrorModel
from numpy import sqrt

from neat.calibration.coupled_rydberg_error_model import (
    CoupledRydbergErrorModel,
)


@dataclass()
class AtomDecoderConfig:
    """Runtime parameters for :class:`StimNoiseSimulator`."""

    repeat_time: int = 1
    error_prob: float = 0.001
    error_reset: float = None
    error_measure: float = None
    error_2q: float = 1 - 0.997
    rydberg_model: RydbergErrorModel | None = None
    error_transfer: float = 1 - 0.999
    error_exec: float = 1 - 0.9975
    time_2q: float = 360 * 1e-9  # s
    time_transfer: float = 15 * 1e-6  # s
    grid_distance: float = 15 * 1e-6  # m
    move_acceleration: float = 2750  # m/s^2
    t2 = 1.5  # s, Rydberg state relaxation time
    matching_decode: bool = False  # use matching decoder if the code is surface code
    amplification_depth: int = 1
    amplification_stages: tuple[int, ...] | None = None

    coupled_rydberg_model: CoupledRydbergErrorModel | None = None

    rydberg_optimal_controls: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if self.error_reset is None:
            self.error_reset = self.error_prob
        if self.error_measure is None:
            self.error_measure = self.error_prob
        if self.error_transfer is None:
            self.error_transfer = (
                self.error_prob,
                self.error_prob,
                self.error_prob,
            )

        self._check_prob()

    def _check_prob(self) -> None:
        for prob in ["error_prob", "error_reset", "error_measure"]:
            num = getattr(self, prob)
            assert 0 <= num <= 1

    def gate_block_time(self, stage: int):
        depth = self.depth_for_stage(stage)
        return depth * self.time_2q

    def spectator_block_error(self, stage: int):
        depth = self.depth_for_stage(stage)

        if depth == 1:
            return self.error_exec

        return 0.75 * (1 - (1 - 4 * self.error_exec / 3) ** depth)

    def move_time(self, grid_units_dis: int) -> float:
        distance = grid_units_dis * self.grid_distance
        return sqrt(distance / self.move_acceleration)

    def update(self, **kwargs) -> None:
        """Easily update one or more configuration parameters."""
        valid_fields = {f.name for f in fields(self)}
        for key, value in kwargs.items():
            if key not in valid_fields:
                raise AttributeError(f"Unknown config field: '{key}'")
            setattr(self, key, value)
        # re-run post-init checks if needed
        self._check_prob()

    def depth_for_stage(self, stage: int) -> int:

        if self.amplification_stages is None:
            return self.amplification_depth

        if stage in self.amplification_stages:
            return self.amplification_depth

        return 1
