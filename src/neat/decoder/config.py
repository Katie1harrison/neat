"""Configuration utilities for the Stim-based decoder."""

from dataclasses import dataclass
from numpy import sqrt

@dataclass()
class AtomDecoderConfig:
    """Runtime parameters for :class:`StimNoiseSimulator`."""

    shots: int = 1000
    repeat_time: int = 1
    error_prob: float = 0.001
    error_reset: float = None
    error_measure: float = None
    error_2q: float = 1-0.997
    transfer_error: float = 1-0.999
    time_2q: float = 360*1e-9 #s
    time_transfer: float = 52*1e-6 #s
    grid_distance: float = 15*1e-6 #m
    move_acceleration: float = 2750 #m/s^2
    t2 = 1.5 #s, Rydberg state relaxation time

    def __post_init__(self) -> None:
        if self.error_reset is None:
            self.error_reset = self.error_prob
        if self.error_measure is None:
            self.error_measure = self.error_prob
        if self.transfer_error is None:
            self.transfer_error = (self.error_prob, self.error_prob, self.error_prob)

        self._check_prob()

    def _check_prob(self) -> None:
        for prob in ["error_prob", "error_reset", "error_measure"]:
            num = getattr(self, prob)
            assert 0 <= num <= 1
    
    def move_time(self, grid_units_dis: int)-> float:
        distance = grid_units_dis * self.grid_distance
        return sqrt(distance/ self.move_acceleration)
