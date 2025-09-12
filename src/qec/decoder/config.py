"""Configuration utilities for the Stim-based decoder."""

from dataclasses import dataclass


@dataclass()
class DecoderConfig:
    """Runtime parameters for :class:`StimNoiseSimulator`."""

    shots: int = 1000
    repeat_time: int = 1
    error_prob: float = 0.001
    initial_error: float = None
    measure_error: float = None

    def __post_init__(self) -> None:
        if self.initial_error is None:
            self.initial_error = self.error_prob
        if self.measure_error is None:
            self.measure_error = self.error_prob

        self._check_prob()

    def _check_prob(self) -> None:
        for prob in ["error_prob", "initial_error", "measure_error"]:
            num = getattr(self, prob)
            assert 0 <= num <= 1
