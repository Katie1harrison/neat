import numpy as np


class VectorDriftModel:
    def __init__(
        self,
        num_sites: int = 1,
        global_amplitude: float = 0.0375,
        local_amplitude: float = 0.0,
        drift_frequency: float = 0.001,
        seed: int = 42,
    ):
        self.num_sites = num_sites
        self.num_parameters = 3

        self.global_amplitude = global_amplitude
        self.local_amplitude = local_amplitude
        self.drift_frequency = drift_frequency

        rng = np.random.default_rng(seed)

        # One drift direction shared across all sites
        self.global_direction = rng.normal(size=self.num_parameters)

        self.global_direction /= np.linalg.norm(self.global_direction)

        # Individual drift directions for each physical site
        self.local_directions = rng.normal(size=(num_sites, self.num_parameters))

        self.local_directions /= np.linalg.norm(
            self.local_directions,
            axis=1,
            keepdims=True,
        )

    def global_drift(self, t: float):
        return (
            self.global_amplitude
            * self.global_direction
            * np.sin(2 * np.pi * self.drift_frequency * t)
        )

    def local_drift(self, t: float):
        return (
            self.local_amplitude
            * self.local_directions
            * np.sin(2 * np.pi * self.drift_frequency * t)
        )

    def optimal_controls(self, t: float):
        return self.global_drift(t) + self.local_drift(t)
