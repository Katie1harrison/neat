from dataclasses import dataclass, field

import numpy as np

from neat.calibration.rydberg_controls import RydbergControls


@dataclass
class VectorRydbergErrorModel:
    baseline_error: float = 0.003

    # Temporary sensitivity coefficients
    k_power_420: float = 0.01
    k_power_1015: float = 0.04
    k_detuning: float = 0.01

    applied_controls: RydbergControls = field(default_factory=RydbergControls)

    def control_errors(self, optimal_controls):
        return self.applied_controls.to_array() - optimal_controls

    def two_qubit_errors(self, optimal_controls):
        errors = self.control_errors(optimal_controls)

        error_420 = self.k_power_420 * errors[..., 0] ** 2

        error_1015 = self.k_power_1015 * errors[..., 1] ** 2

        error_detuning = self.k_detuning * errors[..., 2] ** 2

        total_error = self.baseline_error + error_420 + error_1015 + error_detuning

        return np.clip(total_error, 0.0, 1.0)
