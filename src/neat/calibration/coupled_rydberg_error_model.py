from dataclasses import dataclass, field

import numpy as np

from neat.calibration.rydberg_controls import RydbergControls


@dataclass
class CoupledRydbergErrorModel:
    baseline_error: float = 0.003

    # Convert normalized controls into physical units
    power_scale: float = 0.001
    detuning_scale: float = 50_000

    # Light-shift coefficients (Hz per fractional power change)
    a_420: float = -12.5e6
    a_1015: float = 50e6

    # Provisional gate error sensitivity coefficients
    k_rabi: float = 1.0
    k_detuning: float = 5.6e-15

    applied_controls: RydbergControls = field(default_factory=RydbergControls)

    def control_errors(self, optimal_controls):
        return self.applied_controls.to_array() - optimal_controls

    def effective_errors(self, optimal_controls):

        errors = self.control_errors(optimal_controls)

        # Convert normalized errors into physical offsets
        power_420 = errors[..., 0] * self.power_scale
        power_1015 = errors[..., 1] * self.power_scale
        detuning_hz = errors[..., 2] * self.detuning_scale

        # Both laser powers affect the Rabi frequency
        rabi_error = 0.5 * (power_420 + power_1015)

        # Both laser powers also affect the effective detuning
        detuning_error = detuning_hz + self.a_420 * power_420 + self.a_1015 * power_1015

        return rabi_error, detuning_error

    def two_qubit_errors(self, optimal_controls):

        rabi_error, detuning_error = self.effective_errors(optimal_controls)

        total_error = (
            self.baseline_error
            + self.k_rabi * rabi_error**2
            + self.k_detuning * detuning_error**2
        )

        return np.clip(total_error, 0.0, 1.0)
