from dataclasses import dataclass


@dataclass
class RydbergErrorModel:
    baseline_error: float = 0.003
    sensitivity: float = 0.01

    applied_control: float = 0.0
    optimal_control: float = 0.0

    def control_error(self):
        return self.applied_control - self.optimal_control

    def two_qubit_error(self):
        error = self.baseline_error + self.sensitivity * self.control_error() ** 2

        return min(1.0, error)
