from dataclasses import dataclass

import numpy as np


@dataclass
class RydbergControls:
    power_420: float = 0.0
    power_1015: float = 0.0
    detuning: float = 0.0

    def to_array(self):
        return np.array([self.power_420, self.power_1015, self.detuning])

    @classmethod
    def from_array(cls, values):
        return cls(*values)
