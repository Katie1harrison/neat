import numpy as np
import pytest

from neat.calibration.rydberg_controls import RydbergControls
from neat.calibration.vector_drift_model import VectorDriftModel
from neat.calibration.vector_rydberg_error_model import (
    VectorRydbergErrorModel,
)


# Verify that perfectly calibrated gates only experience baseline noise.
def test_perfect_calibration():
    model = VectorRydbergErrorModel()

    optimal = np.zeros(3)

    assert model.two_qubit_errors(optimal) == pytest.approx(model.baseline_error)


# Verify the error caused by 420 nm laser power mismatch.
def test_power_420_error():
    model = VectorRydbergErrorModel()

    optimal = np.array([0.1, 0.0, 0.0])

    expected = model.baseline_error + model.k_power_420 * 0.1**2

    assert model.two_qubit_errors(optimal) == pytest.approx(expected)


# Verify the error caused by 1015 nm laser power mismatch.
def test_power_1015_error():
    model = VectorRydbergErrorModel()

    optimal = np.array([0.0, 0.1, 0.0])

    expected = model.baseline_error + model.k_power_1015 * 0.1**2

    assert model.two_qubit_errors(optimal) == pytest.approx(expected)


# Verify the error caused by detuning mismatch.
def test_detuning_error():
    model = VectorRydbergErrorModel()

    optimal = np.array([0.0, 0.0, 0.1])

    expected = model.baseline_error + model.k_detuning * 0.1**2

    assert model.two_qubit_errors(optimal) == pytest.approx(expected)


# Verify that correcting all three controls reduces gate noise.
def test_calibration_improvement():
    model = VectorRydbergErrorModel()

    optimal = np.array([0.1, 0.2, 0.3])

    initial_error = model.two_qubit_errors(optimal)

    model.applied_controls = RydbergControls.from_array(optimal)

    corrected_error = model.two_qubit_errors(optimal)

    assert corrected_error < initial_error
    assert corrected_error == pytest.approx(model.baseline_error)


# Verify that different physical sites can have different gate errors.
def test_site_dependent_errors():
    model = VectorRydbergErrorModel()

    optimal = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.2, 0.0, 0.0],
        ]
    )

    errors = model.two_qubit_errors(optimal)

    assert errors.shape == (3,)
    assert errors[0] < errors[1] < errors[2]


# Verify that temporal drift increases gate noise
# when the applied controls remain unchanged.
def test_drift_increases_error():
    drift = VectorDriftModel(num_sites=3)
    model = VectorRydbergErrorModel()

    initial_errors = model.two_qubit_errors(drift.optimal_controls(0))

    t = 1 / (4 * drift.drift_frequency)

    later_errors = model.two_qubit_errors(drift.optimal_controls(t))

    assert np.all(later_errors > initial_errors)
