import pytest

from neat.calibration.rydberg_error_model import RydbergErrorModel


def test_perfect_calibration():
    model = RydbergErrorModel()

    assert model.two_qubit_error() == pytest.approx(0.003)


def test_control_mismatch():
    model = RydbergErrorModel(
        applied_control=0.0,
        optimal_control=0.5,
    )

    assert model.two_qubit_error() == pytest.approx(0.0055)


def test_calibration_improvement():
    model = RydbergErrorModel(
        applied_control=0.0,
        optimal_control=0.5,
    )

    initial_error = model.two_qubit_error()

    model.applied_control = 0.4

    assert model.two_qubit_error() < initial_error
