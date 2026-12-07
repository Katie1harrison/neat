import numpy as np
import pytest

from neat.calibration.rydberg_controls import RydbergControls
from neat.calibration.vector_drift_model import VectorDriftModel
from neat.calibration.coupled_rydberg_error_model import (
    CoupledRydbergErrorModel,
)


def test_perfect_calibration():
    model = CoupledRydbergErrorModel()

    assert model.two_qubit_errors(np.zeros(3)) == pytest.approx(model.baseline_error)


def test_power_affects_rabi_and_detuning():
    model = CoupledRydbergErrorModel(applied_controls=RydbergControls(power_1015=1.0))

    rabi, detuning = model.effective_errors(np.zeros(3))

    assert rabi == pytest.approx(0.0005)
    assert detuning == pytest.approx(50_000)


def test_detuning_compensates_for_power_error():
    model = CoupledRydbergErrorModel(applied_controls=RydbergControls(power_1015=1.0))

    optimal = np.zeros(3)

    initial_error = model.two_qubit_errors(optimal)

    # Compensate for the light shift
    model.applied_controls.detuning = -1.0

    rabi, detuning = model.effective_errors(optimal)

    assert detuning == pytest.approx(0.0)
    assert rabi == pytest.approx(0.0005)

    assert model.two_qubit_errors(optimal) < initial_error


def test_power_errors_can_cancel_in_rabi_frequency():
    model = CoupledRydbergErrorModel(
        applied_controls=RydbergControls(
            power_420=1.0,
            power_1015=-1.0,
        )
    )

    rabi, detuning = model.effective_errors(np.zeros(3))

    assert rabi == pytest.approx(0.0)
    assert detuning != pytest.approx(0.0)


def test_site_dependent_errors():
    model = CoupledRydbergErrorModel()

    optimal = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 2.0, 0.0],
        ]
    )

    errors = model.two_qubit_errors(optimal)

    assert errors.shape == (3,)
    assert errors[0] < errors[1] < errors[2]


def test_temporal_drift():
    drift = VectorDriftModel(
        num_sites=3,
        global_amplitude=1.0,
        local_amplitude=0.0,
    )

    model = CoupledRydbergErrorModel()

    initial_errors = model.two_qubit_errors(drift.optimal_controls(0))

    t = 1 / (4 * drift.drift_frequency)

    later_errors = model.two_qubit_errors(drift.optimal_controls(t))

    assert np.all(later_errors > initial_errors)
