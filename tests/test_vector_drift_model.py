import numpy as np

from neat.calibration.vector_drift_model import VectorDriftModel


def test_initial_drift():
    model = VectorDriftModel(num_sites=3)

    assert np.allclose(model.optimal_controls(0), 0)


def test_output_shape():
    model = VectorDriftModel(num_sites=3)

    assert model.optimal_controls(250).shape == (3, 3)


def test_unit_directions():
    model = VectorDriftModel(num_sites=3)

    assert np.isclose(np.linalg.norm(model.global_direction), 1)

    assert np.allclose(np.linalg.norm(model.local_directions, axis=1), 1)


def test_global_drift_only():
    model = VectorDriftModel(
        num_sites=3,
        local_amplitude=0.0,
    )

    controls = model.optimal_controls(250)

    assert np.allclose(controls[0], controls[1])
    assert np.allclose(controls[1], controls[2])


def test_local_drift():
    model = VectorDriftModel(
        num_sites=3,
        local_amplitude=0.01,
    )

    controls = model.optimal_controls(250)

    assert not np.allclose(controls[0], controls[1])


def test_maximum_global_drift():
    model = VectorDriftModel()

    t = 1 / (4 * model.drift_frequency)

    assert np.isclose(
        np.linalg.norm(model.global_drift(t)),
        model.global_amplitude,
    )


def test_periodic_drift():
    model = VectorDriftModel(
        num_sites=3,
        local_amplitude=0.01,
    )

    period = 1 / model.drift_frequency

    assert np.allclose(model.optimal_controls(period), 0)


def test_reproducibility():
    model1 = VectorDriftModel(num_sites=3, seed=42)
    model2 = VectorDriftModel(num_sites=3, seed=42)

    assert np.allclose(
        model1.optimal_controls(250),
        model2.optimal_controls(250),
    )
