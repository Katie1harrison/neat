import numpy as np

from neat.calibration.adam_optimizer import AdamOptimizer


def test_zero_gradient():
    optimizer = AdamOptimizer()

    controls = np.zeros(3)
    gradient = np.zeros(3)

    updated = optimizer.step(controls, gradient)

    assert np.allclose(updated, controls)


def test_update_direction():
    optimizer = AdamOptimizer()

    controls = np.zeros(3)
    gradient = np.array([-0.1, 0.2, 0.3])

    updated = optimizer.step(controls, gradient)

    assert updated[0] > 0
    assert updated[1] < 0
    assert updated[2] < 0


def test_first_step():
    optimizer = AdamOptimizer(learning_rate=1.0)

    controls = np.zeros(3)
    gradient = np.array([-0.1, 0.2, 0.3])

    updated = optimizer.step(controls, gradient)

    assert np.allclose(updated, [1.0, -1.0, -1.0])


def test_quadratic_convergence():
    optimizer = AdamOptimizer(learning_rate=0.1)

    controls = np.zeros(3)
    optimal = np.array([2.0, -3.0, 1.0])

    initial_cost = np.sum((controls - optimal) ** 2)

    for _ in range(100):
        gradient = 2 * (controls - optimal)

        controls = optimizer.step(controls, gradient)

    final_cost = np.sum((controls - optimal) ** 2)

    assert final_cost < initial_cost * 0.01
