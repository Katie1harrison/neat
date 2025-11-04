from __future__ import annotations

import numpy as np

from neat.scheduler import (
    CircuitScheduler,
    ScheduleProblem,
    max_row_column_weight,
)


def sample_problem() -> ScheduleProblem:
    hx = np.array([[1, 0], [1, 1]])
    hz = np.array([[1, 1], [0, 1]])
    ancilla_x = [0, 1]
    ancilla_z = [2, 3]
    data = [4, 5]
    return ScheduleProblem(hx, hz, ancilla_x, ancilla_z, data)


def test_naive_schedule() -> None:
    problem = sample_problem()
    sched = CircuitScheduler(problem)
    result = sched.naive()

    exp_sx = [[(0, 4), (1, 5)], [(1, 4)]]
    exp_sz = [[(4, 2), (5, 3)], [(5, 2)]]

    assert result.schedule_x == exp_sx
    assert result.schedule_z == exp_sz
    assert result.depth == 4


def test_max_row_column_weight() -> None:
    problem = sample_problem()
    assert max_row_column_weight(problem.matrix_x) == (2, 2)
