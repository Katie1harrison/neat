"""Unit tests for :mod:`neat.grid_edge_smt`."""

from __future__ import annotations

from ortools.sat.python import cp_model

from neat.grid import (
    Bounds,
    DirectedLine,
    EdgeSet,
    GridEdgeSMT,
    ModelConfig,
    ParallelAnyDir,
)


def test_directed_line_type_consistency() -> None:
    """DirectedLine should enforce uniform value types."""

    line = DirectedLine(0, 1, 0, 1)
    assert line.is_int is True
    m = cp_model.CpModel()
    x0 = m.NewIntVar(0, 10, "x0")
    x1 = m.NewIntVar(0, 10, "x1")
    y0 = m.NewIntVar(0, 10, "y0")
    y1 = m.NewIntVar(0, 10, "y1")
    line2 = DirectedLine(x0, x1, y0, y1)
    assert line2.is_int is False

    try:
        DirectedLine(0, x1, 0, 1)
    except TypeError:
        pass
    else:  # pragma: no cover - should not happen
        raise AssertionError("Mixed types should raise TypeError")


def test_bounds_inc_dec() -> None:
    """Bounds.inc/dec should adjust limits and validate size."""

    b = Bounds(xmax=3, ymax=3)
    # ``Bounds`` uses inclusive coordinates; with bounds [0,3] x [0,3]
    # the grid contains 4x4=16 points.
    assert b.size == 16
    b.inc()
    assert (b.xmax, b.ymax) == (4, 4)
    b.dec()
    assert (b.xmax, b.ymax) == (3, 3)


def test_grid_edge_smt_solve_and_verify() -> None:
    """Solve a tiny parallel-edge instance and verify the result."""

    edge_sets = [EdgeSet("e", edges=[(0, 1), (1, 0)])]
    cfg = ModelConfig(bounds=Bounds(xmax=3, ymax=3))
    model = GridEdgeSMT(
        edge_sets=edge_sets,
        predicate=ParallelAnyDir,
        config=cfg,
    )

    assert model.solve() is True
    sol = model.solution
    assert sol is not None
    assert sol.verify(ParallelAnyDir) is True


def test_grid_edge_smt_copy_value() -> None:
    """test the varibale when cfg change"""

    edge_sets = [EdgeSet("e", edges=[(1, 2), (3, 4)])]
    cfg = ModelConfig(bounds=Bounds(xmax=3, ymax=3))
    model = GridEdgeSMT(
        edge_sets=edge_sets,
        predicate=ParallelAnyDir,
        config=cfg,
    )

    assert model.solve() is True
    sol = model.solution

    model.cfg.bounds.dec()
    model.cfg.bounds.dec()

    assert sol.cfg.bounds == Bounds(
        xmax=3, ymax=3
    ), "Bounds should not be changed"
    assert model.last_solution.cfg.bounds == Bounds(
        xmax=3, ymax=3
    ), "Bounds should not be changed"

    model.edge_sets.pop()

    assert sol.edge_sets == [
        EdgeSet("e", edges=[(1, 2), (3, 4)])
    ], "Edge set should not be changed"
    assert model.last_solution.edge_sets == [
        EdgeSet("e", edges=[(1, 2), (3, 4)])
    ], "Edge set should not be changed"
