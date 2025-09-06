"""Unit tests for grid edge predicates."""

from qec.grid_edge_smt import (
    DirectedLine,
    NoStrictCrossing,
    ParallelAnyDir,
    ParallelSameDir,
)


def test_parallel_predicates() -> None:
    """Parallel predicates should detect orientation correctly."""
    e1 = DirectedLine(0, 1, 0, 0)
    e2 = DirectedLine(2, 3, 0, 0)
    e3 = DirectedLine(1, 0, 0, 0)

    assert ParallelAnyDir(e1, e2).check() is True
    assert ParallelSameDir(e1, e2).check() is True
    assert ParallelAnyDir(e1, e3).check() is True
    assert ParallelSameDir(e1, e3).check() is False


def test_no_strict_crossing() -> None:
    """NoStrictCrossing forbids interior edge crossings."""
    non_cross1 = DirectedLine(0, 1, 0, 0)
    non_cross2 = DirectedLine(2, 3, 0, 0)
    cross1 = DirectedLine(0, 1, 0, 1)
    cross2 = DirectedLine(0, 1, 1, 0)

    assert NoStrictCrossing(non_cross1, non_cross2).check() is True
    assert NoStrictCrossing(cross1, cross2).check() is False
