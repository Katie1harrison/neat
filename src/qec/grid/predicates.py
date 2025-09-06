"""
the predicate functions to support check two edges
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Union

import z3

from .geometry import DirectedLine


class EdgePairPredicate(ABC):
    """Strategy interface for predicates over two directed edges."""

    def __init__(self, edge1: DirectedLine, edge2: DirectedLine) -> None:
        if edge1.is_int != edge2.is_int:
            raise AssertionError("edeg1 and edge2 should have same type of Num.")
        self.edge1 = edge1
        self.edge2 = edge2

    @abstractmethod
    def to_z3(self) -> z3.BoolRef:
        """Return a symbolic constraint encoding the predicate."""

    @abstractmethod
    def to_bool(self) -> bool:
        """Evaluate the predicate on concrete integer coordinates."""

    def check(self) -> Union[bool, z3.BoolRef]:
        """Dispatch to ``to_bool`` or ``to_z3`` depending on edge types."""

        if self.edge1.is_int and self.edge2.is_int:
            return self.to_bool()
        if self.edge1.is_int != self.edge2.is_int:
            raise TypeError("edge 1 and edge 2 should have same type to describe node")
        return self.to_z3()


class ParallelAnyDir(EdgePairPredicate):
    """Edges are parallel (same or opposite direction)."""

    def to_z3(self) -> z3.BoolRef:
        dux, duy = self.edge1.dx, self.edge1.dy
        dvx, dvy = self.edge2.dx, self.edge2.dy
        cross = dux * dvy - duy * dvx
        nz1 = z3.Or(dux != 0, duy != 0)
        nz2 = z3.Or(dvx != 0, dvy != 0)
        return z3.And(cross == 0, nz1, nz2)

    def to_bool(self) -> bool:
        dux, duy = self.edge1.dx, self.edge1.dy
        dvx, dvy = self.edge2.dx, self.edge2.dy
        cross = dux * dvy - duy * dvx
        nz1 = (dux != 0) or (duy != 0)
        nz2 = (dvx != 0) or (dvy != 0)
        return (cross == 0) and nz1 and nz2


class ParallelSameDir(EdgePairPredicate):
    """Edges are parallel and oriented in the same direction (dot > 0)."""

    def to_z3(self) -> z3.BoolRef:
        dux, duy = self.edge1.dx, self.edge1.dy
        dvx, dvy = self.edge2.dx, self.edge2.dy
        cross = dux * dvy - duy * dvx
        dot = dux * dvx + duy * dvy
        nz1 = z3.Or(dux != 0, duy != 0)
        nz2 = z3.Or(dvx != 0, dvy != 0)
        return z3.And(cross == 0, dot > 0, nz1, nz2)

    def to_bool(self) -> bool:
        dux, duy = self.edge1.dx, self.edge1.dy
        dvx, dvy = self.edge2.dx, self.edge2.dy
        cross = dux * dvy - duy * dvx
        dot = dux * dvx + duy * dvy
        nz1 = (dux != 0) or (duy != 0)
        nz2 = (dvx != 0) or (dvy != 0)
        return (cross == 0) and (dot > 0) and nz1 and nz2


class NoStrictCrossing(EdgePairPredicate):
    """Forbid strict crossings by comparing endpoint ordering along axes."""

    def to_z3(self) -> z3.BoolRef:
        a0, a1, a2, a3 = (
            self.edge1.x_start,
            self.edge1.x_end,
            self.edge1.y_start,
            self.edge1.y_end,
        )
        b0, b1, b2, b3 = (
            self.edge2.x_start,
            self.edge2.x_end,
            self.edge2.y_start,
            self.edge2.y_end,
        )
        return z3.And(
            z3.Not(z3.And(a0 == b0, a1 != b1)),
            z3.Not(z3.And(a1 == b1, a0 != b0)),
            z3.Not(z3.And(a0 < b0, a1 >= b1)),
            z3.Not(z3.And(a0 > b0, a1 <= b1)),
            z3.Not(z3.And(a2 == b2, a3 != b3)),
            z3.Not(z3.And(a3 == b3, a2 != b2)),
            z3.Not(z3.And(a2 < b2, a3 >= b3)),
            z3.Not(z3.And(a2 > b2, a3 <= b3)),
        )

    def to_bool(self) -> bool:
        def check(a0, a1, b0, b1):
            return not (
                (a0 == b0 and a1 != b1)
                or (a1 == b1 and a0 != b0)
                or (a0 < b0 and a1 >= b1)
                or (a0 > b0 and a1 <= b1)
            )

        return check(
            self.edge1.x_start, self.edge1.x_end, self.edge2.x_start, self.edge2.x_end
        ) and check(
            self.edge1.y_start, self.edge1.y_end, self.edge2.y_start, self.edge2.y_end
        )
