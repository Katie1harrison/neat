"""
predicates over directed edges in a grid.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ortools.sat.python import cp_model

from .geometry import DirectedLine


class EdgePairPredicate(ABC):
    """Strategy interface for predicates over two directed edges."""

    def __init__(
        self, edge1: DirectedLine, edge2: DirectedLine
    ) -> None:
        if edge1.is_int != edge2.is_int:
            raise AssertionError(
                "edeg1 and edge2 should have same type of Num."
            )
        self.edge1 = edge1
        self.edge2 = edge2

    @abstractmethod
    def add_constraints(
        self,
        model: cp_model.CpModel,
        bound: int,
        *,
        only_if: cp_model.BoolVar | None = None,
    ) -> None:
        """Add CP-SAT constraints enforcing the predicate."""

    @abstractmethod
    def to_bool(self) -> bool:
        """Evaluate the predicate on concrete integer coordinates."""

    def check(self) -> bool:
        """Evaluate the predicate when coordinates are concrete integers."""
        return self.to_bool()


class ParallelAnyDir(EdgePairPredicate):
    """Edges are parallel (same or opposite direction)."""

    def add_constraints(
        self,
        model: cp_model.CpModel,
        bound: int,
        *,
        only_if: cp_model.BoolVar | None = None,
    ) -> None:
        max_delta = bound
        prod_bound = max_delta * max_delta
        dx1 = model.NewIntVar(-max_delta, max_delta, "dx1")
        dy1 = model.NewIntVar(-max_delta, max_delta, "dy1")
        dx2 = model.NewIntVar(-max_delta, max_delta, "dx2")
        dy2 = model.NewIntVar(-max_delta, max_delta, "dy2")
        c1 = model.NewIntVar(-prod_bound, prod_bound, "c1")
        c2 = model.NewIntVar(-prod_bound, prod_bound, "c2")

        constraints = [
            model.Add(dx1 == self.edge1.dx),
            model.Add(dy1 == self.edge1.dy),
            model.Add(dx2 == self.edge2.dx),
            model.Add(dy2 == self.edge2.dy),
            model.AddMultiplicationEquality(c1, [dx1, dy2]),
            model.AddMultiplicationEquality(c2, [dy1, dx2]),
            model.Add(c1 == c2),
        ]
        if only_if is not None:
            for ct in constraints:
                ct.OnlyEnforceIf(only_if)

    def to_bool(self) -> bool:
        dux, duy = self.edge1.dx, self.edge1.dy
        dvx, dvy = self.edge2.dx, self.edge2.dy
        cross = dux * dvy - duy * dvx
        nz1 = (dux != 0) or (duy != 0)
        nz2 = (dvx != 0) or (dvy != 0)
        return (cross == 0) and nz1 and nz2


class ParallelSameDir(ParallelAnyDir):
    """Edges are parallel and oriented in the same direction (dot > 0)."""

    def add_constraints(
        self,
        model: cp_model.CpModel,
        bound: int,
        *,
        only_if: cp_model.BoolVar | None = None,
    ) -> None:
        super().add_constraints(model, bound, only_if=only_if)
        max_delta = bound
        prod_bound = max_delta * max_delta
        dx1 = model.NewIntVar(-max_delta, max_delta, "dx1_s")
        dy1 = model.NewIntVar(-max_delta, max_delta, "dy1_s")
        dx2 = model.NewIntVar(-max_delta, max_delta, "dx2_s")
        dy2 = model.NewIntVar(-max_delta, max_delta, "dy2_s")
        p1 = model.NewIntVar(-prod_bound, prod_bound, "p1")
        p2 = model.NewIntVar(-prod_bound, prod_bound, "p2")

        constraints = [
            model.Add(dx1 == self.edge1.dx),
            model.Add(dy1 == self.edge1.dy),
            model.Add(dx2 == self.edge2.dx),
            model.Add(dy2 == self.edge2.dy),
            model.AddMultiplicationEquality(p1, [dx1, dx2]),
            model.AddMultiplicationEquality(p2, [dy1, dy2]),
            model.Add(p1 + p2 > 0),
        ]
        if only_if is not None:
            for ct in constraints:
                ct.OnlyEnforceIf(only_if)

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

    def add_constraints(
        self,
        model: cp_model.CpModel,
        bound: int,
        *,
        only_if: cp_model.BoolVar | None = None,
    ) -> None:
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

        constraints: list[cp_model.Constraint] = []

        def no_combo(c1_true, c1_false, c2_true, c2_false):
            b1v = model.NewBoolVar("c1")
            b2v = model.NewBoolVar("c2")
            constraints.append(model.Add(c1_true).OnlyEnforceIf(b1v))
            constraints.append(
                model.Add(c1_false).OnlyEnforceIf(b1v.Not())
            )
            constraints.append(model.Add(c2_true).OnlyEnforceIf(b2v))
            constraints.append(
                model.Add(c2_false).OnlyEnforceIf(b2v.Not())
            )
            constraints.append(
                model.AddBoolOr([b1v.Not(), b2v.Not()])
            )

        no_combo(a0 == b0, a0 != b0, a1 != b1, a1 == b1)
        no_combo(a1 == b1, a1 != b1, a0 != b0, a0 == b0)
        no_combo(a0 < b0, a0 >= b0, a1 >= b1, a1 < b1)
        no_combo(a0 > b0, a0 <= b0, a1 <= b1, a1 > b1)
        no_combo(a2 == b2, a2 != b2, a3 != b3, a3 == b3)
        no_combo(a3 == b3, a3 != b3, a2 != b2, a2 == b2)
        no_combo(a2 < b2, a2 >= b2, a3 >= b3, a3 < b3)
        no_combo(a2 > b2, a2 <= b2, a3 <= b3, a3 > b3)

        if only_if is not None:
            for ct in constraints:
                ct.OnlyEnforceIf(only_if)

    def to_bool(self) -> bool:
        def check(a0, a1, b0, b1):
            return not (
                (a0 == b0 and a1 != b1)
                or (a1 == b1 and a0 != b0)
                or (a0 < b0 and a1 >= b1)
                or (a0 > b0 and a1 <= b1)
            )

        return check(
            self.edge1.x_start,
            self.edge1.x_end,
            self.edge2.x_start,
            self.edge2.x_end,
        ) and check(
            self.edge1.y_start,
            self.edge1.y_end,
            self.edge2.y_start,
            self.edge2.y_end,
        )
