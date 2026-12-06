"""
predicates over directed edges in a grid.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ortools.sat.python import cp_model

from .geometry import DirectedLine


class EdgePairPredicate(ABC):
    """Strategy interface for predicates over two directed edges."""

    def __init__(self, edge1: DirectedLine, edge2: DirectedLine) -> None:
        if edge1.is_int != edge2.is_int:
            raise AssertionError("edeg1 and edge2 should have same type of Num.")
        self.edge1 = edge1
        self.edge2 = edge2

    @abstractmethod
    def add_constraints(
        self,
        model: cp_model.CpModel,
    ) -> None:
        """Add CP-SAT constraints enforcing the predicate."""

    @abstractmethod
    def to_bool(self) -> bool:
        """Evaluate the predicate on concrete integer coordinates."""

    def check(self) -> bool:
        """Evaluate the predicate when coordinates are concrete integers."""
        return self.to_bool()


class ParallelSameDir(EdgePairPredicate):
    """Edges are same."""

    def add_constraints(
        self,
        model: cp_model.CpModel,
    ) -> cp_model.IntVar:

        # parallel ⇔ (dx equal AND dy equal)
        parallel = model.NewBoolVar("parallel")

        # Reified equalities
        eq_dx = model.NewBoolVar("eq_dx")
        eq_dy = model.NewBoolVar("eq_dy")

        # Link eq_dx ↔ (dx1 == dx2)
        model.Add(self.edge1.dx == self.edge2.dx).OnlyEnforceIf(eq_dx)
        model.Add(self.edge1.dx != self.edge2.dx).OnlyEnforceIf(eq_dx.Not())

        # Link eq_dy ↔ (dy1 == dy2)
        model.Add(self.edge1.dy == self.edge2.dy).OnlyEnforceIf(eq_dy)
        model.Add(self.edge1.dy != self.edge2.dy).OnlyEnforceIf(eq_dy.Not())

        # parallel ↔ (eq_dx ∧ eq_dy) using AddMultiplicationEquality
        model.AddMultiplicationEquality(parallel, [eq_dx, eq_dy])

        return parallel

    def to_bool(self) -> bool:
        return (self.edge1.dx, self.edge1.dy) == (
            self.edge2.dx,
            self.edge2.dy,
        )


class NoStrictCrossing(EdgePairPredicate):
    """Forbid strict crossings by comparing endpoint ordering along axes."""

    def add_constraints(
        self,
        model: cp_model.CpModel,
    ) -> cp_model.IntVar:
        x0, x0_, y0, y0_ = (
            self.edge1.x_start,
            self.edge1.x_end,
            self.edge1.y_start,
            self.edge1.y_end,
        )
        x1, x1_, y1, y1_ = (
            self.edge2.x_start,
            self.edge2.x_end,
            self.edge2.y_start,
            self.edge2.y_end,
        )

        def check_dimension(a, a_, b, b_):
            """
            Directly encode: relationship between (a,b)
            must match relationship between (a_,b_)
            Using a more compact encoding with fewer intermediate variables.
            """

            def reify(condition, negated_condition):
                result = model.NewBoolVar("")
                model.Add(condition).OnlyEnforceIf(result)
                model.Add(negated_condition).OnlyEnforceIf(result.Not())
                return result

            valid = model.NewBoolVar("")

            # Approach: Use implications directly without storing all comparisons
            # valid is true iff one of these holds:
            # 1. a == b AND a_ == b_
            # 2. a < b AND a_ < b_
            # 3. a > b AND a_ > b_

            # Create only the boolean variables we actually need
            case_eq = model.NewBoolVar("")
            case_lt = model.NewBoolVar("")
            case_gt = model.NewBoolVar("")

            # Case 1: both equal
            eq1 = reify(a == b, a != b)
            eq2 = reify(a_ == b_, a_ != b_)
            model.AddMultiplicationEquality(case_eq, [eq1, eq2])

            # Case 2: both less than
            lt1 = reify(a < b, a >= b)
            lt2 = reify(a_ < b_, a_ >= b_)
            model.AddMultiplicationEquality(case_lt, [lt1, lt2])

            # Case 3: both greater than
            gt1 = reify(a > b, a <= b)
            gt2 = reify(a_ > b_, a_ <= b_)
            model.AddMultiplicationEquality(case_gt, [gt1, gt2])

            # Valid iff at least one case holds
            model.AddBoolOr([case_eq, case_lt, case_gt]).OnlyEnforceIf(valid)

            model.AddBoolAnd(
                [case_eq.Not(), case_lt.Not(), case_gt.Not()]
            ).OnlyEnforceIf(valid.Not())

            # # Case 1: both equal
            # model.Add(a == b).OnlyEnforceIf(case_eq)
            # model.Add(a_ == b_).OnlyEnforceIf(case_eq)
            # model.AddBoolOr([a != b, a_ != b_]).OnlyEnforceIf(case_eq.Not())

            # # Case 2: both less than
            # model.Add(a < b).OnlyEnforceIf(case_lt)
            # model.Add(a_ < b_).OnlyEnforceIf(case_lt)
            # model.AddBoolOr([a >= b, a_ >= b_]).OnlyEnforceIf(case_lt.Not())

            # # Case 3: both greater than
            # model.Add(a > b).OnlyEnforceIf(case_gt)
            # model.Add(a_ > b_).OnlyEnforceIf(case_gt)
            # model.AddBoolOr([a <= b, a_ <= b_]).OnlyEnforceIf(case_gt.Not())

            # # valid iff at least one case holds
            # model.AddBoolOr([case_eq, case_lt, case_gt]).OnlyEnforceIf(valid)
            # model.AddBoolAnd(
            #     [case_eq.Not(), case_lt.Not(), case_gt.Not()]
            # ).OnlyEnforceIf(valid.Not())

            return valid

        x_valid = check_dimension(x0, x0_, x1, x1_)
        y_valid = check_dimension(y0, y0_, y1, y1_)

        overall_valid = model.NewBoolVar("constraint_satisfied")
        model.AddMultiplicationEquality(overall_valid, [x_valid, y_valid])

        return overall_valid

    def to_bool(self) -> bool:
        def check(a, a_, b, b_):
            return not (
                (a == b and a_ != b_)
                or (a_ == b_ and a != b)
                or (a < b and a_ >= b_)
                or (a > b and a_ <= b_)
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
