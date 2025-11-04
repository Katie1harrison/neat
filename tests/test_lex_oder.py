import itertools

import pytest
from ortools.sat.python import cp_model

from neat.sat import add_lex_leq


def _solve(model):
    solver = cp_model.CpSolver()
    return solver.Solve(model), solver


def _new_ints(model, n, lo=0, hi=3, name="v"):
    return [model.NewIntVar(lo, hi, f"{name}{i}") for i in range(n)]


# 1) Basic satisfiable / unsatisfiable checks with fixed assignments
@pytest.mark.parametrize(
    "lhs_vals, rhs_vals, expect_sat",
    [
        ([0, 1, 2], [0, 1, 2], True),  # equal
        ([0, 1, 1], [0, 1, 2], True),  # strictly less at last
        ([0, 2, 0], [0, 1, 9], False),  # greater at i=1
        ([2, 0, 0], [1, 9, 9], False),  # greater at i=0
        ([], [], True),  # empty vectors: vacuously true
    ],
)
def test_fixed_assignments(lhs_vals, rhs_vals, expect_sat):
    m = cp_model.CpModel()
    lhs = _new_ints(m, len(lhs_vals), name="l")
    rhs = _new_ints(m, len(rhs_vals), name="r")

    # pin variables to the chosen values
    for x, v in zip(lhs, lhs_vals):
        m.Add(x == v)
    for y, v in zip(rhs, rhs_vals):
        m.Add(y == v)

    eq_flag = add_lex_leq(m, lhs, rhs, name="t1")
    status, _ = _solve(m)

    if expect_sat:
        assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
        # when equal, the returned flag must be true
        if lhs_vals == rhs_vals:
            # additionally pin the flag to 1 and re-solve to ensure consistency
            m.Add(eq_flag == 1)
            status2, _ = _solve(m)
            assert status2 in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    else:
        assert status == cp_model.INFEASIBLE


# 2) Equality flag behavior (must be True iff vectors equal when order holds)
@pytest.mark.parametrize("n", [0, 1, 2, 4])
def test_equality_flag_soundness(n):
    m = cp_model.CpModel()
    lhs = _new_ints(m, n, name="l")
    rhs = _new_ints(m, n, name="r")
    add_lex_leq(m, lhs, rhs, name="eq")

    # Case A: force equality and require eq_flag == 1 ⇒ must be SAT
    m_eq = cp_model.CpModel()
    l2 = _new_ints(m_eq, n, name="l")
    r2 = _new_ints(m_eq, n, name="r")
    eq2 = add_lex_leq(m_eq, l2, r2, name="eq2")
    for i in range(n):
        m_eq.Add(l2[i] == r2[i])
    m_eq.Add(eq2 == 1)
    status, _ = _solve(m_eq)
    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE)

    # Case B: force *strictly* less at first differing index ⇒ eq_flag must be 0
    if n >= 1:
        m_lt = cp_model.CpModel()
        l3 = _new_ints(m_lt, n, name="l")
        r3 = _new_ints(m_lt, n, name="r")
        eq3 = add_lex_leq(m_lt, l3, r3, name="eq3")
        # make them differ at position 0 with l3[0] < r3[0]
        m_lt.Add(l3[0] == 0)
        m_lt.Add(r3[0] == 1)
        # require eq_flag == 0; model should be satisfiable
        m_lt.Add(eq3 == 0)
        status, _ = _solve(m_lt)
        assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE)


# 3) Mixed LinearExpr support (e.g., sums)
def test_linear_exprs_ok():
    m = cp_model.CpModel()
    x0, x1, y0, y1 = _new_ints(m, 4, lo=0, hi=2, name="v")
    lhs = [x0 + x1, x0 - x1]  # LinearExprs
    rhs = [y0 + y1, y0 - y1]
    add_lex_leq(m, lhs, rhs, name="lin")
    # Just ensure the model is solvable (no crashes / wrong typing)
    status, _ = _solve(m)
    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE)


# 4) Exhaustive enumeration on tiny domains:
# model solutions == Python lex filter
@pytest.mark.parametrize(
    "n,dom", [(2, range(0, 3)), (3, range(0, 2))]
)
def test_enumeration_matches_python(n, dom):
    m = cp_model.CpModel()
    lhs = _new_ints(m, n, min(dom), max(dom), name="l")
    rhs = _new_ints(m, n, min(dom), max(dom), name="r")
    add_lex_leq(m, lhs, rhs, name="enum")

    # Enumerate all solutions via callback
    class Grabber(cp_model.CpSolverSolutionCallback):
        def __init__(self, L, R):
            cp_model.CpSolverSolutionCallback.__init__(self)
            self.L = L
            self.R = R
            self.sol = set()

        def on_solution_callback(self):
            left = tuple(self.Value(v) for v in self.L)
            right = tuple(self.Value(v) for v in self.R)
            self.sol.add((left, right))

    grab = Grabber(lhs, rhs)
    solver = cp_model.CpSolver()
    solver.SearchForAllSolutions(m, grab)

    # Expected pairs by pure Python lex comparison
    expected = {
        (tuple(left), tuple(right))
        for left in itertools.product(dom, repeat=n)
        for right in itertools.product(dom, repeat=n)
        if left <= right  # Python's tuple lex order
    }

    assert grab.sol == expected


# 5) Optional: cross-check with native AddLexLessOrEqual if present
@pytest.mark.skipif(
    not hasattr(cp_model.CpModel, "AddLexLessOrEqual"),
    reason="Native AddLexLessOrEqual not available in this OR-Tools build",
)
def test_matches_native_when_available():
    m1 = cp_model.CpModel()
    m2 = cp_model.CpModel()
    lhs1 = _new_ints(m1, 3, 0, 2, name="l1")
    rhs1 = _new_ints(m1, 3, 0, 2, name="r1")
    lhs2 = _new_ints(m2, 3, 0, 2, name="l2")
    rhs2 = _new_ints(m2, 3, 0, 2, name="r2")

    add_lex_leq(m1, lhs1, rhs1, name="mine")
    m2.AddLexLessOrEqual(lhs2, rhs2)

    # Force same values across models for a fair comparison
    # (pin to a particular assignment and check both SAT)
    assign = [(0, 1, 1), (0, 1, 2)]
    for v, val in zip(lhs1, assign[0]):
        m1.Add(v == val)
    for v, val in zip(rhs1, assign[1]):
        m1.Add(v == val)
    for v, val in zip(lhs2, assign[0]):
        m2.Add(v == val)
    for v, val in zip(rhs2, assign[1]):
        m2.Add(v == val)

    s1, _ = _solve(m1)
    s2, _ = _solve(m2)
    assert s1 in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    assert s2 in (cp_model.OPTIMAL, cp_model.FEASIBLE)
