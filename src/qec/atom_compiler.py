"""
add location variables and constraints to visitation model
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Type

from ortools.sat.python import cp_model

from qec.grid import Bounds, DirectedLine, EdgePairPredicate
from qec.scheduler import VisitationModel, max_row_column_weight


@dataclass
class AtomLocations:
    """Locations of data qubits and ancilla visits."""

    data_locations: List[Tuple[int, int]]
    x_visit_locations: List[List[Tuple[int, int]]]
    z_visit_locations: List[List[Tuple[int, int]]]
    light: List[bool]

    def __post_init__(self):
        assert len(self.x_visit_locations) > 0
        assert len(self.z_visit_locations) > 0
        assert (
            len(self.x_visit_locations[0])
            == len(self.z_visit_locations[0])
            == self.depth
        )

    # TODO: add verify method to check if finish a schedule
    @property
    def depth(self) -> int:
        """Return the depth of the visit locations."""
        return len(self.light)

    @property
    def num_data_qubits(self) -> int:
        """Return the number of data qubits."""
        return len(self.data_locations)


class AtomVisitationModel(VisitationModel):
    """Visitation model extended with spatial coordinates for qubits/ancillae."""

    def __init__(
        self,
        x_checks,
        z_checks,
        bound: Bounds,
        predicate: Type[EdgePairPredicate],
    ) -> None:
        super().__init__(x_checks, z_checks)
        self.bound: Bounds = bound
        self.predicate: Type[EdgePairPredicate] = predicate

        self._qubit_locs: Optional[
            List[Tuple[cp_model.IntVar, cp_model.IntVar]]
        ] = None
        self._x_visit_locs: Optional[
            List[List[Tuple[cp_model.IntVar, cp_model.IntVar]]]
        ] = None
        self._z_visit_locs: Optional[
            List[List[Tuple[cp_model.IntVar, cp_model.IntVar]]]
        ] = None
        self._lights: Optional[List[cp_model.BoolVarT]] = None

        row_x, col_x = max_row_column_weight(self._x_checks)
        row_z, col_z = max_row_column_weight(self._z_checks)
        self.min_depth: int = max(row_x, col_x, row_z, col_z)

    def _build_model(self, depth_limit: int) -> None:
        super()._build_model(depth_limit)
        self._create_loc_variables()
        self._break_grid_symmetry()
        self._link_location_constraints()
        self._add_locations_constraints()
        self._check_move()

    def _create_loc_variables(self) -> None:
        """Create coordinate variables for data qubits and ancilla visits."""

        b = self.bound
        self._qubit_locs = [
            (
                self.model.NewIntVar(b.xmin, b.xmax, f"data_{q}_x"),
                self.model.NewIntVar(b.ymin, b.ymax, f"data_{q}_y"),
            )
            for q in range(self.num_data_qubits)
        ]

        self._x_visit_locs = [
            [
                (
                    self.model.NewIntVar(
                        b.xmin, b.xmax, f"ancilla_x_{x_ancilla}_{t}_x"
                    ),
                    self.model.NewIntVar(
                        b.ymin, b.ymax, f"ancilla_x_{x_ancilla}_{t}_y"
                    ),
                )
                for t in range(self.depth_limit)
            ]
            for x_ancilla in range(len(self._x_checks))
        ]

        self._z_visit_locs = [
            [
                (
                    self.model.NewIntVar(
                        b.xmin, b.xmax, f"ancilla_z_{z_ancilla}_{t}_x"
                    ),
                    self.model.NewIntVar(
                        b.ymin, b.ymax, f"ancilla_z_{z_ancilla}_{t}_y"
                    ),
                )
                for t in range(self.depth_limit)
            ]
            for z_ancilla in range(len(self._z_checks))
        ]

        self._lights = [
            self.model.NewBoolVar(f"light_{i}")
            for i in range(self.depth_limit)
        ]

    def _break_grid_symmetry(self):
        """Break grid symmetry by centering qubit distribution."""

        def _concat_xy(pairs):
            out = []
            for xi, yi in pairs:
                out += [xi, yi]
            return out

        def _build_doubled_vars():
            """
            Build doubled variables X=2x, Y=2y (IntVars).
            Keeps everything integral even if center is half-integer.
            """
            pairs2 = []
            for i, (x, y) in enumerate(self._qubit_locs):
                X = self.model.NewIntVar(
                    2 * self.bound.xmin,
                    2 * self.bound.xmax,
                    f"X2_{i}",
                )
                Y = self.model.NewIntVar(
                    2 * self.bound.ymin,
                    2 * self.bound.ymax,
                    f"Y2_{i}",
                )
                self.model.Add(X == 2 * x)
                self.model.Add(Y == 2 * y)
                pairs2.append((X, Y))
            return pairs2

        def _apply_transform_matrix(pairs2, CX2, CY2, M, name):
            """
            Apply p' = c + M (p - c) around center c = (CX2/2, CY2/2) in doubled coords.
            pairs2: list of (X,Y) IntVars, X=2x, Y=2y
            CX2, CY2: ints (xmin + xmax), (ymin + ymax)
            M: (a,b,c,d) with entries in {-1,0,1}
            """
            a, b, c, d = M
            out = []
            for i, (X, Y) in enumerate(pairs2):
                Xp = self.model.NewIntVar(
                    2 * self.bound.xmin,
                    2 * self.bound.xmax,
                    f"{name}_X_{i}",
                )
                Yp = self.model.NewIntVar(
                    2 * self.bound.ymin,
                    2 * self.bound.ymax,
                    f"{name}_Y_{i}",
                )
                # (X' - CX2) = a*(X - CX2) + b*(Y - CY2)
                self.model.Add(
                    Xp == a * X + b * Y + CX2 - a * CX2 - b * CY2
                )
                # (Y' - CY2) = c*(X - CX2) + d*(Y - CY2)
                self.model.Add(
                    Yp == c * X + d * Y + CY2 - c * CX2 - d * CY2
                )
                out.append((Xp, Yp))
            return out

        def add_lex_leq(model, lhs, rhs, name="lex"):
            """
            Enforce [lhs] <=_lex [rhs] without using AddLexLessOrEqual.
            Works for IntVar / LinearExpr lists.

            Idea:
            prefix[i] == True  <=>  all lhs[:i] == rhs[:i]
            If prefix[i] is True, force lhs[i] <= rhs[i].
            Then update prefix[i+1] <-> prefix[i] & (lhs[i] == rhs[i]).
            """
            assert len(lhs) == len(rhs)
            n = len(lhs)

            # prefix[0] = True (all-zero-length prefix equal)
            prefix = [
                model.NewBoolVar(f"{name}_pref_{i}")
                for i in range(n + 1)
            ]
            model.Add(prefix[0] == 1)

            for i in range(n):
                # If all previous components equal, current must satisfy <=
                model.Add(lhs[i] <= rhs[i]).OnlyEnforceIf(prefix[i])

                # eq_i  <->  lhs[i] == rhs[i]
                eq_i = model.NewBoolVar(f"{name}_eq_{i}")
                model.Add(lhs[i] == rhs[i]).OnlyEnforceIf(eq_i)
                model.Add(lhs[i] != rhs[i]).OnlyEnforceIf(eq_i.Not())

                # prefix[i+1] <-> prefix[i] & eq_i
                model.AddBoolAnd([prefix[i], eq_i]).OnlyEnforceIf(
                    prefix[i + 1]
                )
                model.AddImplication(prefix[i + 1], prefix[i])
                model.AddImplication(prefix[i + 1], eq_i)

            # (Optional) Return whether the vectors are fully equal.
            return prefix[-1]

        def add_d4_lex_leader_about_center():
            """
            Enforce that the original vector (2x,2y) is lexicographically
            <= all its D4 transforms
            about the rectangle center. This keeps exactly one orientation
            per D4 orbit
            without excluding any valid unlabeled solution.
            """
            # doubled center constants (always integers)
            CX2 = self.bound.xmin + self.bound.xmax  # = 2*cx
            CY2 = self.bound.ymin + self.bound.ymax  # = 2*cy

            # original doubled variables
            pairs2 = _build_doubled_vars()
            V2 = _concat_xy(pairs2)
            # --- D4 lex-leader about the rectangle center (matrix-based,
            # doubled coords) ---

            # 2x2 matrices for D4 (rotations + reflections)
            MATS = {
                # "R0":    ( 1,  0,  0,  1),
                "R90": (0, -1, 1, 0),
                "R180": (-1, 0, 0, -1),
                "R270": (0, 1, -1, 0),
                "RefX": (
                    1,
                    0,
                    0,
                    -1,
                ),  # reflect across horizontal axis through center
                "RefY": (
                    -1,
                    0,
                    0,
                    1,
                ),  # reflect across vertical axis through center
                "RefD1": (
                    0,
                    1,
                    1,
                    0,
                ),  # reflect across y=x through center
                "RefD2": (
                    0,
                    -1,
                    -1,
                    0,
                ),  # reflect across y=-x through center
            }

            # compare to each non-identity transform
            for name, M in MATS.items():
                V2_g = _concat_xy(
                    _apply_transform_matrix(pairs2, CX2, CY2, M, name)
                )
                add_lex_leq(self.model, V2, V2_g, name=f"lex_{name}")

            # (Optional) remove label/permutation symmetry among
            # indistinguishable points:
            # for i in range(len(self._qubit_locs) - 1):
            #     xi, yi = self._qubit_locs[i]
            #     xj, yj = self._qubit_locs[i+1]
            #     self.model.AddLexLessOrEqual([xi, yi], [xj, yj])

        add_d4_lex_leader_about_center()
        # Collect all coordinates
        x_coords = [loc[0] for loc in self._qubit_locs]
        y_coords = [loc[1] for loc in self._qubit_locs]

        # Create variables for max and min
        min_x = self.model.NewIntVar(
            self.bound.ymin, self.bound.ymax, "min_x"
        )
        min_y = self.model.NewIntVar(
            self.bound.ymin, self.bound.ymax, "min_y"
        )

        # max_y == max(y_coords), min_y == min(y_coords)
        self.model.AddMinEquality(min_x, x_coords)
        self.model.AddMinEquality(min_y, y_coords)

        # Constrain relative to bounds
        self.model.Add(min_x >= self.bound.xmin + 1)
        self.model.Add(min_y >= self.bound.ymin + 1)

        self.model.AddMaxEquality(self.bound.xmax - 1, x_coords)
        self.model.AddMaxEquality(self.bound.ymax - 1, y_coords)

        self.model.Add(self._lights[0] == 1)
        self.model.Add(self._lights[-1] == 1)
        self.model.Add(sum(self._lights) >= self.min_depth)

    def _link_location_constraints(self) -> None:
        """Link data qubit positions to ancilla visit locations at each time."""

        # unify X/Z handling
        families = [
            (self._x_orders, self._x_visit_locs),
            (self._z_orders, self._z_visit_locs),
        ]
        for t in range(self.depth_limit):
            for q, (qx, qy) in enumerate(self._qubit_locs):
                # ancilla a applies a gate to qubit q exactly
                # when it is at that qubit’s location
                # and the control light is active,
                # and the schedule records this time.
                q_idx = self.bound.encoder_idx(self.model, qx, qy)

                for orders, visit_locs in families:
                    for a, locs in enumerate(visit_locs):
                        # Bool: iif ancilla a visits qubit q at time t ?
                        on_t = self.model.NewBoolVar(
                            f"{a}_on_{q}_t{t}"
                        )
                        # Bool: iif applying the gate (a,q) at time t ?
                        apply_t = self.model.NewBoolVar(
                            f"apply_{a}_{q}_t{t}"
                        )

                        # on_t <=> ancilla a visits qubit q at time t
                        a_idx = self.bound.encoder_idx(
                            self.model, locs[t][0], locs[t][1]
                        )
                        self.model.Add(a_idx == q_idx).OnlyEnforceIf(
                            on_t
                        )
                        self.model.Add(a_idx != q_idx).OnlyEnforceIf(
                            on_t.Not()
                        )

                        # apply_t <=> orders[a][q] == t
                        # (ancilla a applies to qubit q at time t)
                        apply_t = self.model.NewBoolVar(
                            f"apply_{a}_{q}_t{t}"
                        )
                        self.model.Add(
                            orders[a][q] == t
                        ).OnlyEnforceIf(apply_t)
                        self.model.Add(
                            orders[a][q] != t
                        ).OnlyEnforceIf(apply_t.Not())

                        # Equivalence: apply_t  <=>  (on_t AND light[t])
                        # (on_t ∧ light[t]) => apply_t
                        # i.e. ~on_t OR ~light[t] OR apply_t
                        self.model.AddBoolOr(
                            [
                                on_t.Not(),
                                self._lights[t].Not(),
                                apply_t,
                            ]
                        )
                        # apply_t => on_t  and  apply_t => light[t]
                        self.model.AddImplication(apply_t, on_t)
                        self.model.AddImplication(
                            apply_t, self._lights[t]
                        )

                        # light[t] & ~apply_t => ~on_t
                        # redundant for correctness, but it can help tighten the model
                        self.model.AddBoolOr(
                            [
                                self._lights[t].Not(),
                                apply_t,
                                on_t.Not(),
                            ]
                        )

    def _add_locations_constraints(self) -> None:
        """Ensure each data qubit occupies a unique coordinate."""

        self.model.AddAllDifferent(
            [
                self.bound.encoder_idx(self.model, loc[0], loc[1])
                for loc in self._qubit_locs
            ]
        )
        for t in range(self.depth_limit):
            locs = [
                self.bound.encoder_idx(
                    self.model, x_locs[t][0], x_locs[t][1]
                )
                for x_locs in self._x_visit_locs
            ] + [
                self.bound.encoder_idx(
                    self.model, z_locs[t][0], z_locs[t][1]
                )
                for z_locs in self._z_visit_locs
            ]
            self.model.AddAllDifferent(locs)

    def _check_move(self) -> None:
        """Add movement predicates between successive ancilla positions."""

        max_delta = max(
            self.bound.xmax - self.bound.xmin,
            self.bound.ymax - self.bound.ymin,
        )
        for t in range(self.depth_limit - 1):
            moves: List[Tuple[cp_model.BoolVar, DirectedLine]] = []

            for locs in self._x_visit_locs + self._z_visit_locs:
                x0, y0 = locs[t]
                x1, y1 = locs[t + 1]
                same_x = self.model.NewBoolVar(f"same_x_{locs}_{t}")
                same_y = self.model.NewBoolVar(f"same_y_{locs}_{t}")

                self.model.Add(x0 == x1).OnlyEnforceIf(same_x)
                self.model.Add(x0 != x1).OnlyEnforceIf(same_x.Not())
                self.model.Add(y0 == y1).OnlyEnforceIf(same_y)
                self.model.Add(y0 != y1).OnlyEnforceIf(same_y.Not())

                move_i = self.model.NewBoolVar(f"mov_{locs}_{t}")
                self.model.AddBoolAnd([same_x, same_y]).OnlyEnforceIf(
                    move_i.Not()
                )
                self.model.AddBoolOr(
                    [same_x.Not(), same_y.Not()]
                ).OnlyEnforceIf(move_i)

                moves.append(
                    (
                        move_i,
                        DirectedLine.from_nodes((x0, y0), (x1, y1)),
                    )
                )

            for idx_i, (mi, edge_i) in enumerate(moves):
                for idx_j, (mj, edge_j) in enumerate(
                    moves[idx_i + 1 :]
                ):
                    both = self.model.NewBoolVar(
                        f"move_pair_{t}_{idx_i}_{idx_j}"
                    )
                    self.model.AddBoolAnd([mi, mj]).OnlyEnforceIf(
                        both
                    )
                    self.model.AddBoolOr(
                        [mi.Not(), mj.Not()]
                    ).OnlyEnforceIf(both.Not())
                    self.predicate(edge_i, edge_j).add_constraints(
                        self.model, max_delta, only_if=both
                    )

    def _build_solution(self, solver):
        visit = super()._build_solution(solver)
        locs = AtomLocations(
            data_locations=[
                (solver.value(loc[0]), solver.value(loc[1]))
                for loc in self._qubit_locs
            ],
            x_visit_locations=[
                [
                    (solver.value(loc[0]), solver.value(loc[1]))
                    for loc in pic
                ]
                for pic in self._x_visit_locs
            ],
            z_visit_locations=[
                [
                    (solver.value(loc[0]), solver.value(loc[1]))
                    for loc in pic
                ]
                for pic in self._z_visit_locs
            ],
            light=[solver.value(lit) == 1 for lit in self._lights],
        )
        return (visit, locs)

    def _build_solver(self, max_seconds) -> cp_model.CpSolver:
        solver = super()._build_solver(max_seconds)
        solver.parameters.search_branching = cp_model.LP_SEARCH
        return solver
