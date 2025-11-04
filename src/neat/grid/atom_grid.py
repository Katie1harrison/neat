"""
add location variables and constraints to visitation model
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, Union

from loguru import logger
from ortools.sat.python import cp_model

from neat.sat import add_lex_leq
from neat.scheduler import (
    VisitationModel,
    VisitationResult,
    max_row_column_weight,
)

from .geometry import (
    Bounds,
    DirectedLine,
)
from .predicates import EdgePairPredicate
from .symmetry import MATS, apply_transform_matrix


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

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable representation of the locations."""

        return {
            "data_locations": [list(loc) for loc in self.data_locations],
            "x_visit_locations": [
                [list(loc) for loc in ancilla_visits]
                for ancilla_visits in self.x_visit_locations
            ],
            "z_visit_locations": [
                [list(loc) for loc in ancilla_visits]
                for ancilla_visits in self.z_visit_locations
            ],
            "light": list(self.light),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "AtomLocations":
        """Reconstruct :class:`AtomLocations` from a dictionary."""

        def _as_tuple_list(
            locations: List[List[int]],
        ) -> List[Tuple[int, int]]:
            return [tuple(int(coord) for coord in loc) for loc in locations]

        def _as_nested_tuple_list(
            locations: List[List[List[int]]]
        ) -> List[List[Tuple[int, int]]]:
            return [_as_tuple_list(ancilla) for ancilla in locations]

        return cls(
            data_locations=_as_tuple_list(payload["data_locations"]),
            x_visit_locations=_as_nested_tuple_list(
                payload["x_visit_locations"]
            ),
            z_visit_locations=_as_nested_tuple_list(
                payload["z_visit_locations"]
            ),
            light=[bool(value) for value in payload["light"]],
        )

    def to_json_file(self, path: Union[str, Path]) -> None:
        """Write the atom locations to a JSON file."""

        with Path(path).open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def from_json_file(cls, path: Union[str, Path]) -> "AtomLocations":
        """Load atom locations from a JSON file."""

        with Path(path).open("r", encoding="utf-8") as handle:
            payload: Dict[str, Any] = json.load(handle)
        return cls.from_dict(payload)


class AtomVisitationModel(VisitationModel):
    """Visitation model extended with spatial coordinates for qubits/ancilla."""

    def __init__(
        self,
        x_checks,
        z_checks,
        bound: Bounds,
        predicate: Type[EdgePairPredicate],
        symmetry_level: int = 1
    ) -> None:
        super().__init__(
            x_checks, z_checks, symmetry_level=symmetry_level
        )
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

    def _build_model(self, depth_limit: int) -> None:
        super()._build_model(depth_limit)
        self._create_loc_variables()

        self._lights_constraints()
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

    def _lights_constraints(self):
        if self.depth_limit >= 1:
            self.model.Add(self._lights[0] == 1)
            self.model.Add(self._lights[-1] == 1)

        row_x, col_x = max_row_column_weight(self._x_checks)
        row_z, col_z = max_row_column_weight(self._z_checks)
        min_depth: int = max(row_x, col_x, row_z, col_z)
        self.model.Add(sum(self._lights) >= min_depth)

    def _break_grid_symmetry(self):
        if self.symmetry_level == 0:
            return
        if self.symmetry_level == 1:
            self._easy_grid_breaker()
        else:
            self._lex_grid_breaker()

    def _easy_grid_breaker(self):
        """Break grid symmetry by centering qubit distribution."""
        double_x_center = self.bound.xmin + self.bound.xmax
        double_y_center = self.bound.ymin + self.bound.ymax

        double_sum_x = (
            2 * sum(loc[0] for loc in self._qubit_locs)
            - len(self._qubit_locs) * double_x_center
        )
        double_sum_y = (
            2 * sum(loc[1] for loc in self._qubit_locs)
            - len(self._qubit_locs) * double_y_center
        )

        # Horizontal reflection：（Sx, Sy） - > (-Sx, Sy)
        # Vertical reflection: （Sx, Sy） - > (Sx, -Sy)
        # 90 degree rotation: （Sx, Sy） - > (-Sy, Sx)
        self.model.Add(
            double_sum_x >= 0
        )  # break horizontal reflection
        self.model.Add(double_sum_y >= 0)  # break vertical reflection
        self.model.Add(
            double_sum_y >= double_sum_x
        )  # break 90 degree rotation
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

    def _lex_grid_breaker(self):
        """
        Enforce that the original vector (2x,2y) is lexicographically
        <= all its D4 transforms
        about the rectangle center. This keeps exactly one orientation
        per D4 orbit
        without excluding any valid unlabeled solution.
        """

        def _concat_xy(pairs):
            out = []
            for xi, yi in pairs:
                out += [xi, yi]
            return out

        # original variables
        flat_loc = _concat_xy(self._qubit_locs)
        # --- D4 lex-leader about the rectangle center (matrix-based,
        # doubled coords) ---

        # compare to each non-identity transform
        for name, M in MATS.items():
            v2_g = _concat_xy(
                apply_transform_matrix(
                    self.model, self.bound, self._qubit_locs, M, name
                )
            )
            add_lex_leq(
                self.model, flat_loc, v2_g, name=f"lex_{name}"
            )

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
