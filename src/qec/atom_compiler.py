from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Type

from loguru import logger
from ortools.sat.python import cp_model

from qec.grid import Bounds, DirectedLine, EdgePairPredicate
from qec.scheduler import VisitationModel, VisitationResult


@dataclass
class AtomLocations:
    data_locations: List[Tuple[int, int]]
    x_visit_locations: List[List[Tuple[int, int]]]
    z_visit_locations: List[List[Tuple[int, int]]]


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

        self._qubit_locs = None
        self._x_visit_locs = None
        self._z_visit_locs = None

    def decode_idx_to_loc(self, idx: int) -> Tuple[int, int]:
        """
        decode idx to locations by row.
        for y_min = 0, y_max=4:
        0 1 2 3 4
        5 6 7 8 9
        """
        row_width = self.bound.ymax - self.bound.ymin + 1
        return (idx % (row_width), idx // row_width)

    def _decode_vars(
        self, idx: cp_model.IntVar, name: str = ""
    ) -> Tuple[cp_model.IntVar, cp_model.IntVar]:
        # Domains
        x = self.model.NewIntVar(self.bound.xmin, self.bound.xmax, f"{name}_x")
        y = self.model.NewIntVar(self.bound.ymin, self.bound.ymax, f"{name}_y")

        # q = idx // H, r = idx % H
        q = self.model.NewIntVar(0, (self.bound.xmax - self.bound.xmin), f"{name}_q")
        r = self.model.NewIntVar(0, (self.bound.ymax - self.bound.ymin), f"{name}_r")

        # CP-SAT helpers:
        #   q = idx // H
        #   r = idx %  H
        self.model.AddDivisionEquality(q, idx, self.bound.row_width)
        self.model.AddModuloEquality(r, idx, self.bound.row_width)

        # Shift back to original coordinates
        self.model.Add(x == q + self.bound.xmin)
        self.model.Add(y == r + self.bound.ymin)

        return x, y

    def _create_loc_variables(self) -> None:
        """Create coordinate variables for data qubits and ancilla visits."""
        self._qubit_locs = [
            self.model.NewIntVar(0, self.bound.size, f"data_{q}")
            for q in range(self.num_data_qubits)
        ]

        self._x_visit_locs = [
            [
                self.model.NewIntVar(0, self.bound.size, f"ancilla_x_{x_ancilla}_{t}")
                for t in range(self.depth_limit)
            ]
            for x_ancilla in range(len(self.x_checks))
        ]

        self._z_visit_locs = [
            [
                self.model.NewIntVar(0, self.bound.size, f"ancilla_z_{z_ancilla}_{t}")
                for t in range(self.depth_limit)
            ]
            for z_ancilla in range(len(self.z_checks))
        ]

    def _build_model(self, depth_limit: int) -> None:
        super()._build_model(depth_limit)
        self._create_loc_variables()
        self._add_locations_constraints()
        self._link_location_constraints()
        self._check_move()

    def _link_location_constraints(self) -> None:
        """Link data qubit positions to ancilla visit locations at each time."""

        for t in range(self.depth_limit):
            for qubit in range(self.num_data_qubits):
                for x_ancilla in range(len(self.x_checks)):
                    flag = self.model.NewBoolVar(f"x_{x_ancilla}_d{qubit}_t{t}")
                    # flag <==> x ancilla visit data qubit now
                    self.model.Add(self._x_orders[x_ancilla][qubit] == t).OnlyEnforceIf(
                        flag
                    )
                    self.model.Add(self._x_orders[x_ancilla][qubit] != t).OnlyEnforceIf(
                        flag.Not()
                    )
                    # flag <==> x ancilla loc at data qubit loc now
                    self.model.Add(
                        self._qubit_locs[qubit] == self._x_visit_locs[x_ancilla][t]
                    ).OnlyEnforceIf(flag)

                for z_ancilla in range(len(self.z_checks)):
                    flag = self.model.NewBoolVar(f"z_{z_ancilla}_d{qubit}_t{t}")

                    self.model.Add(self._z_orders[z_ancilla][qubit] == t).OnlyEnforceIf(
                        flag
                    )
                    self.model.Add(self._z_orders[z_ancilla][qubit] != t).OnlyEnforceIf(
                        flag.Not()
                    )

                    self.model.Add(
                        self._qubit_locs[qubit] == self._z_visit_locs[z_ancilla][t]
                    ).OnlyEnforceIf(flag)

    def _add_locations_constraints(self) -> None:
        """Ensure each qubit occupies a unique coordinate."""

        # data qubit locations
        self.model.AddAllDifferent(self._qubit_locs)

        for t in range(self.depth_limit):
            ancilla_locs = [locs[t] for locs in self._x_visit_locs]
            ancilla_locs.extend([locs[t] for locs in self._z_visit_locs])

            # t tick ancilla qubit locations
            self.model.AddAllDifferent(ancilla_locs)

    def _check_move(self) -> None:
        """Add movement predicates between successive ancilla positions."""

        max_delta = max(
            self.bound.xmax - self.bound.xmin, self.bound.ymax - self.bound.ymin
        )
        for t in range(self.depth_limit - 1):
            moves: List[Tuple[cp_model.BoolVar, DirectedLine]] = []

            for x_ancilla in range(len(self.x_checks)):
                x0, y0 = self._decode_vars(
                    self._x_visit_locs[x_ancilla][t], f"x_{x_ancilla}_{t}"
                )
                x1, y1 = self._decode_vars(
                    self._x_visit_locs[x_ancilla][t + 1], f"x_{x_ancilla}_{t+1}"
                )
                same_x = self.model.NewBoolVar(f"same_x_x{x_ancilla}_{t}")
                same_y = self.model.NewBoolVar(f"same_y_x{x_ancilla}_{t}")

                self.model.Add(x0 == x1).OnlyEnforceIf(same_x)
                self.model.Add(x0 != x1).OnlyEnforceIf(same_x.Not())
                self.model.Add(y0 == y1).OnlyEnforceIf(same_y)
                self.model.Add(y0 != y1).OnlyEnforceIf(same_y.Not())

                move_i = self.model.NewBoolVar(f"mov_x_{x_ancilla}_{t}")
                self.model.AddBoolAnd([same_x, same_y]).OnlyEnforceIf(move_i.Not())
                self.model.AddBoolOr([same_x.Not(), same_y.Not()]).OnlyEnforceIf(move_i)
                moves.append((move_i, DirectedLine.from_nodes((x0, y0), (x1, y1))))

            for z_ancilla in range(len(self.z_checks)):
                x0, y0 = self._decode_vars(
                    self._z_visit_locs[z_ancilla][t], f"z_{z_ancilla}_{t}"
                )
                x1, y1 = self._decode_vars(
                    self._z_visit_locs[z_ancilla][t + 1], f"z_{z_ancilla}_{t+1}"
                )
                same_x = self.model.NewBoolVar(f"same_x_z{z_ancilla}_{t}")
                same_y = self.model.NewBoolVar(f"same_y_z{z_ancilla}_{t}")
                self.model.Add(x0 == x1).OnlyEnforceIf(same_x)
                self.model.Add(x0 != x1).OnlyEnforceIf(same_x.Not())
                self.model.Add(y0 == y1).OnlyEnforceIf(same_y)
                self.model.Add(y0 != y1).OnlyEnforceIf(same_y.Not())
                move_i = self.model.NewBoolVar(f"mov_z_{z_ancilla}_{t}")
                self.model.AddBoolAnd([same_x, same_y]).OnlyEnforceIf(move_i.Not())
                self.model.AddBoolOr([same_x.Not(), same_y.Not()]).OnlyEnforceIf(move_i)
                moves.append((move_i, DirectedLine.from_nodes((x0, y0), (x1, y1))))

            for idx_i, (mi, edge_i) in enumerate(moves):
                for idx_j, (mj, edge_j) in enumerate(moves[idx_i + 1 :]):
                    both = self.model.NewBoolVar(f"move_pair_{t}_{idx_i}_{idx_j}")
                    self.model.AddBoolAnd([mi, mj]).OnlyEnforceIf(both)
                    self.model.AddBoolOr([mi.Not(), mj.Not()]).OnlyEnforceIf(both.Not())
                    self.predicate(edge_i, edge_j).add_constraints(
                        self.model, max_delta, only_if=both
                    )

    def solve(self, depth_limit: int, max_seconds: int) -> Optional[VisitationResult]:
        """Build and solve the model with ``depth_limit`` within ``max_seconds``."""
        logger.info(f"try solve the schedule within {max_seconds}s")

        self._build_model(depth_limit)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = max_seconds
        status = solver.Solve(self.model)
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            logger.info(f"Perfect Solution for T_max = {self.depth_limit}:")
            vis = VisitationResult(
                x_check_orders=[
                    [solver.Value(d) for d in ancilla] for ancilla in self._x_orders
                ],
                z_check_orders=[
                    [solver.Value(d) for d in ancilla] for ancilla in self._z_orders
                ],
            )
            locs = AtomLocations(
                data_locations=[
                    self.decode_idx_to_loc(solver.Value(loc))
                    for loc in self._qubit_locs
                ],
                x_visit_locations=[
                    [self.decode_idx_to_loc(solver.Value(loc)) for loc in pic]
                    for pic in self._x_visit_locs
                ],
                z_visit_locations=[
                    [self.decode_idx_to_loc(solver.Value(loc)) for loc in pic]
                    for pic in self._z_visit_locs
                ],
            )
            return (vis, locs)
        if status == cp_model.INFEASIBLE:
            logger.critical("No solution exists! (no timeout problem)")
        elif status == cp_model.UNKNOWN:
            logger.critical("No solution found within time limit (timeout).")
        elif status == cp_model.MODEL_INVALID:
            logger.critical("The model is invalid — check constraints/variables.")
        else:
            logger.error("Error: Unexpected solver status!")
        return None
