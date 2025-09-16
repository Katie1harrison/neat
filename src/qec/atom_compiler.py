from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Type

from loguru import logger
from ortools.sat.python import cp_model

from qec.grid import Bounds, DirectedLine, EdgePairPredicate
from qec.scheduler import VisitationModel, VisitationResult


@dataclass
class AtomLocations:
    """Locations of data qubits and ancilla visits."""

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
            for x_ancilla in range(len(self.x_checks))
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
            for z_ancilla in range(len(self.z_checks))
        ]

    def _break_grid_symmetry(self):
        """Break grid symmetry by centering qubit distribution."""
        double_x_center = self.bound.xmin + self.bound.xmax
        double_y_center = self.bound.ymin + self.bound.ymax

        double_sum_x = (
            2 * sum([loc[0] for loc in self._qubit_locs])
            - len(self._qubit_locs) * double_x_center
        )
        double_sum_y = (
            2 * sum([loc[1] for loc in self._qubit_locs])
            - len(self._qubit_locs) * double_y_center
        )

        # Horizontal reflection：（Sx, Sy） - > (-Sx, Sy)
        # Vertical reflection: （Sx, Sy） - > (Sx, -Sy)
        # 90 degree rotation: （Sx, Sy） - > (-Sy, Sx)
        self.model.Add(double_sum_x >= 0)  # break horizontal reflection
        self.model.Add(double_sum_y >= 0)  # break vertical reflection
        self.model.Add(double_sum_y >= double_sum_x)  # break 90 degree rotation

    def _link_location_constraints(self) -> None:
        """Link data qubit positions to ancilla visit locations at each time."""

        for t in range(self.depth_limit):
            for qubit in range(self.num_data_qubits):
                for x, x_loc in enumerate(self._x_visit_locs):
                    flag = self.model.NewBoolVar(f"x_{x}_d{qubit}_t{t}")
                    # flag <==> x ancilla visit data qubit now
                    self.model.Add(self._x_orders[x][qubit] == t).OnlyEnforceIf(flag)
                    self.model.Add(self._x_orders[x][qubit] != t).OnlyEnforceIf(
                        flag.Not()
                    )
                    # flag <==> x ancilla loc at data qubit loc now
                    self.model.Add(
                        self._qubit_locs[qubit][0] == x_loc[t][0]
                    ).OnlyEnforceIf(flag)
                    self.model.Add(
                        self._qubit_locs[qubit][1] == x_loc[t][1]
                    ).OnlyEnforceIf(flag)

                for z, z_loc in enumerate(self._z_visit_locs):
                    flag = self.model.NewBoolVar(f"z_{z}_d{qubit}_t{t}")

                    self.model.Add(self._z_orders[z][qubit] == t).OnlyEnforceIf(flag)
                    self.model.Add(self._z_orders[z][qubit] != t).OnlyEnforceIf(
                        flag.Not()
                    )

                    self.model.Add(
                        self._qubit_locs[qubit][0] == z_loc[t][0]
                    ).OnlyEnforceIf(flag)
                    self.model.Add(
                        self._qubit_locs[qubit][1] == z_loc[t][1]
                    ).OnlyEnforceIf(flag)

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
                self.bound.encoder_idx(self.model, x_locs[t][0], x_locs[t][1])
                for x_locs in self._x_visit_locs
            ] + [
                self.bound.encoder_idx(self.model, z_locs[t][0], z_locs[t][1])
                for z_locs in self._z_visit_locs
            ]
            self.model.AddAllDifferent(locs)

    def _check_move(self) -> None:
        """Add movement predicates between successive ancilla positions."""

        max_delta = max(
            self.bound.xmax - self.bound.xmin, self.bound.ymax - self.bound.ymin
        )
        for t in range(self.depth_limit - 1):
            moves: List[Tuple[cp_model.BoolVar, DirectedLine]] = []

            for x_ancilla in range(len(self.x_checks)):
                x0, y0 = self._x_visit_locs[x_ancilla][t]
                x1, y1 = self._x_visit_locs[x_ancilla][t + 1]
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
                x0, y0 = self._z_visit_locs[z_ancilla][t]
                x1, y1 = self._z_visit_locs[z_ancilla][t + 1]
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
                    (solver.value(loc[0]), solver.value(loc[1]))
                    for loc in self._qubit_locs
                ],
                x_visit_locations=[
                    [(solver.value(loc[0]), solver.value(loc[1])) for loc in pic]
                    for pic in self._x_visit_locs
                ],
                z_visit_locations=[
                    [(solver.value(loc[0]), solver.value(loc[1])) for loc in pic]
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
