"""CP-SAT based visitation scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from loguru import logger
from ortools.sat.python import cp_model

from .core import CNOTGate, GateLayer, Qubit, Schedule


@dataclass
class CodeLayout:
    x_ancillas: List[Qubit]
    z_ancillas: List[Qubit]
    data_qubits: List[Qubit]


@dataclass
class ScheduleInfo:
    full_schedule: Schedule
    x_schedule: Schedule
    z_schedule: Schedule


@dataclass
class VisitationResult:
    """Solution to visitation constraints for X and Z checks."""

    x_check_orders: List[List[int]]
    z_check_orders: List[List[int]]


class VisitationModel:
    """CP-SAT model for the visitation scheduling problem."""

    def __init__(self, x_checks, z_checks) -> None:
        self.x_checks = x_checks
        self.z_checks = z_checks
        self.model: cp_model.CpModel | None = None
        self._x_access = self._z_access = None
        self._t_x = self._t_z = None
        self.depth_limit: int = 0

    @property
    def num_data_qubits(self) -> int:
        assert len(self.x_checks[0]) == len(self.z_checks[0])
        return len(self.x_checks[0])

    def _build_model(self, depth_limit: int) -> None:
        self.depth_limit = depth_limit
        self.model = cp_model.CpModel()
        self._x_access, self._t_x = self._create_variables(self.x_checks, "X")
        self._z_access, self._t_z = self._create_variables(self.z_checks, "Z")
        self._apply_check_matrix(self.x_checks, self._x_access)
        self._apply_check_matrix(self.z_checks, self._z_access)
        self._add_data_qubit_constraints()
        self._add_ancilla_constraints()
        self._link_time_variables()
        self._add_commutation_constraints()

    def _create_variables(self, matrix, prefix):
        access = [
            [
                [
                    self.model.NewBoolVar(f"{prefix}_{i}_{j}_{k}")
                    for k in range(self.depth_limit)
                ]
                for j in range(len(matrix[0]))
            ]
            for i in range(len(matrix))
        ]
        times = [
            [
                self.model.NewIntVar(-1, self.depth_limit - 1, f"T_{prefix}_{i}_{j}")
                for j in range(len(matrix[0]))
            ]
            for i in range(len(matrix))
        ]
        return access, times

    def _apply_check_matrix(self, matrix, access):
        for i, row in enumerate(matrix):
            for j, val in enumerate(row):
                self.model.Add(sum(access[i][j]) == (1 if val else 0))

    def _add_data_qubit_constraints(self):
        for d in range(self.num_data_qubits):
            for t in range(self.depth_limit):
                self.model.Add(
                    sum(self._x_access[x][d][t] for x in range(len(self.x_checks)))
                    + sum(self._z_access[z][d][t] for z in range(len(self.z_checks)))
                    <= 1
                )

    def _add_ancilla_constraints(self):
        for access in (self._x_access, self._z_access):
            for ops in access:
                for t in range(self.depth_limit):
                    self.model.Add(sum(op[t] for op in ops) <= 1)

    def _link_time_variables(self):
        for access, times in ((self._x_access, self._t_x), (self._z_access, self._t_z)):
            for i, ops in enumerate(access):
                for j, choices in enumerate(ops):
                    self.model.Add(
                        times[i][j] == sum((k + 1) * v for k, v in enumerate(choices)) - 1
                    )

    def _add_commutation_constraints(self):
        for x_idx, x_row in enumerate(self.x_checks):
            for z_idx, z_row in enumerate(self.z_checks):
                common = [k for k, (x, z) in enumerate(zip(x_row, z_row)) if x and z]
                if not common:
                    continue
                comps = []
                for k in common:
                    cmp_var = self.model.NewBoolVar(f"cmp_x{x_idx}_z{z_idx}_k{k}")
                    self.model.Add(self._t_x[x_idx][k] < self._t_z[z_idx][k]).OnlyEnforceIf(cmp_var)
                    self.model.Add(self._t_x[x_idx][k] >= self._t_z[z_idx][k]).OnlyEnforceIf(
                        cmp_var.Not()
                    )
                    comps.append(cmp_var)
                parity = self.model.NewIntVar(0, len(common) // 2, f"even_x{x_idx}_z{z_idx}")
                self.model.Add(sum(comps) == 2 * parity)

    def solve(self, depth_limit: int, max_seconds: int) -> Optional[VisitationResult]:
        logger.info(f"try solve the schedule within {max_seconds}s")
        self._build_model(depth_limit)
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = max_seconds
        status = solver.Solve(self.model)
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return VisitationResult(
                x_check_orders=[[solver.Value(d) for d in anc] for anc in self._t_x],
                z_check_orders=[[solver.Value(d) for d in anc] for anc in self._t_z],
            )
        if status == cp_model.INFEASIBLE:
            logger.critical("No solution exists! (no timeout problem)")
        elif status == cp_model.UNKNOWN:
            logger.critical("No solution found within time limit (timeout).")
        elif status == cp_model.MODEL_INVALID:
            logger.critical("The model is invalid — check constraints/variables.")
        else:
            logger.error("Error: Unexpected solver status!")
        return None

    def find_min_depth(self, initial_depth: int = 1, max_attempts: int = 20, max_seconds: int = 300) -> Optional[VisitationResult]:
        for depth in range(initial_depth, max_attempts):
            logger.info(f"Attempting T_max = {depth}")
            result = self.solve(depth, max_seconds)
            if result:
                return result
        return None


def max_row_column_weight(matrix: np.ndarray) -> Tuple[int, int]:
    row_weights = np.sum(matrix, axis=1)
    max_row_weight = int(np.max(row_weights))
    col_weights = np.sum(matrix, axis=0)
    max_col_weight = int(np.max(col_weights))
    return max_row_weight, max_col_weight


def convert_smt_schedule(visit: VisitationResult, layout: CodeLayout) -> ScheduleInfo:
    def _build_time_schedule(time_matrix, ancillas, reverse: bool = False) -> Schedule:
        schedule = Schedule([[] for _ in range(t_max + 1)])
        for ancilla, times in zip(ancillas, time_matrix):
            for idx, tick in enumerate(times):
                if tick == -1:
                    continue
                control, target = (
                    (layout.data_qubits[idx], ancilla) if reverse else (ancilla, layout.data_qubits[idx])
                )
                schedule[tick].append(CNOTGate(control, target))
        return schedule

    max_time_x = max(max(row) for row in visit.x_check_orders)
    max_time_z = max(max(row) for row in visit.z_check_orders)
    t_max = max(max_time_x, max_time_z)

    schedule_x = _build_time_schedule(visit.x_check_orders, layout.x_ancillas)
    schedule_z = _build_time_schedule(visit.z_check_orders, layout.z_ancillas, reverse=True)

    schedule = schedule_x.combine(schedule_z)
    return ScheduleInfo(full_schedule=schedule, x_schedule=schedule_x, z_schedule=schedule_z)
