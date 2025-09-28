"""CP-SAT based visitation scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Optional

from loguru import logger
from ortools.sat.python import cp_model

from qec.sat import add_lex_leq

from .utils import (
    CodeLayout,
    ScheduleInfo,
    VisitOrder,
    build_time_schedule,
)


@dataclass
class VisitationResult:
    """Solution to visitation constraints for X and Z checks."""

    x_check_orders: VisitOrder
    z_check_orders: VisitOrder

    def __post_init__(self):
        assert (
            self.x_check_orders.num_data_qubit
            == self.z_check_orders.num_data_qubit
        )

        # ensure no overleap on data qubit
        for q in range(self.num_data_qubit):
            related_ancilla = [
                x
                for x in range(self.x_check_orders.num_ancilla)
                if self.x_check_orders[x][q] != -1
            ] + [
                z
                for z in range(self.z_check_orders.num_ancilla)
                if self.z_check_orders[z][q] != -1
            ]
            assert len(related_ancilla) == len(
                set(related_ancilla)
            ), (
                f"data qubit {q} be visited by differet ancillas in same time"
                f", ancillas = {related_ancilla}"
            )

    @property
    def depth(self):
        return max(
            self.x_check_orders.depth, self.z_check_orders.depth
        )

    @property
    def num_data_qubit(self):
        return self.x_check_orders.num_data_qubit


class VisitationModel:
    """CP-SAT model for the visitation scheduling problem."""

    def __init__(
        self, x_checks, z_checks, symmetry_level: int = 0
    ) -> None:
        """Store parity-check matrices without building the solver model."""

        self._x_checks = x_checks
        self._z_checks = z_checks

        # Placeholders populated when ``solve`` is invoked
        self.model: cp_model.CpModel | None = None
        self._x_orders = self._z_orders = None
        self.depth_limit: int = 0
        self.symmetry_level = symmetry_level

    @cached_property
    def num_data_qubits(self) -> int:
        """return the data qubits number"""
        assert len(self._x_checks[0]) == len(self._z_checks[0])
        return len(self._x_checks[0])

    @cached_property
    def x_ancilla_active(self):
        """return the x ancilla active data qubits"""
        return [
            [q for q, val in enumerate(row) if val]
            for row in self._x_checks
        ]

    @cached_property
    def z_ancilla_active(self):
        """return the x ancilla active data qubits"""
        return [
            [q for q, val in enumerate(row) if val]
            for row in self._z_checks
        ]

    # ------------------------------------------------------------------
    # Model construction helpers
    def _build_model(self, depth_limit: int) -> None:
        """Create the underlying CP-SAT model for a given depth limit."""

        self.depth_limit = depth_limit
        self.model = cp_model.CpModel()
        self._x_orders = self._create_variables(self._x_checks, "X")
        self._z_orders = self._create_variables(self._z_checks, "Z")

        self._apply_check_matrix(self._x_checks, self._x_orders)
        self._apply_check_matrix(self._z_checks, self._z_orders)
        self._break_symmetry()

        self._add_data_qubit_constraints()
        self._add_ancilla_constraints(self._x_checks, self._x_orders)
        self._add_ancilla_constraints(self._z_checks, self._z_orders)
        self._add_commutation_constraints()

    def _create_variables(self, matrix, prefix):
        """Create time variables for ``matrix``."""
        m, n = len(matrix), len(matrix[0])
        orders = [
            [
                self.model.NewIntVar(
                    -1, self.depth_limit - 1, f"T_{prefix}_{i}_{j}"
                )
                for j in range(n)
            ]
            for i in range(m)
        ]
        return orders

    def _apply_check_matrix(self, check_matrix, orders):
        """Restrict time variables according to ``matrix`` entries."""
        for i, row in enumerate(check_matrix):
            for j, val in enumerate(row):
                if val:
                    self.model.Add(orders[i][j] >= 0)
                else:
                    self.model.Add(orders[i][j] == -1)

    def _break_symmetry(self):
        if self.symmetry_level == 0:
            return

        if self.symmetry_level == 1:
            self._easy_symmetry_breaker()

        else:
            self._lex_order_breaker()

    def _easy_symmetry_breaker(self):
        """Break symmetry sum checks and pin value."""
        activates = []
        for x_ancilla, row in enumerate(self._x_checks):
            for data, val in enumerate(row):
                if val:
                    activates.append(self._x_orders[x_ancilla][data])
        for z_ancilla, row in enumerate(self._z_checks):
            for data, val in enumerate(row):
                if val:
                    activates.append(self._z_orders[z_ancilla][data])
        self.model.Add(
            2 * sum(activates)
            <= (self.depth_limit - 1) * len(activates)
        )

        idx, qubits = max(
            enumerate(self.x_ancilla_active), key=lambda x: len(x[1])
        )
        self.model.AddMinEquality(
            0, [self._x_orders[idx][q] for q in qubits]
        )

        idx, qubits = max(
            enumerate(self.z_ancilla_active), key=lambda x: len(x[1])
        )
        self.model.AddMinEquality(
            0, [self._z_orders[idx][q] for q in qubits]
        )

    def _lex_order_breaker(self):
        activates = []
        for x_ancilla, row in enumerate(self._x_checks):
            for data, val in enumerate(row):
                if val:
                    activates.append(self._x_orders[x_ancilla][data])
        for z_ancilla, row in enumerate(self._z_checks):
            for data, val in enumerate(row):
                if val:
                    activates.append(self._z_orders[z_ancilla][data])

        reverse = []
        for a in activates:
            rev = self.model.NewIntVar(0, self.depth_limit, "ref_{a}")
            self.model.Add((rev + a) == self.depth_limit - 1)
            reverse.append(rev)
        add_lex_leq(self.model, activates, reverse)

    def _add_data_qubit_constraints(self):
        """Ensure checks on the same data qubit occur at distinct times."""
        for qubit in range(self.num_data_qubits):
            active_times = [
                self._x_orders[x][qubit]
                for x in range(len(self._x_checks))
                if self._x_checks[x][qubit]
            ] + [
                self._z_orders[z][qubit]
                for z in range(len(self._z_checks))
                if self._z_checks[z][qubit]
            ]
            if len(active_times) > 1:
                logger.debug(
                    f"{active_times} should different cause"
                    f" occupy same data qubit {qubit}"
                )
                self.model.AddAllDifferent(active_times)

    def _add_ancilla_constraints(self, checks, orders):
        """Ensure all checks performed by an ancilla occur at distinct times."""
        for ancilla, row in enumerate(checks):
            active_data = [
                orders[ancilla][j] for j, val in enumerate(row) if val
            ]
            if len(active_data) > 1:
                logger.debug(
                    f"{active_data} should diff cause occupy"
                    f"same ancilla qubit {ancilla}"
                )
                self.model.AddAllDifferent(active_data)

    def _add_commutation_constraints(self):
        """Require overlapping X/Z checks to commute on shared data qubits."""
        for x_ancilla, x_row in enumerate(self._x_checks):
            for z_ancilla, z_row in enumerate(self._z_checks):
                overlap = [
                    d
                    for d, (x, z) in enumerate(zip(x_row, z_row))
                    if x and z
                ]
                if not overlap:
                    continue

                logger.debug(
                    f"x row: {x_row}, and z row: {z_row}, thus"
                )
                logger.debug(
                    f"x ancilla {x_ancilla} and z ancilla {z_ancilla} "
                    f"overlap in qubits {overlap}"
                )
                before_flags = []
                for qubit in overlap:
                    before = self.model.NewBoolVar(
                        f"cmp_x{x_ancilla}_z{z_ancilla}_d{qubit}"
                    )
                    self.model.Add(
                        self._x_orders[x_ancilla][qubit]
                        < self._z_orders[z_ancilla][qubit]
                    ).OnlyEnforceIf(before)
                    self.model.Add(
                        self._x_orders[x_ancilla][qubit]
                        > self._z_orders[z_ancilla][qubit]
                    ).OnlyEnforceIf(before.Not())
                    before_flags.append(before)

                parity = self.model.NewIntVar(
                    0,
                    len(overlap) // 2,
                    f"even_x{x_ancilla}_z{z_ancilla}",
                )
                self.model.Add(sum(before_flags) == 2 * parity)
                # self.model.AddModuloEquality(0, sum(before_flags), 2)

    # ------------------------------------------------------------------
    # Solving utilities
    def _build_solution(self, solver) -> VisitationResult:
        """Extract a VisitationResult from a solved model."""
        assert self.model is not None
        assert self._x_orders is not None
        assert self._z_orders is not None

        x_orders = VisitOrder(
            [
                [solver.Value(var) for var in row]
                for row in self._x_orders
            ]
        )
        z_orders = VisitOrder(
            [
                [solver.Value(var) for var in row]
                for row in self._z_orders
            ]
        )
        return VisitationResult(
            x_check_orders=x_orders, z_check_orders=z_orders
        )

    def _build_solver(self, max_seconds: int) -> cp_model.CpSolver:
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = max_seconds
        solver.parameters.cp_model_presolve = True
        solver.parameters.enumerate_all_solutions = False
        solver.parameters.symmetry_level = 2
        return solver

    def solve(
        self, depth_limit: int, max_seconds: int
    ) -> Optional[VisitationResult]:
        """Build and solve the model with ``depth_limit`` within ``max_seconds``."""
        logger.info(
            f"try solve the schedule within {max_seconds}s using T_max={depth_limit}"
            f" for N={self.num_data_qubits}"
        )

        self._build_model(depth_limit)
        solver = self._build_solver(max_seconds)
        status = solver.Solve(self.model)

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            logger.info(
                f"Perfect Solution for T_max = {self.depth_limit}:"
            )
            return self._build_solution(solver)
        if status == cp_model.INFEASIBLE:
            logger.critical(
                "No solution exists! (no timeout problem)"
            )
        elif status == cp_model.UNKNOWN:
            logger.critical(
                "No solution found within time limit (timeout)."
            )
        elif status == cp_model.MODEL_INVALID:
            logger.critical(
                "The model is invalid — check constraints/variables."
            )
        else:
            logger.error("Error: Unexpected solver status!")
        return None

    def find_min_depth(
        self,
        initial_depth: int = 1,
        max_attempts: int = 20,
        max_seconds: int = 300,
    ) -> Optional[VisitationResult]:
        """Search for the minimal depth limit yielding a valid visitation."""

        for depth in range(initial_depth, max_attempts):
            logger.info(f"Attempting T_max = {depth}")
            result = self.solve(depth, max_seconds)
            if result:
                return result

        return None


def convert_smt_schedule(
    visit: VisitationResult, layout: CodeLayout
) -> ScheduleInfo:
    """
    convert the smt model result VisitationResult
    to ScheduleInfo for code layout
    """

    schedule_x = build_time_schedule(
        visit.x_check_orders,
        layout.x_ancillas,
        layout.data_qubits,
        reverse=False,
    )
    schedule_z = build_time_schedule(
        visit.z_check_orders,
        layout.z_ancillas,
        layout.data_qubits,
        reverse=True,
    )

    schedule = schedule_x.combine(schedule_z)
    return ScheduleInfo(
        full_schedule=schedule,
        x_schedule=schedule_x,
        z_schedule=schedule_z,
    )
