from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from loguru import logger
from qldpc.codes import CSSCode

from .scheduler import (
    Schedule,
    bipartite_edge_coloring_heuristic,
    convert_edge_coloring_schedule,
    convert_smt_schedule,
    find_minimal_t_max,
    max_row_column_weight,
    naive_schedule,
    parity_check_to_bipartite,
)


@dataclass
class CodeLayout:
    """Layout of qubits used by the compiler."""

    ancilla: List[int]
    x_ancilla: List[int]
    z_ancilla: List[int]
    data: List[int]


@dataclass
class ScheduleInfo:
    """Container for a compiled stabilizer schedule."""

    full_schedule: Schedule
    x_schedule: Schedule
    z_schedule: Schedule
    depth: int


@dataclass
class CompilationResult:
    """Bundle of all scheduling strategies."""

    naive: ScheduleInfo
    color: ScheduleInfo
    smt: ScheduleInfo


class Auto_compiler:
    """Utility to generate stabilizer measurement schedules.

    Parameters
    ----------
    code: Any
        Object providing LDPC code information.  It must expose attributes
        ``num_checks_x``, ``num_checks_z``, ``num_checks``, ``num_qubits``,
        ``matrix_x``, ``matrix_z`` and a ``get_logical_ops`` method.
    cp_sat: bool, optional
        Whether to use the more thorough CP-SAT solver in SMT scheduling.
    """

    def __init__(self, code: CSSCode, cp_sat: bool = False) -> None:
        self.code = code
        self.cp_sat = cp_sat

        ancilla = list(range(code.num_checks_x + code.num_checks_z))
        self.layout = CodeLayout(
            ancilla=ancilla,
            x_ancilla=ancilla[: code.num_checks_x],
            z_ancilla=ancilla[code.num_checks_x :],
            data=list(range(code.num_checks, code.num_checks + code.num_qubits)),
        )

        self._analyze_code()

    @property
    def hx_matrix(self):
        return np.array(self.code.matrix_x, dtype=int)

    @property
    def hz_matrix(self):
        return np.array(self.code.matrix_z, dtype=int)

    # ------------------------------------------------------------------
    # Internal helpers
    def _analyze_code(self) -> None:
        """Pre-compute useful code parameters."""
        row_x, col_x = max_row_column_weight(self.hx_matrix)
        row_z, col_z = max_row_column_weight(self.hz_matrix)
        self.tanner_graph_degree = max(row_x, col_x, row_z, col_z)

        logical_ops_both = self.code.get_logical_ops()
        logical_x = logical_ops_both[0]  # Logical X operator
        logical_z = logical_ops_both[1]  # Logical Z operator
        logical_x = np.array(logical_x, dtype=int)
        logical_z = np.array(logical_z, dtype=int)

        if logical_x.size == 0 or logical_z.size == 0:
            raise ValueError(
                f"a error code, while x size:{logical_x.size}, and z size:{logical_z}"
            )
        else:
            min_x = min(np.sum(op) for op in logical_x if np.any(op))
            min_z = min(np.sum(op) for op in logical_z if np.any(op))
            self.code_distance = min(min_x, min_z)
            logger.info(f"code distance:{self.code_distance}")

    # ------------------------------------------------------------------
    # Scheduling strategies
    def compile_naive(self) -> ScheduleInfo:
        """Compile stabilizer circuits using the naive strategy."""
        depth, schedule_x, schedule_z = naive_schedule(
            self.hx_matrix,
            self.hz_matrix,
            x_ancillas=self.layout.x_ancilla,
            z_ancillas=self.layout.z_ancilla,
            data_qubits=self.layout.data,
        )
        schedule = schedule_x + schedule_z
        return ScheduleInfo(
            full_schedule=schedule,
            x_schedule=schedule_x,
            schedule_z=schedule_z,
            depth=depth,
        )

    def compile_color(self) -> ScheduleInfo:
        """Compile circuits using the bipartite edge coloring heuristic."""
        graph_x = parity_check_to_bipartite(
            self.hx_matrix,
            ancilla_qubits=self.layout.x_ancilla,
            data_qubits=self.layout.data,
        )
        coloring_x = bipartite_edge_coloring_heuristic(graph_x)
        schedule_x = convert_edge_coloring_schedule(coloring_x, stabilizer_type="X")

        graph_z = parity_check_to_bipartite(
            self.hz_matrix,
            ancilla_qubits=self.layout.z_ancilla,
            data_qubits=self.layout.data,
        )
        coloring_z = bipartite_edge_coloring_heuristic(graph_z)
        schedule_z = convert_edge_coloring_schedule(coloring_z, stabilizer_type="Z")

        schedule = schedule_x + schedule_z
        depth = len(schedule)
        return ScheduleInfo(
            full_schedule=schedule,
            x_schedule=schedule_x,
            z_schedule=schedule_z,
            depth=depth,
        )

    def compile_smt(self) -> ScheduleInfo:
        """Compile circuits using the SMT-based optimizer."""
        max_attempts = 2 * self.tanner_graph_degree
        result = find_minimal_t_max(
            self.hx_matrix,
            self.hz_matrix,
            initial_t_max=self.tanner_graph_degree,
            max_attempts=max_attempts,
            cp_sat=self.cp_sat,
        )
        if not result:
            return ScheduleInfo(full_schedule=[], x_schedule=[], z_schedule=[], depth=0)

        depth, schedule_x, schedule_z = convert_smt_schedule(
            time_x=result.time_x,
            time_z=result.time_z,
            ancilla_qubits_x=self.layout.x_ancilla,
            ancilla_qubits_z=self.layout.z_ancilla,
            data_qubits=self.layout.data,
        )
        schedule = [sx + sz for sx, sz in zip(schedule_x, schedule_z)]
        ScheduleInfo(
            full_schedule=schedule,
            x_schedule=schedule_x,
            z_schedule=schedule_z,
            depth=depth,
        )

    def compile_all(self) -> CompilationResult:
        """Run all scheduling strategies."""
        return CompilationResult(
            naive=self.compile_naive(),
            color=self.compile_color(),
            smt=self.compile_smt(),
        )
