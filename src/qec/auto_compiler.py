"""High level automation for compiling stabilizer measurement schedules.

This module exposes the :class:`AutoCompiler` utility which orchestrates
various scheduling strategies for LDPC codes.  The goal is to offer a single
entry point that analyses a code and then produces several candidate schedules
that can be compared or verified.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from typing import List

import numpy as np

# from loguru import logger
from qldpc.codes import CSSCode

from qec.decoder import DecoderConfig, StimNoiseSimulator
from qec.scheduler import (
    CodeLayout,
    ColoringModel,
    Qubit,
    Schedule,
    ScheduleInfo,
    VisitationModel,
    build_time_schedule,
    convert_smt_schedule,
    max_row_column_weight,
    naive_schedule,
)


@dataclass(frozen=True)
class CompilationResult:
    """Bundle of all scheduling strategies."""

    naive: ScheduleInfo
    color: ScheduleInfo
    smt: ScheduleInfo

    def check(self) -> bool:
        """check if those three methods equally finished gates"""
        naive_schedule_flat = self.naive.full_schedule.flat()
        color_schedule_flat = self.color.full_schedule.flat()
        smt_schedule_flat = self.smt.full_schedule.flat()
        return (
            naive_schedule_flat
            == color_schedule_flat
            == smt_schedule_flat
        )

    # ------------------------------------------------------------------
    # JSON serialization helpers
    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary representation."""

        return {
            "naive": self.naive.to_dict(),
            "color": self.color.to_dict(),
            "smt": self.smt.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CompilationResult":
        """Create a :class:`CompilationResult` from a dictionary."""

        return cls(
            naive=ScheduleInfo.from_dict(data["naive"]),
            color=ScheduleInfo.from_dict(data["color"]),
            smt=ScheduleInfo.from_dict(data["smt"]),
        )

    def to_json(self) -> str:
        """Serialize this result bundle to a JSON string."""

        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, data: str) -> "CompilationResult":
        """Deserialize from a JSON string."""

        return cls.from_dict(json.loads(data))


class AutoCompiler:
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

    def __init__(self, code: CSSCode) -> None:
        self._code = code
        self._simulator = StimNoiseSimulator(
            self.layout, self.code.get_logical_ops()
        )

    # -- Code property with invalidation -------------------------------------
    @property
    def code(self) -> "CSSCode":
        """return the CSSCode in this compiler"""
        return self._code

    @cached_property
    def hx_matrix(self) -> np.ndarray:
        """Return the X-parity check matrix as a NumPy array."""

        return np.array(self._code.matrix_x, dtype=int)

    @cached_property
    def hz_matrix(self) -> np.ndarray:
        """Return the Z-parity check matrix as a NumPy array."""

        return np.array(self._code.matrix_z, dtype=int)

    @cached_property
    def ancillas(self) -> list[Qubit]:
        """List of all ancilla qubit indices."""

        return list(range(self._code.num_checks))

    @cached_property
    def x_ancillas(self) -> list[Qubit]:
        """Ancilla indices associated with X stabilizers."""

        return list(range(self._code.num_checks_x))

    @cached_property
    def z_ancillas(self) -> list[Qubit]:
        """Ancilla indices associated with Z stabilizers."""

        return list(
            range(self._code.num_checks_x, self._code.num_checks)
        )

    @cached_property
    def data_qubits(self) -> List[Qubit]:
        """Indices of data qubits measured by the stabilizers."""

        return list(
            range(
                self._code.num_checks,
                self._code.num_checks + self._code.num_qubits,
            )
        )

    @cached_property
    def qubits(self) -> List[Qubit]:
        """All qubit indices including ancillas and data qubits."""

        return list(
            range(self._code.num_checks + self._code.num_qubits)
        )

    @cached_property
    def layout(self) -> CodeLayout:
        """Convenience wrapper exposing the code layout."""

        return CodeLayout(
            x_ancillas=self.x_ancillas,
            z_ancillas=self.z_ancillas,
            data_qubits=self.data_qubits,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    def _verify_schedule(self, schedule: Schedule, ancilla_type: str):
        assert ancilla_type in [
            "X",
            "Z",
        ], f"only check x and z, now type is {ancilla_type}"

        if ancilla_type == "X":
            for layer in schedule.layers:
                for gate in layer.gates:
                    assert gate.control in self.layout.x_ancillas

            for i, ancilla in enumerate(self.layout.x_ancillas):
                related_qubits = sorted(
                    schedule.related_qubits(ancilla)
                )
                related_index = [
                    qubit - self.code.num_checks
                    for qubit in related_qubits
                ]

                assert all(
                    self.hx_matrix[i][idx] == 1
                    for idx in related_index
                )
                assert all(
                    self.hx_matrix[i][idx] == 0
                    for idx in range(self.code.num_qubits)
                    if idx not in related_index
                )
        elif ancilla_type == "Z":
            for layer in schedule.layers:
                for gate in layer.gates:
                    assert gate.target in self.layout.z_ancillas

            for i, ancilla in enumerate(self.layout.z_ancillas):
                related_qubits = sorted(
                    schedule.related_qubits(ancilla)
                )
                related_index = [
                    qubit - self.code.num_checks
                    for qubit in related_qubits
                ]
                assert all(
                    self.hz_matrix[i][idx] == 1
                    for idx in related_index
                )
                assert all(
                    self.hz_matrix[i][idx] == 0
                    for idx in range(self.code.num_qubits)
                    if idx not in related_index
                )

        return True

    def verify_compile(self, schedule_info: ScheduleInfo):
        """verify if the schedule info finish this code's check"""
        self._verify_schedule(schedule_info.x_schedule, "X")
        self._verify_schedule(schedule_info.z_schedule, "Z")

    # ------------------------------------------------------------------
    # Scheduling strategies
    def compile_naive(self) -> ScheduleInfo:
        """Compile stabilizer circuits using the naive strategy."""
        x_orders = naive_schedule(self.hx_matrix)
        x_schedule = build_time_schedule(
            x_orders, self.x_ancillas, self.data_qubits, reverse=False
        )
        z_orders = naive_schedule(self.hz_matrix)
        z_schedule = build_time_schedule(
            z_orders, self.z_ancillas, self.data_qubits, reverse=True
        )

        scheule = x_schedule + z_schedule
        return ScheduleInfo(
            full_schedule=scheule,
            x_schedule=x_schedule,
            z_schedule=z_schedule,
        )

    def compile_color(self) -> ScheduleInfo:
        """Compile circuits using a bipartite edge-coloring model."""
        x_orders = ColoringModel(
            check_matrix=self.hx_matrix
        ).visitation_orders()
        x_schedule = build_time_schedule(
            x_orders, self.x_ancillas, self.data_qubits, reverse=False
        )
        z_orders = ColoringModel(
            check_matrix=self.hz_matrix
        ).visitation_orders()

        z_schedule = build_time_schedule(
            z_orders, self.z_ancillas, self.data_qubits, reverse=True
        )

        scheule = x_schedule + z_schedule
        return ScheduleInfo(
            full_schedule=scheule,
            x_schedule=x_schedule,
            z_schedule=z_schedule,
        )

    @cached_property
    def tanner_graph_degree(self) -> int:
        """Maximum degree of the Tanner graph for both X and Z checks."""

        row_x, col_x = max_row_column_weight(self.hx_matrix)
        row_z, col_z = max_row_column_weight(self.hz_matrix)
        return max(row_x, col_x, row_z, col_z)

    def compile_smt(self, cp_sat: bool = False) -> ScheduleInfo:
        """Compile circuits using the SMT-based optimizer."""
        max_attempts = 2 * self.tanner_graph_degree
        timeout = 2 * 3600 if cp_sat else 300
        model = VisitationModel(self.hx_matrix, self.hz_matrix)
        smt_result = model.find_min_depth(
            initial_depth=self.tanner_graph_degree,
            max_attempts=max_attempts,
            max_seconds=timeout,
        )
        if not smt_result:
            return ScheduleInfo(
                full_schedule=[], x_schedule=[], z_schedule=[]
            )

        return convert_smt_schedule(
            visit=smt_result, layout=self.layout
        )

    def compile_all(self, cp_sat: bool = False) -> CompilationResult:
        """Run all scheduling strategies."""
        return CompilationResult(
            naive=self.compile_naive(),
            color=self.compile_color(),
            smt=self.compile_smt(cp_sat),
        )

    def decoder(
        self,
        schedule_info: ScheduleInfo,
        decoder_config: DecoderConfig | None = None,
    ):
        """
        simulate the schedule with noise using stim,
        then decoder to compiler error rate
        """
        self.verify_compile(schedule_info=schedule_info)
        if not decoder_config:
            decoder_config = DecoderConfig()

        self._simulator.config = decoder_config
        return self._simulator.simulate(
            schedule=schedule_info.full_schedule
        )
