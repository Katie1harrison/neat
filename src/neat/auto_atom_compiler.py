"""High level automation for compiling stabilizer measurement schedules.

This module exposes the :class:`AutoCompiler` utility which orchestrates
various scheduling strategies for LDPC codes.  The goal is to offer a single
entry point that analyses a code and then produces several candidate schedules
that can be compared or verified.
"""

from __future__ import annotations

from functools import cached_property
from math import ceil

from typing import List

import numpy as np

# from loguru import logger
from qldpc.codes import CSSCode

from neat.decoder import AtomDecoderConfig, AtomMemoryStimSimulator
from neat.grid import (
    AtomLocations,
    AtomVisitationModel,
    Bounds,
    ParallelSameDir,
)
from neat.scheduler import (
    CodeLayout,
    ColoringModel,
    Qubit,
    Schedule,
    ScheduleInfo,
    VisitationModel,
    VisitationResult,
    max_row_column_weight,
    naive_schedule,
    visit_to_schedule,
)


class AutoAtomCompiler:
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

    def __init__(self, code: CSSCode, bound: Bounds = None) -> None:
        self._code = code
        self._simulator = AtomMemoryStimSimulator(
            self.layout, self.code.get_logical_ops()
        )
        if bound is None:
            n = self._code.num_checks + self._code.num_qubits
            self._bound = Bounds(ceil(n) + 4, ceil(n) + 4)
        else:
            self._bound = bound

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

        return list(range(self._code.num_checks_x, self._code.num_checks))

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

        return list(range(self._code.num_checks + self._code.num_qubits))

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
                related_qubits = sorted(schedule.related_qubits(ancilla))
                related_index = [
                    qubit - self.code.num_checks for qubit in related_qubits
                ]

                assert all(self.hx_matrix[i][idx] == 1 for idx in related_index)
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
                related_qubits = sorted(schedule.related_qubits(ancilla))
                related_index = [
                    qubit - self.code.num_checks for qubit in related_qubits
                ]
                assert all(self.hz_matrix[i][idx] == 1 for idx in related_index)
                assert all(
                    self.hz_matrix[i][idx] == 0
                    for idx in range(self.code.num_qubits)
                    if idx not in related_index
                )

        return True

    def verify_compile(
        self,
        schedule_info: ScheduleInfo,
        visit_locations: AtomLocations,
    ):
        """verify if the schedule info finish this code's check"""
        self._verify_schedule(schedule_info.x_schedule, "X")
        self._verify_schedule(schedule_info.z_schedule, "Z")

        visit = schedule_info.to_visit(self.layout)
        visit_locations.support_visit(visit)

    # ------------------------------------------------------------------
    # Scheduling strategies
    def compile_naive_visit(self) -> VisitationResult:
        """Compile stabilizer circuits using the naive strategy."""

        x_orders = naive_schedule(self.hx_matrix)
        z_orders = naive_schedule(self.hz_matrix)

        return VisitationResult(
            x_check_orders=x_orders,
            z_check_orders=z_orders.after(x_orders),
        )

    def compile_color_visit(self) -> VisitationResult:
        """Compile circuits using a bipartite edge-coloring model."""
        x_orders = ColoringModel(check_matrix=self.hx_matrix).visitation_orders()
        z_orders = ColoringModel(check_matrix=self.hz_matrix).visitation_orders()

        return VisitationResult(
            x_check_orders=x_orders,
            z_check_orders=z_orders.after(x_orders),
        )

    @cached_property
    def tanner_graph_degree(self) -> int:
        """Maximum degree of the Tanner graph for both X and Z checks."""

        row_x, col_x = max_row_column_weight(self.hx_matrix)
        row_z, col_z = max_row_column_weight(self.hz_matrix)
        return max(row_x, col_x, row_z, col_z)

    def compile_smt_visit(self, timeout: int) -> VisitationResult:
        """Compile circuits using the SMT-based optimizer."""
        max_attempts = 2 * self.tanner_graph_degree

        model = VisitationModel(self.hx_matrix, self.hz_matrix)
        smt_result = model.find_min_depth(
            min_attempts=self.tanner_graph_degree,
            max_attempts=max_attempts,
            max_seconds=timeout,
        )

        if not smt_result:
            raise RuntimeError("un solve")

        return smt_result

    def visit_to_schedule(self, visit: VisitationResult):
        return visit_to_schedule(visit=visit, layout=self.layout)

    def compile_map_with_visit(self, timeout=600, max_attempts=20, min_attempts=1):
        model = AtomVisitationModel(
            self.hx_matrix,
            self.hz_matrix,
            self._bound,
            ParallelSameDir,
            symmetry_level=2,
        )
        res = model.find_min_depth(
            min_attempts=min_attempts,
            max_attempts=max_attempts,
            max_seconds=timeout,
        )

        if res:
            return self.visit_to_schedule(res[0]), res[1]
        else:
            return None

    def prepare_simulator(
        self,
        schedule_info: ScheduleInfo,
        atom_visit_locations: AtomLocations,
        decoder_config: AtomDecoderConfig | None = None,
    ) -> AtomMemoryStimSimulator:
        """Verify and bind a compiled schedule for reuse across runtime batches."""
        self.verify_compile(
            schedule_info=schedule_info,
            visit_locations=atom_visit_locations,
        )
        if decoder_config:
            self._simulator.config = decoder_config

        self._simulator.load_schedule(
            schedule=schedule_info.full_schedule,
            locs=atom_visit_locations,
        )
        return self._simulator

    def simulate(
        self,
        schedule_info: ScheduleInfo,
        atom_visit_locations: AtomLocations,
        decoder_config: AtomDecoderConfig | None = None,
    ) -> float:
        """Build the noisy Stim circuit and return its rough fidelity."""
        simulator = self.prepare_simulator(
            schedule_info, atom_visit_locations, decoder_config
        )
        simulator.rebuild_circuit()
        return simulator.cal_rough_fid()

    def update_simulate_config(self, **kwargs):
        self._simulator.config.update(**kwargs)

    def decoder(self, shots: int = 1000, decoder_worker: int = 4, detector_output=None):
        assert self._simulator.circuit is not None
        return self._simulator.decode(
            shots=shots, decoder_worker=decoder_worker, detector_output=detector_output
        )
