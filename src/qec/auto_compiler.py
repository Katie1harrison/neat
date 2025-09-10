"""High level automation for compiling stabilizer measurement schedules.

This module exposes the :class:`AutoCompiler` utility which orchestrates
various scheduling strategies for LDPC codes.  The goal is to offer a single
entry point that analyses a code and then produces several candidate schedules
that can be compared or verified.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import List

import numpy as np
from beliefmatching import detector_error_model_to_check_matrices
from ldpc.bplsd_decoder import BpLsdDecoder
from loguru import logger
from qldpc.codes import CSSCode

from qec.scheduler import (
    CodeLayout,
    ColoringModel,
    Qubit,
    ScheduleInfo,
    VisitationModel,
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
        return naive_schedule_flat == color_schedule_flat == smt_schedule_flat


@dataclass(frozen=True)
class DecoderConfig:
    shots: int = 1000
    error_prob: float = 0.0001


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

        self._analyze_code()

    # -- Code property with invalidation -------------------------------------
    @property
    def code(self) -> "CSSCode":
        """return the CSSCode in this compiler"""
        return self._code

    @code.setter
    def code(self, value: "CSSCode") -> None:
        if isinstance(value, CSSCode):
            self._code = value
            self._invalidate_cache()
        else:
            raise ValueError("value is not CSScode")

    def _invalidate_cache(self) -> None:
        # Pop any cached properties that depend on `code`
        cached_properties = {
            "hx_matrix",
            "hz_matrix",
            "ancillas",
            "x_ancillas",
            "z_ancillas",
            "data_qubits",
            "qubits",
            "layout",
            "tanner_graph_degree",
        }
        for name in cached_properties:
            self.__dict__.pop(name, None)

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
            range(self._code.num_checks, self._code.num_checks + self._code.num_qubits)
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
    def _analyze_code(self) -> None:
        """Pre-compute useful code parameters."""

        logical_ops_both = self._code.get_logical_ops()
        logical_x = logical_ops_both[0]  # Logical X operator
        logical_z = logical_ops_both[1]  # Logical Z operator
        logical_x = np.array(logical_x, dtype=int)
        logical_z = np.array(logical_z, dtype=int)

        if logical_x.size == 0 or logical_z.size == 0:
            msg = (
                "Code lacks logical X or Z operators: "
                f"x size={logical_x.size}, z size={logical_z.size}"
            )
            logger.error(msg)
            raise ValueError(msg)

        min_x = min(np.sum(op) for op in logical_x if np.any(op))
        min_z = min(np.sum(op) for op in logical_z if np.any(op))
        code_distance = min(min_x, min_z)
        logger.info(f"Computed code distance: {code_distance}")

    # ------------------------------------------------------------------
    # Scheduling strategies
    def compile_naive(self) -> ScheduleInfo:
        """Compile stabilizer circuits using the naive strategy."""
        schedule_x, schedule_z = naive_schedule(
            self.hx_matrix,
            self.hz_matrix,
            x_ancillas=self.x_ancillas,
            z_ancillas=self.z_ancillas,
            data_qubits=self.data_qubits,
        )
        schedule = schedule_x + schedule_z
        return ScheduleInfo(
            full_schedule=schedule,
            x_schedule=schedule_x,
            z_schedule=schedule_z,
        )

    def compile_color(self) -> ScheduleInfo:
        """Compile circuits using a bipartite edge-coloring model."""
        schedule_x = ColoringModel(
            check_matrix=self.hx_matrix,
            ancilla_qubits=self.x_ancillas,
            data_qubits=self.data_qubits,
        ).schedule(stabilizer_type="X")

        schedule_z = ColoringModel(
            check_matrix=self.hz_matrix,
            ancilla_qubits=self.z_ancillas,
            data_qubits=self.data_qubits,
        ).schedule(stabilizer_type="Z")

        schedule = schedule_x + schedule_z
        return ScheduleInfo(
            full_schedule=schedule,
            x_schedule=schedule_x,
            z_schedule=schedule_z,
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
            return ScheduleInfo(full_schedule=[], x_schedule=[], z_schedule=[])

        return convert_smt_schedule(visit=smt_result, layout=self.layout)

    def compile_all(self, cp_sat: bool = False) -> CompilationResult:
        """Run all scheduling strategies."""
        return CompilationResult(
            naive=self.compile_naive(),
            color=self.compile_color(),
            smt=self.compile_smt(cp_sat),
        )

    def decoder(
        self, scheduler_method: str = "compile_naive", decoder_cfg: DecoderConfig = None
    ):
        if scheduler_method not in ["compile_naive", "compile_color", "compile_smt"]:
            raise ValueError(f"unsupported method: {scheduler_method}")

        if not decoder_cfg:
            decoder_cfg = DecoderConfig()

        schedulers: ScheduleInfo = getattr(self, scheduler_method)()
        circuit = schedulers.full_schedule.to_stim(
            code_layout=self.layout, p=decoder_cfg.error_prob
        )
        sampler = circuit.compile_detector_sampler()

        model = circuit.detector_error_model()

        matrices = detector_error_model_to_check_matrices(
            model, allow_undecomposed_hyperedges=True
        )

        syndrome_matrix, actual_observables = sampler.sample(
            shots=decoder_cfg.shots, separate_observables=True
        )

        bplsd = BpLsdDecoder(
            matrices.check_matrix,
            channel_probs=matrices.priors,
            max_iter=20,
            lsd_order=14,
            bp_method="product_sum",
            lsd_method="lsd_cs",
            schedule="serial",
        )
        successful_decodes = 0
        successful_decodes_logical = 0
        for i in range(decoder_cfg.shots):
            corr = bplsd.decode(syndrome_matrix[i])
            # Check if all logical observables are satisfied for this shot
            is_correct = (matrices.observables_matrix @ corr) % 2 == actual_observables[
                i
            ]
            if is_correct.all():
                successful_decodes += 1
            successful_decodes_logical += is_correct.sum()

        wer = (decoder_cfg.shots - successful_decodes) / decoder_cfg.shots
        ler = (
            (decoder_cfg.shots) * self.code.dimension - successful_decodes_logical
        ) / ((decoder_cfg.shots) * self.code.dimension)

        return wer, ler
