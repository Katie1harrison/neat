"""the naive scheduler method"""

from typing import Set, Tuple

import numpy as np

from .utils import (
    CNOTGate,
    GateLayer,
    Qubit,
    Schedule,
)

# Naive scheduling helpers


def _collect_cnot_ops(
    check_matrix, ancilla_qubits, data_qubits, reverse: bool = False
) -> GateLayer:
    ops = GateLayer()
    for row, ancilla in zip(check_matrix, ancilla_qubits):
        indices = np.where(row == 1)[0]
        for idx in indices:
            control, target = (
                (data_qubits[idx], ancilla)
                if reverse
                else (ancilla, data_qubits[idx])
            )
            ops.append(CNOTGate(control, target))
    return ops


def _create_schedule(cnot_ops: GateLayer) -> Schedule:
    schedule = Schedule()
    remaining_ops = cnot_ops
    while len(remaining_ops):
        step_ops = GateLayer()
        used_qubits: Set[Qubit] = set()
        next_ops = GateLayer()
        for gate in remaining_ops:
            if (
                gate.control not in used_qubits
                and gate.target not in used_qubits
            ):
                step_ops.append(gate)
                used_qubits.update({gate.control, gate.target})
            else:
                next_ops.append(gate)
        schedule.append(step_ops)
        remaining_ops = next_ops
    return schedule


def naive_schedule(
    x_check_matrix,
    z_check_matrix,
    x_ancillas,
    z_ancillas,
    data_qubits,
) -> Tuple[Schedule, Schedule]:
    """Naively schedule stabilizer measurements."""

    cnot_ops_x = _collect_cnot_ops(
        x_check_matrix, x_ancillas, data_qubits
    )
    schedule_x = _create_schedule(cnot_ops_x)

    cnot_ops_z = _collect_cnot_ops(
        z_check_matrix, z_ancillas, data_qubits, reverse=True
    )
    schedule_z = _create_schedule(cnot_ops_z)

    return schedule_x, schedule_z
