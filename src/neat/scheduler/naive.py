"""the naive scheduler method"""

from typing import Dict, List, Set

import numpy as np

from .utils import VisitOrder

# Naive scheduling helpers


def _collect_ops(
    check_matrix: np.ndarray,
) -> Dict[int, List[int]]:
    ops: Dict[int, List[int]] = {}
    for row_idx, row in enumerate(check_matrix):
        ops[row_idx] = []
        for q, v in enumerate(row):
            if v == 1:
                ops[row_idx].append(q)
    return ops


def _create_visit(ops: Dict[int, List[int]]) -> VisitOrder:
    remaining_ops = ops

    num_data = max(q for qubits in ops.values() for q in qubits) + 1
    num_ancillas = max(ops.keys()) + 1
    visitation = [
        [-1 for _ in range(num_data)] for _ in range(num_ancillas)
    ]

    layer_idx = 0

    while remaining_ops:
        used_data_qubits: Set[int] = set()
        for ancilla in list(remaining_ops.keys()):
            qubits = remaining_ops[ancilla]
            if qubits:
                work_qubit = -1
                for q in qubits:
                    if q not in used_data_qubits:
                        used_data_qubits.add(q)
                        work_qubit = q
                        break

                if work_qubit >= 0:
                    visitation[ancilla][work_qubit] = layer_idx
                    qubits.remove(work_qubit)
            else:
                del remaining_ops[ancilla]
        layer_idx += 1

    return VisitOrder(visitation)


def naive_schedule(check_matrix: np.ndarray) -> VisitOrder:
    """Naively schedule stabilizer measurements.

    The returned :class:`Visitation` encodes, for each non-zero
    entry in the parity-check matrices, the layer index at which the
    corresponding CNOT is executed.  ``-1`` entries indicate that the
    stabilizer does not touch the associated data qubit.
    """

    ops_x = _collect_ops(check_matrix)
    orders = _create_visit(ops_x)

    return orders
