"""Core scheduling primitives."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from typing import Iterable, Iterator, List, Optional, Set, Tuple

import numpy as np
from qiskit import QuantumCircuit

Qubit = int


@dataclass(frozen=True, order=True)
class CNOTGate:
    """Simple representation of a CNOT gate."""

    control: Qubit
    target: Qubit

    def __post_init__(self) -> None:
        assert self.control != self.target

    @property
    def qubits(self) -> Set[Qubit]:
        """Return all qubits used in the gate."""

        return {self.control, self.target}

    def to_qc(self, qc: QuantumCircuit) -> None:
        """Add this gate to a :class:`qiskit.QuantumCircuit`."""

        qc.cx(control_qubit=self.control, target_qubit=self.target)


class GateLayer:
    """Container representing a single layer of CNOT gates."""

    def __init__(self, gates: Optional[List[CNOTGate]] = None) -> None:
        self._gates: List[CNOTGate] = list(gates) if gates is not None else []

    def __getitem__(self, index: int) -> CNOTGate:
        return self._gates[index]

    def __setitem__(self, index: int, value: CNOTGate) -> None:
        self._gates[index] = value

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self._gates)

    def __iter__(self) -> Iterator[CNOTGate]:
        return iter(self._gates)

    def append(self, gate: CNOTGate) -> None:
        self._gates.append(gate)

    def extend(self, gates: Iterable[CNOTGate]) -> None:
        self._gates.extend(gates)

    def __add__(self, other: "GateLayer") -> "GateLayer":
        if not isinstance(other, GateLayer):
            return NotImplemented
        return GateLayer(self._gates + other._gates)

    def __iadd__(self, other: "GateLayer") -> "GateLayer":
        if not isinstance(other, GateLayer):
            return NotImplemented
        self._gates.extend(other._gates)
        return self

    def __eq__(self, other: object) -> bool:  # pragma: no cover - trivial
        if not isinstance(other, GateLayer):
            return NotImplemented
        return sorted(self._gates) == sorted(other._gates)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"GateLayer({self._gates})"

    @property
    def qubits(self) -> Set[Qubit]:
        """Return all qubits used in the layer."""

        return set().union(*[gate.qubits for gate in self._gates]) if self._gates else set()

    def to_qc(self, qc: QuantumCircuit) -> None:
        for gate in self._gates:
            gate.to_qc(qc)
        qc.barrier()


class Schedule:
    """Ordered collection of :class:`GateLayer` objects."""

    def __init__(self, layers: Optional[List[GateLayer]] = None) -> None:
        self._layers: List[GateLayer] = list(layers) if layers is not None else []

    @property
    def layers(self) -> List[GateLayer]:
        return self._layers

    def __getitem__(self, index: int) -> GateLayer:
        return self._layers[index]

    def __setitem__(self, index: int, value: GateLayer) -> None:
        self._layers[index] = value

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self._layers)

    def __iter__(self) -> Iterator[GateLayer]:
        return iter(self._layers)

    def append(self, layer: GateLayer) -> None:
        self._layers.append(layer)

    def extend(self, layers: Iterable[GateLayer]) -> None:
        self._layers.extend(layers)

    def __add__(self, other: "Schedule") -> "Schedule":
        if not isinstance(other, Schedule):
            return NotImplemented
        return Schedule(self._layers + other._layers)

    def __iadd__(self, other: "Schedule") -> "Schedule":
        if not isinstance(other, Schedule):
            return NotImplemented
        self._layers.extend(other._layers)
        return self

    def __eq__(self, other: object) -> bool:  # pragma: no cover - trivial
        if not isinstance(other, Schedule):
            return NotImplemented
        return self._layers == other._layers

    def combine(self, other: "Schedule") -> "Schedule":
        return Schedule([sx + sz for sx, sz in zip(self._layers, other.layers)])

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Schedule({self._layers})"

    def flat(self) -> GateLayer:
        return GateLayer(chain.from_iterable(self._layers))

    @property
    def qubits(self) -> Set[Qubit]:
        return set().union(*[layer.qubits for layer in self._layers]) if self._layers else set()

    def to_qc(self) -> QuantumCircuit:
        qubits = self.qubits
        qc = QuantumCircuit(max(qubits) + 1) if qubits else QuantumCircuit(1)
        for layer in self._layers:
            layer.to_qc(qc)
        return qc


# ---------------------------------------------------------------------------
# Naive scheduling helpers


def _collect_cnot_ops(check_matrix, ancilla_qubits, data_qubits, reverse: bool = False) -> GateLayer:
    ops = GateLayer()
    for row, ancilla in zip(check_matrix, ancilla_qubits):
        indices = np.where(row == 1)[0]
        for idx in indices:
            control, target = (
                (data_qubits[idx], ancilla) if reverse else (ancilla, data_qubits[idx])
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
            if gate.control not in used_qubits and gate.target not in used_qubits:
                step_ops.append(gate)
                used_qubits.update({gate.control, gate.target})
            else:
                next_ops.append(gate)
        schedule.append(step_ops)
        remaining_ops = next_ops
    return schedule


def naive_schedule(x_check_matrix, z_check_matrix, x_ancillas, z_ancillas, data_qubits) -> Tuple[Schedule, Schedule]:
    """Naively schedule stabilizer measurements."""

    cnot_ops_x = _collect_cnot_ops(x_check_matrix, x_ancillas, data_qubits)
    schedule_x = _create_schedule(cnot_ops_x)

    cnot_ops_z = _collect_cnot_ops(z_check_matrix, z_ancillas, data_qubits, reverse=True)
    schedule_z = _create_schedule(cnot_ops_z)

    return schedule_x, schedule_z
