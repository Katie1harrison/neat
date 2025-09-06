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
        """add a cnot gate in this layer"""
        self._gates.append(gate)

    def extend(self, gates: Iterable[CNOTGate]) -> None:
        """extend a gate layer in this layer"""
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

        return (
            set().union(*[gate.qubits for gate in self._gates])
            if self._gates
            else set()
        )

    def to_qc(self, qc: QuantumCircuit) -> None:
        """add gate to the quantum circuit qc"""
        for gate in self._gates:
            gate.to_qc(qc)
        qc.barrier()


class Schedule:
    """Ordered collection of :class:`GateLayer` objects."""

    def __init__(self, layers: Optional[List[GateLayer]] = None) -> None:
        self._layers: List[GateLayer] = list(layers) if layers is not None else []

    @property
    def layers(self) -> List[GateLayer]:
        """return the layers in this Schedule"""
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
        """add this layer to this scheduler"""
        self._layers.append(layer)

    def extend(self, layers: Iterable[GateLayer]) -> None:
        """extend this scheduler with a list of GateLayer or a scheduler"""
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
        """combine two layers followed same index rulers and return the new scheduler"""
        return Schedule([sx + sz for sx, sz in zip(self._layers, other.layers)])

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Schedule({self._layers})"

    def flat(self) -> GateLayer:
        """flat this scheduler to one gate layer"""
        return GateLayer(chain.from_iterable(self._layers))

    @property
    def qubits(self) -> Set[Qubit]:
        """return all qubits used in this scheduler"""
        return (
            set().union(*[layer.qubits for layer in self._layers])
            if self._layers
            else set()
        )

    def to_qc(self) -> QuantumCircuit:
        """return a quantum circuit to represent this schedule"""
        qubits = self.qubits
        qc = QuantumCircuit(max(qubits) + 1) if qubits else QuantumCircuit(1)
        for layer in self._layers:
            layer.to_qc(qc)
        return qc


@dataclass
class CodeLayout:
    """
    the ancilla and data qubits list
    """

    x_ancillas: List[Qubit]
    z_ancillas: List[Qubit]
    data_qubits: List[Qubit]


@dataclass
class ScheduleInfo:
    """
    combine the x, z and full schedule, All schedule should contain this class
    """

    full_schedule: Schedule
    x_schedule: Schedule
    z_schedule: Schedule


def max_row_column_weight(matrix: np.ndarray) -> Tuple[int, int]:
    """return the max weight of the matrix"""
    row_weights = np.sum(matrix, axis=1)
    max_row_weight = int(np.max(row_weights))
    col_weights = np.sum(matrix, axis=0)
    max_col_weight = int(np.max(col_weights))
    return max_row_weight, max_col_weight
