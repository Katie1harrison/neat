"""Core scheduling primitives."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from itertools import chain, zip_longest
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Tuple, Union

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

    @cached_property
    def qubits(self) -> list[Qubit]:
        """Return all qubits used in the gate."""

        return [self.control, self.target]

    def to_qc(self, qc: QuantumCircuit) -> None:
        """Add this gate to a :class:`qiskit.QuantumCircuit`."""

        qc.cx(control_qubit=self.control, target_qubit=self.target)

    def related_qubits(self, qubit: Qubit) -> Optional[Qubit | None]:
        """
        return the related qubits if qubit in this gate
        """
        if qubit == self.control:
            return self.target
        if qubit == self.target:
            return self.control
        return None

    # ------------------------------------------------------------------
    # JSON serialization helpers
    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary representation."""

        return {"control": self.control, "target": self.target}

    @classmethod
    def from_dict(cls, data: dict) -> "CNOTGate":
        """Create a :class:`CNOTGate` from a dictionary."""

        return cls(control=data["control"], target=data["target"])

    def to_json(self) -> str:
        """Serialize this gate to a JSON string."""

        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, data: str) -> "CNOTGate":
        """Deserialize a gate from a JSON string."""

        return cls.from_dict(json.loads(data))


class GateLayer:
    """Container representing a single layer of CNOT gates."""

    def __init__(
        self, gates: Optional[List[CNOTGate]] = None
    ) -> None:
        self._gates: List[CNOTGate] = (
            list(gates) if gates is not None else []
        )

    @property
    def gates(self):
        """return gates in this layer"""
        return self._gates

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

    def __eq__(
        self, other: object
    ) -> bool:  # pragma: no cover - trivial
        if not isinstance(other, GateLayer):
            return NotImplemented
        return sorted(self._gates) == sorted(other._gates)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"GateLayer({self._gates})"

    @property
    def qubits(self) -> List[Qubit]:
        """Return all qubits used in the layer."""

        qubits = list(
            chain.from_iterable(gate.qubits for gate in self._gates)
        )
        unique_qubits = set(qubits)
        assert len(unique_qubits) == 2 * len(self._gates), (
            f"Expected {2 * len(self._gates)} unique qubits, "
            f"but got {len(unique_qubits)}"
        )
        return qubits

    def to_qc(self, qc: QuantumCircuit) -> None:
        """add gate to the quantum circuit qc"""
        for gate in self._gates:
            gate.to_qc(qc)
        qc.barrier()

    def related_qubits(self, qubit: Qubit) -> Optional[Qubit | None]:
        """
        return the related qubits if qubit in this layer
        """
        related: List[Qubit] = []
        for gate in self._gates:
            r = gate.related_qubits(qubit)
            if r:
                related.append(r)

        assert (
            len(related) <= 1
        ), f"qubit {qubit} in {self} too much times. now: {related}"

        if len(related) == 0:
            return None
        else:
            return related[0]

    # ------------------------------------------------------------------
    # JSON serialization helpers
    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary for this layer."""

        return {"gates": [gate.to_dict() for gate in self._gates]}

    @classmethod
    def from_dict(cls, data: dict) -> "GateLayer":
        """Create a :class:`GateLayer` from a dictionary."""

        gates = [CNOTGate.from_dict(g) for g in data.get("gates", [])]
        return cls(gates)

    def to_json(self) -> str:
        """Serialize this layer to a JSON string."""

        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, data: str) -> "GateLayer":
        """Deserialize a layer from a JSON string."""

        return cls.from_dict(json.loads(data))


class Schedule:
    """Ordered collection of :class:`GateLayer` objects."""

    def __init__(
        self, layers: Optional[List[GateLayer]] = None
    ) -> None:
        self._layers: List[GateLayer] = (
            list(layers) if layers is not None else []
        )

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

    def __eq__(
        self, other: object
    ) -> bool:  # pragma: no cover - trivial
        if not isinstance(other, Schedule):
            return NotImplemented
        return self._layers == other._layers

    def combine(self, other: "Schedule") -> "Schedule":
        """combine two layers followed same index rulers and return the new scheduler"""
        return Schedule(
            [
                (sx or GateLayer()) + (sz or GateLayer())
                for sx, sz in zip_longest(
                    self._layers, other.layers, fillvalue=GateLayer()
                )
            ]
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Schedule({self._layers})"

    def flat(self) -> GateLayer:
        """flat this scheduler to one gate layer"""
        return GateLayer(chain.from_iterable(self._layers))

    @property
    def qubits(self) -> list[Qubit]:
        """return all qubits used in this scheduler"""
        qubits = list(
            chain.from_iterable(
                layer.qubits for layer in self._layers
            )
        )
        unique_qubits = list(set(qubits))
        return unique_qubits

    def to_qc(self) -> QuantumCircuit:
        """return a quantum circuit to represent this schedule"""
        qubits = self.qubits
        qc = (
            QuantumCircuit(max(qubits) + 1)
            if qubits
            else QuantumCircuit(1)
        )
        for layer in self._layers:
            layer.to_qc(qc)
        return qc

    def related_qubits(self, qubit: Qubit) -> list[Qubit]:
        """
        return the related qubits if qubit in this schedule
        """
        related: List[qubit] = []
        for layer in self._layers:
            r = layer.related_qubits(qubit)
            if r:
                related.append(r)

        assert len(related) == len(set(related))
        return related

    # ------------------------------------------------------------------
    # JSON serialization helpers
    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary for this schedule."""

        return {"layers": [layer.to_dict() for layer in self._layers]}

    @classmethod
    def from_dict(cls, data: dict) -> "Schedule":
        """Create a :class:`Schedule` from a dictionary."""

        layers = [
            GateLayer.from_dict(d) for d in data.get("layers", [])
        ]
        return cls(layers)

    def to_json(self) -> str:
        """Serialize this schedule to a JSON string."""

        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, data: str) -> "Schedule":
        """Deserialize a schedule from a JSON string."""

        return cls.from_dict(json.loads(data))

    def to_json_file(self, path: Union[str, Path]) -> None:
        """Write the atom locations to a JSON file."""

        with Path(path).open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def from_json_file(cls, path: Union[str, Path]) -> "Schedule":
        """Write the atom locations to a JSON file."""

        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload)


@dataclass(frozen=True)
class CodeLayout:
    """
    the ancilla and data qubits list
    """

    x_ancillas: List[Qubit]
    z_ancillas: List[Qubit]
    data_qubits: List[Qubit]

    def __post_init__(self):
        """check if qubits list overleaped"""
        assert (
            len(self.x_ancillas)
            + len(self.z_ancillas)
            + len(self.data_qubits)
        ) == len(set(self.all_qubits))

    @cached_property
    def all_qubits(self) -> List[Qubit]:
        """return all qubits include ancilla and data qubits"""
        return self.x_ancillas + self.z_ancillas + self.data_qubits

    @cached_property
    def ancillas(self) -> List[Qubit]:
        """return all ancilla qubits include x and z ancilla"""
        return self.x_ancillas + self.z_ancillas

    @cached_property
    def num_x_ancilla(self) -> int:
        """return the num of x ancillas"""

        return len(self.x_ancillas)

    @cached_property
    def num_z_ancilla(self) -> int:
        """return the num of z ancillas"""

        return len(self.z_ancillas)

    @cached_property
    def num_data(self) -> int:
        """return the num of data qubits"""

        return len(self.data_qubits)

    @cached_property
    def num_ancilla(self) -> int:
        """return the num of ancillas, include x and z ancilla"""

        return self.num_x_ancilla + self.num_z_ancilla

    @cached_property
    def num_qubits(self) -> int:
        """return the num of all qubits"""

        return self.num_ancilla + self.num_data


@dataclass
class ScheduleInfo:
    """
    combine the x, z and full schedule, All schedule should contain this class
    """

    full_schedule: Schedule
    x_schedule: Schedule
    z_schedule: Schedule

    # ------------------------------------------------------------------
    # JSON serialization helpers
    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary representation."""

        return {
            "full_schedule": self.full_schedule.to_dict(),
            "x_schedule": self.x_schedule.to_dict(),
            "z_schedule": self.z_schedule.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ScheduleInfo":
        """Create :class:`ScheduleInfo` from a dictionary."""

        return cls(
            full_schedule=Schedule.from_dict(data["full_schedule"]),
            x_schedule=Schedule.from_dict(data["x_schedule"]),
            z_schedule=Schedule.from_dict(data["z_schedule"]),
        )

    def to_json(self) -> str:
        """Serialize this object to a JSON string."""

        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, data: str) -> "ScheduleInfo":
        """Deserialize from a JSON string."""

        return cls.from_dict(json.loads(data))

    def to_json_file(self, path: Union[str, Path]) -> None:

        with Path(path).open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def from_json_file(cls, path: Union[str, Path]) -> "ScheduleInfo":
        """Load atom locations from a JSON file."""

        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload)

    def to_visit(self, layout: CodeLayout) -> VisitationResult:
        return schedule_to_visit(self, layout)


def max_row_column_weight(matrix: np.ndarray) -> Tuple[int, int]:
    """return the max weight of the matrix"""
    row_weights = np.sum(matrix, axis=1)
    max_row_weight = int(np.max(row_weights))
    col_weights = np.sum(matrix, axis=0)
    max_col_weight = int(np.max(col_weights))
    return max_row_weight, max_col_weight


@dataclass(frozen=True)
class VisitOrder:
    orders: List[List[int]]

    def __post_init__(self) -> None:
        assert all(
            len(order) == self.num_data_qubit for order in self.orders
        )

        # ensure each ancilla qubit will not visit multi data qubit in same time
        for a, order in enumerate(self.orders):
            ticks = [t for t in order if t != -1]
            assert len(ticks) == len(set(ticks)), (
                f"ancilla {a} visit more than one data qubit in same tick,"
                f" order = {order}"
            )

    def __getitem__(self, index: int) -> List[int]:
        """Allow indexing into VisitOrder to get a specific order list."""
        return self.orders[index]

    def __len__(self) -> int:
        """Return the number of orders."""
        return len(self.orders)

    @cached_property
    def num_ancilla(self) -> int:
        return len(self.orders)

    @cached_property
    def num_data_qubit(self) -> int:
        return len(self.orders[0]) if self.orders else 0

    @cached_property
    def depth(self):
        return max(t for order in self.orders for t in order) + 1

    def __add__(self, other: "VisitOrder") -> VisitOrder:
        if not isinstance(other, VisitOrder):
            return NotImplemented
        return VisitOrder(self.orders + other.orders)

    def after(self, other: "VisitOrder") -> VisitOrder:
        if not isinstance(other, VisitOrder):
            return NotImplemented

        shift = other.depth
        new_orders = []
        for order in self.orders:
            new_orders.append(
                [t + shift if t >= 0 else -1 for t in order]
            )
        return VisitOrder(new_orders)

    @cached_property
    def data_qubit_indexs(self) -> List[int]:
        return list(range(self.num_data_qubit))


def build_time_schedule(
    visit_orders: VisitOrder,
    ancillas: List[Qubit],
    data_qubits: List[Qubit],
    reverse: bool = False,
) -> Schedule:
    assert visit_orders.num_ancilla == len(ancillas)
    assert visit_orders.num_data_qubit == len(data_qubits)

    t_max = visit_orders.depth
    schedule = Schedule([GateLayer([]) for _ in range(t_max)])

    for ancilla, order in zip(ancillas, visit_orders):
        for idx, tick in enumerate(order):
            if tick == -1:
                continue
            control, target = (
                (data_qubits[idx], ancilla)
                if reverse
                else (ancilla, data_qubits[idx])
            )
            schedule[tick].append(CNOTGate(control, target))
    return schedule


@dataclass
class VisitationResult:
    """Solution to visitation constraints for X and Z checks."""

    x_check_orders: VisitOrder
    z_check_orders: VisitOrder
    
    def __init__(self, x_check_orders: Union[VisitOrder| List[List[int]]], z_check_orders: Union[VisitOrder| List[List[int]]]):
        if isinstance(x_check_orders, list):
            self.x_check_orders = VisitOrder(x_check_orders)
        else:
            assert isinstance(x_check_orders, VisitOrder)
            self.x_check_orders = x_check_orders
            
        if isinstance(z_check_orders, list):
            self.z_check_orders = VisitOrder(z_check_orders)
        else:
            assert isinstance(z_check_orders, VisitOrder)
            self.z_check_orders = z_check_orders

    def __post_init__(self):
        assert (
            self.x_check_orders.num_data_qubit
            == self.z_check_orders.num_data_qubit
        )

        # ensure no overleap on data qubit
        for q in range(self.num_data_qubit):
            related_ancilla = [
                order[q]
                for order in self.x_check_orders
                if order[q] != -1
            ] + [
                order[q]
                for order in self.z_check_orders
                if order[q] != -1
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

    def to_schedule(self, layout: CodeLayout) -> ScheduleInfo:
        return visit_to_schedule(visit=self, layout=layout)


def visit_to_schedule(
    visit: VisitationResult, layout: CodeLayout
) -> ScheduleInfo:
    """
    convert the result VisitationResult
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


def _recover_check_orders(
    schedule: Schedule,
    ancillas: List[Qubit],
    data_qubits: List[Qubit],
) -> VisitOrder:
    """
    Inverse of build_time_schedule: recover the visitation order
    for each ancilla from its scheduled interactions.
    """
    check_orders = [
        [-1 for _ in range(len(data_qubits))]
        for _ in range(len(ancillas))
    ]
    for a, ancilla in enumerate(ancillas):
        for t, layer in enumerate(schedule.layers):
            qubit = layer.related_qubits(ancilla)
            if qubit:
                q = data_qubits.index(qubit)
                check_orders[a][q] = t
            else:
                continue
    return VisitOrder(check_orders)


def schedule_to_visit(
    schedule_info: ScheduleInfo, layout: CodeLayout
) -> VisitationResult:
    """
    Reverse of convert_schedule:
    Convert a ScheduleInfo object back to a VisitationResult,
    recovering the visitation orders for X and Z checks.
    """
    # Reconstruct X-check visitation order
    x_check_orders = _recover_check_orders(
        schedule_info.x_schedule,
        layout.x_ancillas,
        layout.data_qubits,
    )

    # Reconstruct Z-check visitation order
    z_check_orders = _recover_check_orders(
        schedule_info.z_schedule,
        layout.z_ancillas,
        layout.data_qubits,
    )

    return VisitationResult(
        x_check_orders=x_check_orders,
        z_check_orders=z_check_orders,
    )
