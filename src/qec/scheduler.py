"""Scheduling utilities for stabilizer measurement circuits.

Origin Author: Kai Zhang
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import chain
from typing import Iterable, Iterator, List, Optional, Set

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from loguru import logger
from ortools.sat.python import cp_model
from qiskit import QuantumCircuit

Qubit = int


@dataclass(frozen=True, order=True)
class CNOTGate:
    """Simple representation of a CNOT gate."""

    control: Qubit
    target: Qubit

    def __post_init__(self):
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

    def __init__(self, gates: List[CNOTGate] | None = None):
        """Create a layer optionally populated with ``gates``."""

        self._gates: List[CNOTGate] = list(gates) if gates is not None else []

    def __getitem__(self, index: int) -> CNOTGate:
        return self._gates[index]

    def __setitem__(self, index: int, value: CNOTGate) -> None:
        self._gates[index] = value

    def __len__(self) -> int:
        return len(self._gates)

    def __iter__(self) -> Iterator[CNOTGate]:
        return iter(self._gates)

    def append(self, gates_: CNOTGate) -> None:
        """Append a single gate to the layer."""

        self._gates.append(gates_)

    def extend(self, gates_: Iterable[CNOTGate]) -> None:
        """Extend the layer with an iterable of gates."""

        self._gates.extend(gates_)

    def __add__(self, other: "GateLayer") -> "GateLayer":
        if not isinstance(other, GateLayer):
            return NotImplemented
        # return a *new* GateLayer containing concatenated slices
        return GateLayer(self._gates + other._gates)

    def __iadd__(self, other: "GateLayer") -> "GateLayer":
        if not isinstance(other, GateLayer):
            return NotImplemented
        # extend in place
        self._gates.extend(other._gates)
        return self

    def __eq__(self, other: "GateLayer") -> bool:
        if not isinstance(other, GateLayer):
            return NotImplemented
        return sorted(self._gates) == sorted(other._gates)

    def __repr__(self) -> str:
        return f"GateLayer({self._gates})"

    @property
    def qubits(self) -> Set[Qubit]:
        """Return all qubits used in the layer."""

        return set().union(*[gate.qubits for gate in self._gates])

    def to_qc(self, qc: QuantumCircuit):
        """Append this layer to a :class:`qiskit.QuantumCircuit`."""

        for gate in self._gates:
            gate.to_qc(qc)
        qc.barrier()


class Schedule:
    """Ordered collection of :class:`GateLayer` objects."""

    def __init__(self, layers: List[GateLayer] | None = None):
        """Create a schedule optionally initialized with ``layers``."""

        self._layers: List[GateLayer] = list(layers) if layers is not None else []

    @property
    def layers(self) -> List[GateLayer]:
        """return layers in this scheduler"""
        return self._layers

    def __getitem__(self, index: int) -> GateLayer:
        return self._layers[index]

    def __setitem__(self, index: int, value: GateLayer) -> None:
        self._layers[index] = value

    def __len__(self) -> int:
        return len(self._layers)

    def __iter__(self) -> Iterator[GateLayer]:
        return iter(self._layers)

    def append(self, layer_: GateLayer) -> None:
        """Append a layer to the schedule."""

        self._layers.append(layer_)

    def extend(self, layers_: Iterable[GateLayer]) -> None:
        """Extend the schedule with an iterable of layers."""

        self._layers.extend(layers_)

    def __add__(self, other: "Schedule") -> "Schedule":
        if not isinstance(other, Schedule):
            return NotImplemented
        # return a *new* Schedule containing concatenated slices
        return Schedule(self._layers + other._layers)

    def __iadd__(self, other: "Schedule") -> "Schedule":
        if not isinstance(other, Schedule):
            return NotImplemented
        # extend in place
        self._layers.extend(other._layers)
        return self

    def __eq__(self, other: "Schedule") -> bool:
        if not isinstance(other, Schedule):
            return NotImplemented
        return self._layers == other._layers

    def combine(self, other: "Schedule") -> "Schedule":
        """Element-wise combine with another schedule."""
        return Schedule([sx + sz for sx, sz in zip(self._layers, other.layers)])

    def __repr__(self) -> str:
        return f"Schedule({self._layers})"

    def flat(self) -> GateLayer:
        """Flatten all layers into a single :class:`GateLayer`."""

        return GateLayer(chain.from_iterable(self._layers))

    @property
    def qubits(self) -> Set[Qubit]:
        """Return all qubits used in the schedule."""

        return set().union(*[layer.qubits for layer in self._layers])

    def to_qc(self) -> QuantumCircuit:
        """Convert this schedule to a :class:`qiskit.QuantumCircuit`."""

        qubits = self.qubits
        qc = QuantumCircuit(max(qubits) + 1)
        for layer in self._layers:
            layer.to_qc(qc)
        return qc


@dataclass
class CodeLayout:
    """Layout of qubits used by the compiler."""

    x_ancillas: List[Qubit]
    z_ancillas: List[Qubit]
    data_qubits: List[Qubit]

    def __post_init__(self):
        """Normalise qubit lists and validate uniqueness."""

        self._normalize()
        # check qubits duplicate

    def _check_duplicate(self):
        """Ensure that no qubits are duplicated across roles."""

        assert len(self.x_ancillas) == len(set(self.x_ancillas))
        assert len(self.z_ancillas) == len(set(self.z_ancillas))
        assert len(self.data_qubits) == len(set(self.data_qubits))
        assert len(self.qubits) == len(set(self.qubits))

    def _normalize(self):
        """Normalise fields to ensure they are stored as lists."""

        for field_name in ["x_ancillas", "z_ancillas", "data_qubits"]:
            value = getattr(self, field_name)
            if not isinstance(value, list):
                setattr(self, field_name, list(value))

    @property
    def ancillas(self) -> List[Qubit]:
        """Return all ancilla qubits used in the code."""
        return self.x_ancillas + self.z_ancillas

    @property
    def qubits(self) -> List[Qubit]:
        """Return all qubits used in the code."""
        return self.ancillas + self.data_qubits


@dataclass
class ScheduleInfo:
    """Container for a compiled stabilizer schedule."""

    full_schedule: Schedule
    x_schedule: Schedule
    z_schedule: Schedule

    def __post_init__(self):
        """Normalise sub-schedules and validate their consistency."""

        self._normalize()
        # check the x_schedule + z_schedule == full_schedule
        assert (
            self.x_schedule.flat() + self.z_schedule.flat()
        ) == self.full_schedule.flat()

    def _normalize(self):
        """Ensure all schedule fields are instances of :class:`Schedule`."""

        for field_name in ["full_schedule", "x_schedule", "z_schedule"]:
            value = getattr(self, field_name)
            if not isinstance(value, Schedule):
                setattr(self, field_name, Schedule(value))

    @property
    def depth(self) -> int:
        """Return the circuit depth of the full schedule."""

        return len(self.full_schedule)


@dataclass
class VisitationResult:
    """Solution to visitation constraints for X and Z checks."""

    x_check_orders: List[List[int]]
    # x_check_orders[i][j] = d if d != -1 means:
    # ancilla i visit data qubit j when time = d
    z_check_orders: List[List[int]]


def _collect_cnot_ops(
    check_matrix, ancilla_qubits, data_qubits, reverse: bool = False
) -> GateLayer:
    """Gather all CNOT operations from a parity-check matrix."""
    ops: GateLayer = GateLayer()
    for row, ancilla in zip(check_matrix, ancilla_qubits):
        indices = np.where(row == 1)[0]
        for idx in indices:
            control, target = (
                (data_qubits[idx], ancilla) if reverse else (ancilla, data_qubits[idx])
            )
            ops.append(CNOTGate(control, target))
    return ops


def _create_schedule(cnot_ops: GateLayer) -> Schedule:
    """Group CNOT operations into time steps avoiding qubit conflicts."""
    schedule: Schedule = Schedule()
    remaining_ops = cnot_ops
    while len(remaining_ops):
        step_ops: GateLayer = GateLayer()
        used_qubits = set()
        next_ops: GateLayer = GateLayer()
        for gate in remaining_ops:
            if gate.control not in used_qubits and gate.target not in used_qubits:
                step_ops.append(gate)
                used_qubits.update({gate.control, gate.target})
            else:
                next_ops.append(gate)
        schedule.append(step_ops)
        remaining_ops = next_ops
    return schedule


def naive_schedule(
    x_check_matrix, z_check_matrix, x_ancillas, z_ancillas, data_qubits
) -> tuple[Schedule, Schedule]:
    """Naively schedule stabilizer measurements.

    Args:
        x_check_matrix (numpy.ndarray | List[List[int]]): X check matrix
        z_check_matrix (numpy.ndarray | List[List[int]]): Z check matrix
        x_ancillas (List[int]): X stabilizer ancilla qubits
        z_ancillas (List[int]): Z stabilizer ancilla qubits
        data_qubits (List[int]): data qubits list

    Returns:
        schedule_x (Schedule): X stabilizer measurement circuit scheduling
        schedule_z (Schedule): Z stabilizer measurement circuit scheduling
    """
    cnot_ops_x = _collect_cnot_ops(x_check_matrix, x_ancillas, data_qubits)
    schedule_x = _create_schedule(cnot_ops_x)

    cnot_ops_z = _collect_cnot_ops(
        z_check_matrix, z_ancillas, data_qubits, reverse=True
    )
    schedule_z = _create_schedule(cnot_ops_z)

    return schedule_x, schedule_z


class ColoringModel:
    """Heuristic bipartite edge-coloring model.

    This model builds the bipartite interaction graph from a parity-check
    matrix, applies a greedy edge-coloring heuristic and converts the result
    into a :class:`Schedule`. A small visualization helper is also provided
    for debugging.
    """

    def __init__(
        self,
        check_matrix: np.ndarray,
        ancilla_qubits: list[Qubit],
        data_qubits: list[Qubit],
    ) -> None:
        self.check_matrix = check_matrix
        self.ancilla_qubits = ancilla_qubits
        self.data_qubits = data_qubits

        self._graph: nx.Graph = self._build_graph()
        self._coloring: dict[tuple[Qubit, Qubit], int] = self._color_graph(self._graph)

    def _build_graph(self) -> nx.Graph:
        """Construct the bipartite interaction graph."""
        graph: nx.Graph = nx.Graph()
        m, n = self.check_matrix.shape
        for anc in self.ancilla_qubits:
            graph.add_node(anc, bipartite=0)

        for data in self.data_qubits:
            graph.add_node(data, bipartite=1)
        for i in range(m):
            for j in range(n):
                if self.check_matrix[i][j] == 1:
                    graph.add_edge(self.ancilla_qubits[i], self.data_qubits[j])

        return graph

    @staticmethod
    def _color_graph(graph: nx.Graph) -> dict[tuple[Qubit, Qubit], int]:
        """Color edges via repeated maximum matchings.

        Bipartite graphs can be edge-colored with ``Δ`` colors where ``Δ`` is the
        maximum degree.  We repeatedly extract a maximum matching and assign a
        new color until all edges are colored.  This greatly simplifies the
        previous heuristic and avoids several bookkeeping passes.
        """
        if not nx.is_bipartite(graph):
            raise ValueError("The input graph is not bipartite")

        max_degree = max(dict(graph.degree()).values())
        uncolored: set[tuple[Qubit, Qubit]] = set(graph.edges())
        coloring: dict[tuple[Qubit, Qubit], int] = {}

        def normalize(edge: tuple[Qubit, Qubit]) -> tuple[Qubit, Qubit]:
            u, v = edge
            return edge if edge in uncolored else (v, u)

        color = 0
        while uncolored:
            subgraph = graph.edge_subgraph(uncolored)
            matching = nx.max_weight_matching(subgraph, maxcardinality=True)
            if not matching:
                raise RuntimeError("Failed to find matching for remaining edges")
            for edge in matching:
                norm = normalize(edge)
                coloring[norm] = color
                uncolored.remove(norm)
            color += 1

        if color > max_degree:
            raise RuntimeError("Edge coloring exceeded maximum degree")

        return coloring

    def schedule(self, stabilizer_type: str) -> Schedule:
        """return schedule for X/Z stabilizer"""

        if stabilizer_type not in ("X", "Z"):
            raise ValueError(
                f"Invalid stabilizer_type '{stabilizer_type}'."
                "Supported types: 'Z', 'X'."
            )

        if self._graph is None:
            raise ValueError("Graph is not completed")
        if self._coloring is None:
            raise ValueError("Coloring has not been computed yet")

        orient = {"Z": lambda e: e[::-1], "X": lambda e: e}[stabilizer_type]

        edges_by_color: dict[int, GateLayer] = defaultdict(list)
        for edge, color in self._coloring.items():
            ctrl, tgt = orient(edge)
            edges_by_color[color].append(CNOTGate(ctrl, tgt))

        return Schedule([gates for _, gates in sorted(edges_by_color.items())])

    def visualize(self) -> None:
        """Visualize the colored bipartite graph."""
        if not self._coloring:
            raise ValueError("Call solve() before visualize()")
        left_nodes = {
            n for n, d in self._graph.nodes(data=True) if d.get("bipartite") == 0
        }
        right_nodes = {
            n for n, d in self._graph.nodes(data=True) if d.get("bipartite") == 1
        }
        pos: dict[Qubit, tuple[int, int]] = {}
        for idx, node in enumerate(left_nodes):
            pos[node] = (idx, 5)
        for idx, node in enumerate(right_nodes):
            pos[node] = (idx, 0)
        edge_colors = [self._coloring[edge] for edge in self._graph.edges()]
        nx.draw(
            self._graph,
            pos,
            with_labels=True,
            node_color="lightblue",
            edge_color=edge_colors,
            edge_cmap=plt.cm.get_cmap("rainbow"),
            width=2,
        )
        plt.title("Bipartite Graph Coloring")
        plt.show()


class VisitationModel:
    """CP-SAT model for the visitation scheduling problem."""

    def __init__(self, x_checks, z_checks) -> None:
        """Store parity-check matrices without building the solver model."""

        self.x_checks = x_checks
        self.z_checks = z_checks

        # Placeholders populated when ``solve`` is invoked
        self.model: cp_model.CpModel | None = None
        self._x_orders = self._z_orders = None
        self.depth_limit: int = 0

    @property
    def num_data_qubits(self) -> int:
        """return the data qubits number"""
        assert len(self.x_checks[0]) == len(self.z_checks[0])
        return len(self.x_checks[0])

    # ------------------------------------------------------------------
    # Model construction helpers
    def _build_model(self, depth_limit: int) -> None:
        """Create the underlying CP-SAT model for a given depth limit."""

        self.depth_limit = depth_limit
        self.model = cp_model.CpModel()
        self._x_orders = self._create_variables(self.x_checks, "X")
        self._z_orders = self._create_variables(self.z_checks, "Z")

        self._apply_check_matrix(self.x_checks, self._x_orders)
        self._apply_check_matrix(self.z_checks, self._z_orders)

        self._add_data_qubit_constraints()
        self._add_ancilla_constraints(self.x_checks, self._x_orders)
        self._add_ancilla_constraints(self.z_checks, self._z_orders)
        self._add_commutation_constraints()

    def _create_variables(self, matrix, prefix):
        """Create time variables for ``matrix``."""
        m, n = len(matrix), len(matrix[0])
        orders = [
            [
                self.model.NewIntVar(-1, self.depth_limit - 1, f"T_{prefix}_{i}_{j}")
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

    def _add_data_qubit_constraints(self):
        """Ensure checks on the same data qubit occur at distinct times."""
        for qubit in range(self.num_data_qubits):
            active_times = [
                self._x_orders[x][qubit]
                for x in range(len(self.x_checks))
                if self.x_checks[x][qubit]
            ] + [
                self._z_orders[z][qubit]
                for z in range(len(self.z_checks))
                if self.z_checks[z][qubit]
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
            active_data = [orders[ancilla][j] for j, val in enumerate(row) if val]
            if len(active_data) > 1:
                logger.debug(
                    f"{active_data} should diff cause occupy"
                    f"same ancilla qubit {ancilla}"
                )
                self.model.AddAllDifferent(active_data)

    def _add_commutation_constraints(self):
        """Require overlapping X/Z checks to commute on shared data qubits."""
        for x_ancilla, x_row in enumerate(self.x_checks):
            for z_ancilla, z_row in enumerate(self.z_checks):
                overlap = [d for d, (x, z) in enumerate(zip(x_row, z_row)) if x and z]
                if not overlap:
                    continue

                logger.debug(f"x row: {x_row}, and z row: {z_row}, thus")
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
                    0, len(overlap) // 2, f"even_x{x_ancilla}_z{z_ancilla}"
                )
                self.model.Add(sum(before_flags) == 2 * parity)
                # self.model.AddModuloEquality(0, sum(before_flags), 2)

    # ------------------------------------------------------------------
    # Solving utilities
    def solve(self, depth_limit: int, max_seconds: int) -> Optional[VisitationResult]:
        """Build and solve the model with ``depth_limit`` within ``max_seconds``."""
        logger.info(f"try solve the schedule within {max_seconds}s")

        self._build_model(depth_limit)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = max_seconds
        status = solver.Solve(self.model)
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            logger.info(f"Perfect Solution for T_max = {self.depth_limit}:")
            return VisitationResult(
                x_check_orders=[
                    [solver.Value(d) for d in ancilla] for ancilla in self._x_orders
                ],
                z_check_orders=[
                    [solver.Value(d) for d in ancilla] for ancilla in self._z_orders
                ],
            )
        if status == cp_model.INFEASIBLE:
            logger.critical("No solution exists! (no timeout problem)")
        elif status == cp_model.UNKNOWN:
            logger.critical("No solution found within time limit (timeout).")
        elif status == cp_model.MODEL_INVALID:
            logger.critical("The model is invalid — check constraints/variables.")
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


def max_row_column_weight(matrix):
    """
    Calculate the maximum weight of row vectors
    and column vectors in a 0/1 matrix.
    The weight is the number of 1's in the vector.

    Args:
    - matrix (numpy.ndarray): A 0/1 matrix (numpy array).

    Returns:
    - max_row_weight (int): Maximum weight among rows.
    - max_col_weight (int): Maximum weight among columns.
    """
    # Calculate row weights (number of 1's in each row)
    row_weights = np.sum(matrix, axis=1)
    max_row_weight = np.max(row_weights)

    # Calculate column weights (number of 1's in each column)
    col_weights = np.sum(matrix, axis=0)
    max_col_weight = np.max(col_weights)

    return max_row_weight, max_col_weight


def convert_smt_schedule(visit: VisitationResult, layout: CodeLayout) -> ScheduleInfo:
    """
    Convert the smt results to time scheduling arrays

    Args:


    Returns:

    """

    def _build_time_schedule(time_matrix, ancillas, reverse: bool = False) -> Schedule:
        schedule: Schedule = Schedule([[] for _ in range(t_max + 1)])
        for ancilla, times in zip(ancillas, time_matrix):
            for idx, tick in enumerate(times):
                if tick == -1:
                    continue
                control, target = (
                    (layout.data_qubits[idx], ancilla)
                    if reverse
                    else (ancilla, layout.data_qubits[idx])
                )
                schedule[tick].append(CNOTGate(control, target))
        return schedule

    max_time_x = max(max(row) for row in visit.x_check_orders)
    max_time_z = max(max(row) for row in visit.z_check_orders)
    t_max = max(max_time_x, max_time_z)

    schedule_x = _build_time_schedule(visit.x_check_orders, layout.x_ancillas)
    schedule_z = _build_time_schedule(
        visit.z_check_orders, layout.z_ancillas, reverse=True
    )

    # depth = t_max + 1
    schedule = schedule_x.combine(schedule_z)
    assert len(schedule) == t_max + 1

    return ScheduleInfo(
        full_schedule=schedule,
        x_schedule=schedule_x,
        z_schedule=schedule_z,
    )
