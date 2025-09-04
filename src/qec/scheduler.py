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

    x_check_orders: List[List[Qubit]]
    z_check_orders: List[List[Qubit]]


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


def parity_check_to_bipartite(check_matrix, ancilla_qubits, data_qubits) -> nx.Graph:
    """Convert the parity-check matrix H into a bipartite graph.

    Args:
        H (numpy.array | List): an m x n check matrix.
        ancilla_qubits (List): ancilla qubit list
        data_qubits (List): data qubit lise

    Returns:
        G: A networkx.Graph object representing the bipartite graph.
    """
    m, n = (
        check_matrix.shape
    )  # m is the number of check equations, n is the number of bits
    graph = nx.Graph()

    # Add left-side nodes (Checks): named A1, A2, ..., AM
    for ancilla_qubit in ancilla_qubits:
        graph.add_node(ancilla_qubit, bipartite=0)

    # Add right-side nodes (Bits): named Q1, Q2, ..., QN
    for data_qubit in data_qubits:
        graph.add_node(data_qubit, bipartite=1)

    # Add edges: connect Check and Bit nodes where H has 1
    for i in range(m):
        for j in range(n):
            if check_matrix[i][j] == 1:
                graph.add_edge(ancilla_qubits[i], data_qubits[j])

    return graph


def bipartite_edge_coloring_heuristic(graph: nx.Graph):
    """Heuristic edge coloring for bipartite graphs."""
    if not nx.is_bipartite(graph):
        raise ValueError("The input graph is not bipartite")

    max_degree = max(graph.degree(node) for node in graph.nodes())
    coloring = {edge: None for edge in graph.edges()}

    def normalize(u, v):
        return (u, v) if (u, v) in coloring else (v, u)

    def refresh_used(vertex):
        used_colors[vertex] = {
            coloring[normalize(u, v)]
            for u, v in graph.edges(vertex)
            if coloring[normalize(u, v)] is not None
        }

    colored_edges = 0
    for color in range(max_degree):
        edges_to_color = [edge for edge in graph.edges() if coloring[edge] is None]
        if not edges_to_color:
            break
        subgraph = graph.edge_subgraph(edges_to_color)
        matching = nx.max_weight_matching(subgraph, maxcardinality=True)
        for u, v in matching:
            edge = normalize(u, v)
            coloring[edge] = color
            colored_edges += 1

    if colored_edges == len(graph.edges()):
        logger.info("Simple case, coloring completed within Δ time steps!")
        return coloring

    used_colors = {node: set() for node in graph.nodes()}
    for (u, v), color in coloring.items():
        if color is not None:
            used_colors[u].add(color)
            used_colors[v].add(color)

    uncolored_edges = [edge for edge in graph.edges() if coloring[edge] is None]

    for edge in uncolored_edges:
        node_x, node_y = edge

        free_colors_x = set(range(max_degree)) - used_colors[node_x]
        free_colors_y = set(range(max_degree)) - used_colors[node_y]

        common_free_colors = free_colors_x & free_colors_y
        if common_free_colors:
            chosen_color = min(common_free_colors)
            coloring[edge] = chosen_color
            used_colors[node_x].add(chosen_color)
            used_colors[node_y].add(chosen_color)
        else:
            c_color = min(free_colors_x)
            for neighbor in graph.neighbors(node_y):
                e_prime = normalize(node_y, neighbor)
                if coloring[e_prime] == c_color:
                    break

            d_color = min(free_colors_y)

            path = [node_y]
            current = node_y
            current_color = c_color

            while True:
                next_vertex = None
                for nbr in graph.neighbors(current):
                    e = normalize(current, nbr)
                    if coloring[e] == current_color:
                        next_vertex = nbr
                        break
                if next_vertex is None:
                    break
                path.append(next_vertex)
                current = next_vertex
                current_color = d_color if current_color == c_color else c_color

            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                e = normalize(u, v)
                if coloring[e] == c_color:
                    coloring[e] = d_color
                elif coloring[e] == d_color:
                    coloring[e] = c_color

            for vertex in (path[0], path[-1]):
                refresh_used(vertex)

            coloring[edge] = c_color
            used_colors[node_x].add(c_color)
            used_colors[node_y].add(c_color)

    return coloring


def convert_edge_coloring_schedule(
    edge_coloring, stabilizer_type: str = "Z"
) -> Schedule:
    """Convert edge coloring to circuit schedule."""

    orient = {
        "Z": lambda e: e[::-1],
        "X": lambda e: e,
    }.get(stabilizer_type)
    if orient is None:
        raise ValueError(
            f"Invalid stabilizer_type '{stabilizer_type}'. Supported types: 'Z', 'X'."
        )

    edges_by_color: dict[int, GateLayer] = defaultdict(list)
    for edge, color in edge_coloring.items():
        ctrl, tgt = orient(edge)
        edges_by_color[color].append(CNOTGate(ctrl, tgt))

    return Schedule([edges for _, edges in sorted(edges_by_color.items())])


def visualize_graph(graph, coloring):
    """Visualize the graph and edge coloring"""
    # Get the two sets of nodes in the bipartite graph
    left_nodes = {n for n, d in graph.nodes(data=True) if d.get("bipartite") == 0}
    right_nodes = {n for n, d in graph.nodes(data=True) if d.get("bipartite") == 1}

    # Set the y-coordinate of left nodes to 5, right nodes to 0
    pos = {}

    # Left nodes, y = 5, different x coordinates
    for idx, node in enumerate(left_nodes):  # Left nodes
        pos[node] = (idx, 5)  # Different x, fixed y = 5

    # Right nodes, y = 0, different x coordinates
    for idx, node in enumerate(right_nodes):  # Right nodes
        pos[node] = (idx, 0)  # Different x, fixed y = 0

    # Get edge colors
    edge_colors = [coloring[edge] for edge in graph.edges()]

    # Draw the graph
    nx.draw(
        graph,
        pos,
        with_labels=True,
        node_color="lightblue",
        edge_color=edge_colors,
        edge_cmap=plt.cm.rainbow,
        width=2,
    )

    plt.title("Bipartite Graph Coloring")
    plt.show()


def _solve_visitation(
    matrix_x, matrix_z, depth_max, max_seconds: int
) -> Optional[VisitationResult]:
    """Internal helper to solve visitation constraints."""
    logger.info(f"Solving visitation problem with timeout {max_seconds}s")
    num_data = len(matrix_x[0])
    assert len(matrix_z[0]) == num_data

    model = cp_model.CpModel()

    def init_vars(matrix, prefix):
        checks = len(matrix)
        access = [
            [
                [model.NewBoolVar(f"{prefix}_{i}_{j}_{k}") for k in range(depth_max)]
                for j in range(num_data)
            ]
            for i in range(checks)
        ]
        times = [
            [
                model.NewIntVar(-1, depth_max - 1, f"T_{prefix}_{i}_{j}")
                for j in range(num_data)
            ]
            for i in range(checks)
        ]
        return access, times

    x_access, t_x = init_vars(matrix_x, "X")
    z_access, t_z = init_vars(matrix_z, "Z")

    def apply_matrix(matrix, access):
        for i in range(len(matrix)):
            for j in range(num_data):
                if matrix[i][j] == 1:
                    # TODO: How about addExactlyOne
                    model.Add(sum(access[i][j][k] for k in range(depth_max)) == 1)
                else:
                    # TODO: if sum(access[i][j][k] for k in range(t_max)) == 0?
                    for k in range(depth_max):
                        model.Add(access[i][j][k] == 0)

    apply_matrix(matrix_x, x_access)
    apply_matrix(matrix_z, z_access)

    for j in range(num_data):
        for k in range(depth_max):
            model.Add(
                sum(x_access[i][j][k] for i in range(len(matrix_x)))
                + sum(z_access[i][j][k] for i in range(len(matrix_z)))
                <= 1
            )

    for access in (x_access, z_access):
        for i in range(len(access)):
            for k in range(depth_max):
                model.Add(sum(access[i][j][k] for j in range(num_data)) <= 1)

    for access, times in ((x_access, t_x), (z_access, t_z)):
        for i in range(len(access)):
            for j in range(num_data):
                model.Add(
                    times[i][j]
                    == sum((k + 1) * access[i][j][k] for k in range(depth_max)) - 1
                )

    for x_idx in range(len(matrix_x)):
        for z_idx in range(len(matrix_z)):
            common = [
                k for k in range(num_data) if matrix_x[x_idx][k] and matrix_z[z_idx][k]
            ]
            if not common:
                continue
            comps = []
            for k in common:
                cmp_var = model.NewBoolVar(f"cmp_x{x_idx}_z{z_idx}_k{k}")
                model.Add(t_x[x_idx][k] < t_z[z_idx][k]).OnlyEnforceIf(cmp_var)
                model.Add(t_x[x_idx][k] >= t_z[z_idx][k]).OnlyEnforceIf(cmp_var.Not())
                comps.append(cmp_var)
            parity = model.NewIntVar(0, len(common) // 2, f"even_x{x_idx}_z{z_idx}")
            model.Add(sum(comps) == 2 * parity)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max_seconds
    status = solver.Solve(model)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        logger.info(f"Perfect Solution for T_max = {depth_max}:")
        return VisitationResult(
            x_check_orders=[
                [solver.Value(t_x[i][j]) for j in range(num_data)]
                for i in range(len(matrix_x))
            ],
            z_check_orders=[
                [solver.Value(t_z[i][j]) for j in range(num_data)]
                for i in range(len(matrix_z))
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


def check_visitation(matrix_x, matrix_z, time_max) -> Optional[VisitationResult]:
    """Check if the visitation constraints are satisfiable using CP-SAT."""

    return _solve_visitation(matrix_x, matrix_z, time_max, 300)


def check_visitation_cp_sat(matrix_x, matrix_z, t_max) -> Optional[VisitationResult]:
    """Check if a solution exists for the given ``t_max``."""

    return _solve_visitation(matrix_x, matrix_z, t_max, 2 * 3600)


def find_minimal_t_max(
    matrix_x,
    matrix_z,
    initial_t_max: int = 1,
    max_attempts: int = 20,
    cp_sat: bool = False,
) -> Optional[VisitationResult]:
    """Find the minimal ``t_max`` that satisfies visitation constraints."""

    t_max = initial_t_max
    for _ in range(max_attempts):
        logger.info(f"Attempting T_max = {t_max}...")
        if cp_sat:
            result = check_visitation_cp_sat(matrix_x, matrix_z, t_max)
        else:
            result = check_visitation(matrix_x, matrix_z, t_max)
        if result:
            return VisitationResult(
                x_check_orders=result.x_check_orders,
                z_check_orders=result.z_check_orders,
            )
        t_max += 1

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
