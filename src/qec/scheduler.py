"""Scheduling utilities for stabilizer measurement circuits.

Core inputs are captured in :class:`ScheduleProblem` and results are returned
as :class:`ScheduleResult`.  The :class:`CircuitScheduler` class implements a
few simple scheduling strategies while auxiliary helpers remain as standalone
functions.

Origin Author: Kai Zhang
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from ortools.sat.python import cp_model

Gate = Tuple[int, int]
Schedule = List[List[Gate]]


@dataclass(frozen=True)
class ScheduleProblem:
    """Collection of matrices and qubit indices describing the problem."""

    matrix_x: np.ndarray
    matrix_z: np.ndarray
    ancilla_x: Sequence[int]
    ancilla_z: Sequence[int]
    data_qubit: Sequence[int]


@dataclass
class ScheduleResult:
    """Scheduling outcome containing per-time-step CNOT operations."""

    depth: int
    schedule_x: Schedule
    schedule_z: Schedule

    @property
    def combined(self) -> Schedule:
        """Combined ``X`` and ``Z`` schedules padded to equal depth."""

        sched: Schedule = [[] for _ in range(self.depth)]
        for t in range(self.depth):
            if t < len(self.schedule_x):
                sched[t].extend(self.schedule_x[t])
            if t < len(self.schedule_z):
                sched[t].extend(self.schedule_z[t])
        return sched


class CircuitScheduler:
    """Algorithms that produce measurement schedules for a problem."""

    def __init__(self, problem: ScheduleProblem):
        self.problem = problem

    def naive(self) -> ScheduleResult:
        """Greedy scheduling that avoids qubit conflicts."""

        def _build_ops(
            matrix: np.ndarray, ancilla: Sequence[int], *, reverse: bool
        ) -> List[Gate]:
            ops: List[Gate] = []
            for idx, anc in enumerate(ancilla):
                stabilizer = matrix[idx]
                targets = [
                    self.problem.data_qubit[j] for j in np.where(stabilizer == 1)[0]
                ]
                if reverse:
                    ops.extend([(target, anc) for target in targets])
                else:
                    ops.extend([(anc, target) for target in targets])
            return ops

        def _schedule(ops: List[Gate]) -> Schedule:
            schedule: Schedule = []
            remaining = ops
            while any(remaining):
                step: List[Gate] = []
                used: set[int] = set()
                next_ops: List[Gate] = []
                for op in remaining:
                    if op[0] in used or op[1] in used:
                        next_ops.append(op)
                        continue
                    step.append(op)
                    used.update(op)
                schedule.append(step)
                remaining = next_ops
            return schedule

        ops_x = _build_ops(self.problem.matrix_x, self.problem.ancilla_x, reverse=False)
        ops_z = _build_ops(self.problem.matrix_z, self.problem.ancilla_z, reverse=True)

        schedule_x = _schedule(ops_x)
        schedule_z = _schedule(ops_z)
        depth = len(schedule_x) + len(schedule_z)
        return ScheduleResult(depth=depth, schedule_x=schedule_x, schedule_z=schedule_z)

    # ------------------------------------------------------------------
    # SAT/SMT helpers (unchanged from legacy implementation)
    # ------------------------------------------------------------------
    @staticmethod
    def check_visitation(
        matrix_x: List[List[int]], matrix_z: List[List[int]], time_max: int
    ):
        """Solve visitation constraints using CP-SAT."""

        n = len(matrix_x[0])
        mx = len(matrix_x)
        mz = len(matrix_z)

        model = cp_model.CpModel()

        X = [
            [
                [model.NewBoolVar(f"X_{i}_{j}_{k}") for k in range(time_max)]
                for j in range(n)
            ]
            for i in range(mx)
        ]
        Z = [
            [
                [model.NewBoolVar(f"Z_{i}_{j}_{k}") for k in range(time_max)]
                for j in range(n)
            ]
            for i in range(mz)
        ]

        T_X = [
            [model.NewIntVar(-1, time_max - 1, f"T_X_{i}_{j}") for j in range(n)]
            for i in range(mx)
        ]
        T_Z = [
            [model.NewIntVar(-1, time_max - 1, f"T_Z_{i}_{j}") for j in range(n)]
            for i in range(mz)
        ]

        for i in range(mx):
            for j in range(n):
                if matrix_x[i][j] == 1:
                    model.Add(sum(X[i][j][k] for k in range(time_max)) == 1)
                else:
                    for k in range(time_max):
                        model.Add(X[i][j][k] == 0)

        for i in range(mz):
            for j in range(n):
                if matrix_z[i][j] == 1:
                    model.Add(sum(Z[i][j][k] for k in range(time_max)) == 1)
                else:
                    for k in range(time_max):
                        model.Add(Z[i][j][k] == 0)

        for j in range(n):
            for k in range(time_max):
                model.Add(
                    sum(X[i][j][k] for i in range(mx))
                    + sum(Z[i][j][k] for i in range(mz))
                    <= 1
                )

        for i in range(mx):
            for k in range(time_max):
                model.Add(sum(X[i][j][k] for j in range(n)) <= 1)
        for i in range(mz):
            for k in range(time_max):
                model.Add(sum(Z[i][j][k] for j in range(n)) <= 1)

        for i in range(mx):
            for j in range(n):
                model.Add(
                    T_X[i][j] == sum((k + 1) * X[i][j][k] for k in range(time_max)) - 1
                )
        for i in range(mz):
            for j in range(n):
                model.Add(
                    T_Z[i][j] == sum((k + 1) * Z[i][j][k] for k in range(time_max)) - 1
                )

        for x_i in range(mx):
            for z_j in range(mz):
                common = [k for k in range(n) if matrix_x[x_i][k] and matrix_z[z_j][k]]
                if not common:
                    continue
                comps = []
                for k in common:
                    b = model.NewBoolVar(f"cmp_x{x_i}_z{z_j}_k{k}")
                    model.Add(T_X[x_i][k] < T_Z[z_j][k]).OnlyEnforceIf(b)
                    model.Add(T_X[x_i][k] >= T_Z[z_j][k]).OnlyEnforceIf(b.Not())
                    comps.append(b)
                e = model.NewIntVar(0, len(common) // 2, f"even_x{x_i}_z{z_j}")
                model.Add(sum(comps) == 2 * e)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 2 * 3600
        status = solver.Solve(model)

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return {
                "T_X": [[solver.Value(T_X[i][j]) for j in range(n)] for i in range(mx)],
                "T_Z": [[solver.Value(T_Z[i][j]) for j in range(n)] for i in range(mz)],
            }
        if status == cp_model.INFEASIBLE:
            return None
        if status == cp_model.UNKNOWN:
            return None
        return None  # pragma: no cover

    @staticmethod
    def check_visitation_cp_sat(
        matrix_x: List[List[int]], matrix_z: List[List[int]], t_max: int
    ):
        """Simpler CP-SAT visitation model used inside :meth:`find_minimal_t_max`."""

        n = len(matrix_x[0])
        mx = len(matrix_x)
        mz = len(matrix_z)

        model = cp_model.CpModel()

        X = [
            [
                [model.NewBoolVar(f"X_{i}_{j}_{k}") for k in range(t_max)]
                for j in range(n)
            ]
            for i in range(mx)
        ]
        Z = [
            [
                [model.NewBoolVar(f"Z_{i}_{j}_{k}") for k in range(t_max)]
                for j in range(n)
            ]
            for i in range(mz)
        ]

        T_X = [
            [model.NewIntVar(-1, t_max - 1, f"T_X_{i}_{j}") for j in range(n)]
            for i in range(mx)
        ]
        T_Z = [
            [model.NewIntVar(-1, t_max - 1, f"T_Z_{i}_{j}") for j in range(n)]
            for i in range(mz)
        ]

        for i in range(mx):
            for j in range(n):
                if matrix_x[i][j] == 1:
                    model.Add(sum(X[i][j][k] for k in range(t_max)) == 1)
                else:
                    for k in range(t_max):
                        model.Add(X[i][j][k] == 0)

        for i in range(mz):
            for j in range(n):
                if matrix_z[i][j] == 1:
                    model.Add(sum(Z[i][j][k] for k in range(t_max)) == 1)
                else:
                    for k in range(t_max):
                        model.Add(Z[i][j][k] == 0)

        for j in range(n):
            for k in range(t_max):
                model.Add(
                    sum(X[i][j][k] for i in range(mx))
                    + sum(Z[i][j][k] for i in range(mz))
                    <= 1
                )

        for i in range(mx):
            for k in range(t_max):
                model.Add(sum(X[i][j][k] for j in range(n)) <= 1)
        for i in range(mz):
            for k in range(t_max):
                model.Add(sum(Z[i][j][k] for j in range(n)) <= 1)

        for i in range(mx):
            for j in range(n):
                model.Add(
                    T_X[i][j] == sum((k + 1) * X[i][j][k] for k in range(t_max)) - 1
                )
        for i in range(mz):
            for j in range(n):
                model.Add(
                    T_Z[i][j] == sum((k + 1) * Z[i][j][k] for k in range(t_max)) - 1
                )

        for x_i in range(mx):
            for z_j in range(mz):
                common = [k for k in range(n) if matrix_x[x_i][k] and matrix_z[z_j][k]]
                if not common:
                    continue
                comps = []
                for k in common:
                    b = model.NewBoolVar(f"cmp_x{x_i}_z{z_j}_k{k}")
                    model.Add(T_X[x_i][k] < T_Z[z_j][k]).OnlyEnforceIf(b)
                    model.Add(T_X[x_i][k] >= T_Z[z_j][k]).OnlyEnforceIf(b.Not())
                    comps.append(b)
                e = model.NewIntVar(0, len(common) // 2, f"even_x{x_i}_z{z_j}")
                model.Add(sum(comps) == 2 * e)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 2 * 3600
        status = solver.Solve(model)

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return {
                "T_X": [[solver.Value(T_X[i][j]) for j in range(n)] for i in range(mx)],
                "T_Z": [[solver.Value(T_Z[i][j]) for j in range(n)] for i in range(mz)],
            }
        if status == cp_model.INFEASIBLE:
            return None
        if status == cp_model.UNKNOWN:
            return None
        return None  # pragma: no cover

    def find_minimal_t_max(
        self, start_t_max: int = 1, max_attempts: int = 20, cp_sat: bool = False
    ) -> Dict[str, object] | None:
        """Search for the minimal ``T_max`` satisfying visitation constraints."""

        t_max = start_t_max
        for _ in range(max_attempts):
            if cp_sat:
                result = self.check_visitation_cp_sat(
                    self.problem.matrix_x.tolist(),
                    self.problem.matrix_z.tolist(),
                    t_max,
                )
            else:
                result = self.check_visitation(
                    self.problem.matrix_x.tolist(),
                    self.problem.matrix_z.tolist(),
                    t_max,
                )
            if result:
                return {"max_time": t_max, "T_X": result["T_X"], "T_Z": result["T_Z"]}
            t_max += 1
        return None


# ------------------------------------------------------------------
# Graph and SMT utilities (standalone functions)
# ------------------------------------------------------------------


def parity_check_to_bipartite(
    check_matrix: np.ndarray, ancilla_qubits: Sequence[int], data_qubits: Sequence[int]
) -> nx.Graph:
    """Convert a parity‑check matrix to a bipartite graph."""

    m, n = check_matrix.shape
    graph = nx.Graph()

    for anc in ancilla_qubits:
        graph.add_node(anc, bipartite=0)
    for data in data_qubits:
        graph.add_node(data, bipartite=1)

    for i in range(m):
        for j in range(n):
            if check_matrix[i][j] == 1:
                graph.add_edge(ancilla_qubits[i], data_qubits[j])

    return graph


def bipartite_edge_coloring_heuristic(bi_graph: nx.Graph) -> Dict[Gate, int]:
    """Heuristic edge colouring for bipartite graphs."""

    if not nx.is_bipartite(bi_graph):  # pragma: no cover - defensive
        raise ValueError("The input graph is not bipartite")

    delta = max(bi_graph.degree(v) for v in bi_graph.nodes())
    coloring: Dict[Gate, int | None] = {edge: None for edge in bi_graph.edges()}

    color_cnt = 0
    for color in range(delta):
        remaining_edges = [e for e in bi_graph.edges() if coloring[e] is None]
        if not remaining_edges:
            break
        remaining_graph = bi_graph.edge_subgraph(remaining_edges)
        matching = nx.max_weight_matching(remaining_graph, maxcardinality=True)
        for u, v in matching:
            edge = (u, v) if (u, v) in coloring else (v, u)
            coloring[edge] = color
            color_cnt += 1

    if color_cnt == len(bi_graph.edges()):
        return {edge: int(col) for edge, col in coloring.items() if col is not None}

    used_colors = {v: set() for v in bi_graph.nodes()}
    for edge, color in coloring.items():
        if color is not None:
            u, v = edge
            used_colors[u].add(color)
            used_colors[v].add(color)

    uncolored_edges = [edge for edge in bi_graph.edges() if coloring[edge] is None]

    for uncolored_edge in uncolored_edges:
        x, y = uncolored_edge
        free_x = set(range(delta)) - used_colors[x]
        free_y = set(range(delta)) - used_colors[y]
        common = free_x & free_y
        if common:
            c = min(common)
            coloring[uncolored_edge] = c
            used_colors[x].add(c)
            used_colors[y].add(c)
        else:
            c = min(free_x)
            for z in bi_graph.neighbors(y):
                e_prime = (y, z) if (y, z) in coloring else (z, y)
                if coloring[e_prime] == c:
                    break
            d = min(free_y)
            path = [y]
            current = y
            current_color = c
            while True:
                next_vertex = None
                for u in bi_graph.neighbors(current):
                    edge = (current, u) if (current, u) in coloring else (u, current)
                    if coloring[edge] == current_color:
                        next_vertex = u
                        break
                if next_vertex is None:
                    break
                path.append(next_vertex)
                current = next_vertex
                current_color = d if current_color == c else c
            coloring[uncolored_edge] = c
            used_colors[x].add(c)
            used_colors[y].add(c)

    return {edge: int(col) for edge, col in coloring.items() if col is not None}


def convert_edge_coloring_schedule(
    edge_coloring: Dict[Gate, int], type: str = "Z"
) -> Schedule:
    """Convert an edge colouring into a sequential schedule."""

    color_groups: Dict[int, List[Gate]] = {}

    if type == "Z":
        for (data, anc), color in edge_coloring.items():
            color_groups.setdefault(color, []).append((data, anc))
    elif type == "X":
        for (anc, data), color in edge_coloring.items():
            color_groups.setdefault(color, []).append((anc, data))
    else:  # pragma: no cover - defensive
        raise ValueError(f"Invalid type '{type}'. Supported types: 'Z', 'X'.")

    return [edges for _, edges in sorted(color_groups.items())]


def max_row_column_weight(matrix: np.ndarray) -> Tuple[int, int]:
    """Maximum weight among rows and columns of a 0/1 matrix."""

    row_weights = np.sum(matrix, axis=1)
    col_weights = np.sum(matrix, axis=0)
    return int(np.max(row_weights)), int(np.max(col_weights))


def convert_smt_schedule(
    time_x: List[List[int]],
    time_z: List[List[int]],
    ancilla_qubits_x: Sequence[int],
    ancilla_qubits_z: Sequence[int],
    data_qubits: Sequence[int],
) -> Tuple[int, Schedule, Schedule]:
    """Convert SMT solver output to scheduling arrays."""

    max_tx = max(max(row) for row in time_x)
    max_tz = max(max(row) for row in time_z)
    t_max = max(max_tx, max_tz)
    schedule_x: Schedule = [[] for _ in range(t_max + 1)]
    schedule_z: Schedule = [[] for _ in range(t_max + 1)]

    for idx, anc in enumerate(ancilla_qubits_x):
        tx_i = time_x[idx]
        for j, k in enumerate(tx_i):
            if k != -1:
                schedule_x[k].append((anc, data_qubits[j]))

    for idx, anc in enumerate(ancilla_qubits_z):
        tz_i = time_z[idx]
        for j, k in enumerate(tz_i):
            if k != -1:
                schedule_z[k].append((data_qubits[j], anc))

    depth = t_max + 1
    return depth, schedule_x, schedule_z


def visualize_graph(graph: nx.Graph, coloring: Dict[Gate, int]) -> None:
    """Display a coloured bipartite graph using ``matplotlib``."""

    left_nodes = {n for n, d in graph.nodes(data=True) if d.get("bipartite") == 0}
    right_nodes = {n for n, d in graph.nodes(data=True) if d.get("bipartite") == 1}

    pos: Dict[int, Tuple[int, int]] = {}
    for idx, node in enumerate(left_nodes):
        pos[node] = (idx, 5)
    for idx, node in enumerate(right_nodes):
        pos[node] = (idx, 0)

    edge_colors = [coloring[edge] for edge in graph.edges()]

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
