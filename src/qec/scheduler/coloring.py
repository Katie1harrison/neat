"""Heuristic bipartite edge-coloring scheduler."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from .utils import CNOTGate, GateLayer, Qubit, Schedule


class ColoringModel:
    """Greedy edge-coloring model for scheduling CNOT interactions."""

    def __init__(
        self,
        check_matrix: np.ndarray,
        ancilla_qubits: List[Qubit],
        data_qubits: List[Qubit],
    ) -> None:
        self.check_matrix = check_matrix
        self.ancilla_qubits = ancilla_qubits
        self.data_qubits = data_qubits

        self._graph: nx.Graph = self._build_graph()
        self._coloring: Dict[tuple[Qubit, Qubit], int] = (
            self._color_graph(self._graph)
        )

    def _build_graph(self) -> nx.Graph:
        graph: nx.Graph = nx.Graph()
        m, n = self.check_matrix.shape
        for anc in self.ancilla_qubits:
            graph.add_node(anc, bipartite=0)
        for data in self.data_qubits:
            graph.add_node(data, bipartite=1)
        for i in range(m):
            for j in range(n):
                if self.check_matrix[i][j] == 1:
                    graph.add_edge(
                        self.ancilla_qubits[i], self.data_qubits[j]
                    )
        return graph

    @staticmethod
    def _color_graph(
        graph: nx.Graph,
    ) -> Dict[tuple[Qubit, Qubit], int]:
        if not nx.is_bipartite(graph):
            raise ValueError("The input graph is not bipartite")

        max_degree = max(dict(graph.degree()).values())
        uncolored: set[tuple[Qubit, Qubit]] = set(graph.edges())
        coloring: Dict[tuple[Qubit, Qubit], int] = {}

        def normalize(
            edge: tuple[Qubit, Qubit],
        ) -> tuple[Qubit, Qubit]:
            u, v = edge
            return edge if edge in uncolored else (v, u)

        color = 0
        while uncolored:
            subgraph = graph.edge_subgraph(uncolored)
            matching = nx.max_weight_matching(
                subgraph, maxcardinality=True
            )
            if not matching:
                raise RuntimeError(
                    "Failed to find matching for remaining edges"
                )
            for edge in matching:
                norm = normalize(edge)
                coloring[norm] = color
                uncolored.remove(norm)
            color += 1

        if color > max_degree:
            raise RuntimeError(
                "Edge coloring exceeded maximum degree"
            )

        return coloring

    def schedule(self, stabilizer_type: str) -> Schedule:
        """return schedule based on the coloring graph"""
        if stabilizer_type not in ("X", "Z"):
            raise ValueError(
                f"Invalid stabilizer_type '{stabilizer_type}'."
                "Supported types: 'Z', 'X'."
            )
        orient = {"Z": lambda e: e[::-1], "X": lambda e: e}[
            stabilizer_type
        ]
        edges_by_color: Dict[int, GateLayer] = defaultdict(GateLayer)
        for edge, color in self._coloring.items():
            ctrl, tgt = orient(edge)
            edges_by_color[color].append(CNOTGate(ctrl, tgt))
        return Schedule(
            [gates for _, gates in sorted(edges_by_color.items())]
        )

    def visualize(self) -> None:
        """save biGraph with coloring and show"""
        if not self._coloring:
            raise ValueError("Call solve() before visualize()")
        left_nodes = {
            n
            for n, d in self._graph.nodes(data=True)
            if d.get("bipartite") == 0
        }
        right_nodes = {
            n
            for n, d in self._graph.nodes(data=True)
            if d.get("bipartite") == 1
        }
        pos: Dict[Qubit, tuple[int, int]] = {}
        for idx, node in enumerate(left_nodes):
            pos[node] = (idx, 5)
        for idx, node in enumerate(right_nodes):
            pos[node] = (idx, 0)
        edge_colors = [
            self._coloring[edge] for edge in self._graph.edges()
        ]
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
