"""Heuristic bipartite edge-coloring scheduler."""

from __future__ import annotations

from typing import Dict

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from .utils import Qubit, VisitOrder


class ColoringModel:
    """Greedy edge-coloring model for scheduling CNOT interactions."""

    def __init__(
        self,
        check_matrix: np.ndarray,
    ) -> None:
        self.check_matrix: np.array = check_matrix
        self.num_ancilla, self.num_data_qubit = (
            self.check_matrix.shape
        )

        self.ancillas = list(range(self.num_ancilla))
        self.data_qubits = list(
            range(
                self.num_ancilla,
                self.num_ancilla + self.num_data_qubit,
            )
        )

        self._graph: nx.Graph = self._build_graph()
        self._coloring: Dict[tuple[Qubit, Qubit], int] = (
            self._color_graph(self._graph)
        )

    def _build_graph(self) -> nx.Graph:
        graph: nx.Graph = nx.Graph()

        for anc in self.ancillas:
            graph.add_node(anc, bipartite=0)
        for data in self.data_qubits:
            graph.add_node(data, bipartite=1)

        for a_idx in range(self.num_ancilla):
            for q_idx in range(self.num_data_qubit):
                if self.check_matrix[a_idx][q_idx] == 1:
                    graph.add_edge(
                        self.ancillas[a_idx], self.data_qubits[q_idx]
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

    def visitation_orders(self) -> VisitOrder:
        """Return visitation orders derived from the edge coloring."""

        orders = [
            [-1 for _ in range(self.num_data_qubit)]
            for _ in range(self.num_ancilla)
        ]
        for ancilla_idx, ancilla in enumerate(self.ancillas):
            for data_idx, data in enumerate(self.data_qubits):
                if self.check_matrix[ancilla_idx][data_idx] == 0:
                    continue
                orders[ancilla_idx][data_idx] = self._coloring[
                    (ancilla, data)
                ]
        return VisitOrder(orders)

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
