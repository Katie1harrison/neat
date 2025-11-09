"""
the SAT model to solve the grid problem using OR-Tools CP-SAT
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import (
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

import matplotlib.pyplot as plt
from loguru import logger
from matplotlib import cm
from matplotlib.patches import FancyArrowPatch
from ortools.sat.python import cp_model

from .geometry import (
    Bounds,
    DirectedEdge,
    DirectedLine,
    EdgeSet,
    Node,
)
from .predicates import EdgePairPredicate

# -------------------------- Configuration & DTOs --------------------------


@dataclass()
class ModelConfig:
    """
    - ignore_loops: drop explicit (u,u) edges before checking.
    - include_zero_length_edges: if False, gate pairwise checks when an edge becomes
      zero-length (endpoints coincide) due to collapsible-group coincidence.
    - unordered_pairs: True => check each unordered pair once; False => ordered pairs.
    """

    bounds: Optional[Bounds] = None
    ignore_loops: bool = True
    include_zero_length_edges: bool = False
    unordered_pairs: bool = True

    def copy(self):
        """deep copy to avoid shared state"""
        return deepcopy(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        """
        Create a ModelConfig from a dictionary, filling in defaults
        for missing fields.
        """
        return cls(
            bounds=Bounds.from_dict(data.get("bounds")),
            ignore_loops=data.get("ignore_loops", True),
            include_zero_length_edges=data.get(
                "include_zero_length_edges", False
            ),
            unordered_pairs=data.get("unordered_pairs", True),
        )


class GridEdgeSMT:
    """CP-SAT model operating on a collection of directed edges."""

    def __init__(
        self,
        *,
        edge_sets: List[EdgeSet],
        predicate: Type[EdgePairPredicate],
        collapsible_groups: Optional[Sequence[Sequence[int]]] = None,
        config: Optional[ModelConfig] = None,
    ) -> None:  # pylint: disable=too-many-arguments
        self.edge_sets = edge_sets

        self.predicate = predicate
        self.groups = collapsible_groups or []
        self.cfg = config or ModelConfig()

        self._solution: Optional[GridSolution] = None
        self.last_solution: Optional[GridSolution] = None

        self.apply_constraints()

    @property
    def nodes(self) -> list[Node]:
        """return all nodes in the edge sets"""
        return list(set().union(*(es.nodes for es in self.edge_sets)))

    def _quick_check(self) -> bool:
        """Perform lightweight sanity checks before invoking the solver."""

        nodes_num = len(self.nodes)
        if self.cfg.bounds:
            collapsible_list: list[Node] = []
            for group in self.groups:
                collapsible_list.extend(group)

            # `Bounds.size` is a property giving the total number of grid points.
            # In earlier versions this was a method, but now it is accessed
            # without calling.  Using parentheses here triggers a ``TypeError``
            # during the quick sanity check in the tests.
            if self.cfg.bounds.size <= nodes_num - len(
                set(collapsible_list)
            ):
                logger.debug(
                    f"Bounds {self.cfg.bounds} too small for {nodes_num} nodes"
                )
                return False

        return True

    def apply_constraints(self) -> None:
        """Create all solver variables and install global constraints."""
        logger.info(f"begin solve, config:\n{self.cfg}")

        b = self.cfg.bounds
        if b is None:
            raise ValueError(
                "Bounds must be provided for CP-SAT model"
            )

        self.model = cp_model.CpModel()
        self.coords = {
            node: (
                self.model.NewIntVar(b.xmin, b.xmax, f"x_{node}"),
                self.model.NewIntVar(b.ymin, b.ymax, f"y_{node}"),
            )
            for node in self.nodes
        }

        self._install_distinctness()
        self._install_edge_pair_constraints()

    def edge_sets_pop(self):
        """Remove the last edge from the final edge set, dropping empty sets."""

        assert (
            self.edge_sets
        ), "there should some edge sets in this problem"
        assert self.edge_sets[-1].edges, ValueError("a null list")
        removed = self.edge_sets[-1].edges.pop()
        logger.debug(
            f"Removed edge {removed} from edge set '{self.edge_sets[-1].name}'"
        )
        if len(self.edge_sets[-1].edges) == 0:
            self.edge_sets.pop()

    def edge_sets_split(self) -> list[EdgeSet]:
        """
        Find the EdgeSet with the most edges and split it into two EdgeSets.
        - Preserves the order of edges.
        - If the count is odd, the second set gets the extra edge.
        - Returns a NEW list; self.edge_sets is not mutated.
        """
        if not self.edge_sets:
            return []

        max_len = max(es.len for es in self.edge_sets)
        idx_max = max(
            i
            for i, es in enumerate(self.edge_sets)
            if es.len == max_len
        )
        target = self.edge_sets[idx_max]
        n = target.len

        if n < 2:
            raise ValueError(
                f"EdgeSet '{target.name}' has fewer than 2 edges (n={n}); cannot split."
            )

        mid = n // 2
        left_edges = target.edges[:mid]
        right_edges = target.edges[mid:]

        left_name = f"{target.name}+"
        right_name = f"{target.name}-"

        left_set = EdgeSet(name=left_name, edges=deepcopy(left_edges))
        right_set = EdgeSet(
            name=right_name, edges=deepcopy(right_edges)
        )

        new_sets: List[EdgeSet] = deepcopy(self.edge_sets)
        new_sets.pop(idx_max)
        new_sets.insert(idx_max, right_set)
        new_sets.insert(idx_max, left_set)

        return new_sets

    @property
    def solution(self) -> Optional["GridSolution"]:
        """Return the most recent :class:`GridSolution`, if any."""
        return self._solution

    def solve(self, timeout_ms: Optional[int] = None) -> bool:
        """Run the solver once. Returns True on SAT and caches a GridSolution."""

        if not self._quick_check():
            logger.critical("unSAT problem check by quick check")
            return False

        solver = cp_model.CpSolver()
        if timeout_ms is not None:
            solver.parameters.max_time_in_seconds = timeout_ms / 1000

        status = solver.Solve(self.model)

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            coords = {
                node: (
                    solver.Value(self.coords[node][0]),
                    solver.Value(self.coords[node][1]),
                )
                for node in self.nodes
            }
            self._solution = GridSolution(
                coords=coords,
                edge_sets=deepcopy(self.edge_sets),
                collapsible_groups=deepcopy(self.groups),
                config=self.cfg.copy(),
            )
            self.last_solution = self._solution
            return True

        self._solution = None
        return False

    def add_symmetry_break(
        self, pin_node: Node, x_val: int = 0, y_val: int = 0
    ) -> None:
        """Pin a given node to a fixed coordinate to break symmetries."""
        if pin_node in self.nodes:
            self.model.Add(self.coords[pin_node][0] == x_val)
            self.model.Add(self.coords[pin_node][1] == y_val)
        else:
            logger.error(
                f"pin node:{pin_node} is not in nodes:{self.nodes}"
            )

    def block_current_model(self) -> None:
        """Add a blocking clause to enumerate multiple solutions."""
        if not self.solution:
            return
        terms = []
        for node in self.nodes:
            x_var, y_var = self.coords[node]
            x_val, y_val = self.solution.coords[node]
            bx = self.model.NewBoolVar(f"bx_{node}")
            by = self.model.NewBoolVar(f"by_{node}")
            self.model.Add(x_var != x_val).OnlyEnforceIf(bx)
            self.model.Add(x_var == x_val).OnlyEnforceIf(bx.Not())
            self.model.Add(y_var != y_val).OnlyEnforceIf(by)
            self.model.Add(y_var == y_val).OnlyEnforceIf(by.Not())
            terms.extend([bx, by])
        self.model.AddBoolOr(terms)

    # ----- internals -----
    def _install_distinctness(self) -> None:
        """Ensure nodes from different groups occupy distinct coordinates."""

        gid = {node: -1 for node in self.nodes}
        for i, group in enumerate(self.groups):
            for node in group:
                gid[node] = i

        for i, node_i in enumerate(self.nodes):
            for node_j in self.nodes[i + 1 :]:
                same_group = (
                    gid[node_i] != -1 and gid[node_i] == gid[node_j]
                )
                if not same_group:
                    xi, yi = self.coords[node_i]
                    xj, yj = self.coords[node_j]
                    bx = self.model.NewBoolVar(
                        f"dx_{node_i}_{node_j}"
                    )
                    by = self.model.NewBoolVar(
                        f"dy_{node_i}_{node_j}"
                    )
                    self.model.Add(xi != xj).OnlyEnforceIf(bx)
                    self.model.Add(xi == xj).OnlyEnforceIf(bx.Not())
                    self.model.Add(yi != yj).OnlyEnforceIf(by)
                    self.model.Add(yi == yj).OnlyEnforceIf(by.Not())
                    self.model.AddBoolOr([bx, by])

    def _iter_edge_pairs(
        self, edges: Sequence[DirectedEdge]
    ) -> Iterator[Tuple[DirectedEdge, DirectedEdge]]:
        """Yield pairs of edges respecting configuration options."""
        work: List[DirectedEdge] = []
        if self.cfg.ignore_loops:
            for u, v in edges:
                if u != v:
                    work.append((u, v))
        else:
            work = list(edges)

        m = len(work)
        if self.cfg.unordered_pairs:
            for i in range(m):
                for j in range(i + 1, m):
                    yield work[i], work[j]
        else:
            for i in range(m):
                for j in range(m):
                    if i != j:
                        yield work[i], work[j]

    def _install_edge_pair_constraints(self) -> None:
        """Apply pairwise predicates to all edges within each set."""

        b = self.cfg.bounds
        assert b is not None
        max_delta = max(b.xmax - b.xmin - 1, b.ymax - b.ymin - 1)
        for es in self.edge_sets:
            for (u1, v1), (u2, v2) in self._iter_edge_pairs(es.edges):
                edge1 = DirectedLine.from_nodes(
                    start=self.coords[u1], end=self.coords[v1]
                )  # u1->v1
                edge2 = DirectedLine.from_nodes(
                    start=self.coords[u2], end=self.coords[v2]
                )  # u2->v2
                self.predicate(
                    edge1=edge1, edge2=edge2
                ).add_constraints(self.model, max_delta)


class GridSolution:
    """
    Result of a successful solve: mapping of node -> (x,y) coordinates,
    plus the minimal context needed to self-verify.
    """

    def __init__(
        self,
        coords: Dict[Node, Tuple[int, int]],
        edge_sets: Sequence[EdgeSet],
        collapsible_groups: Optional[Sequence[Sequence[Node]]] = None,
        config: Optional[ModelConfig] = None,
    ) -> None:
        self.coords: Dict[Node, Tuple[int, int]] = coords
        self.nodes = list(self.coords.keys())

        self.nodes_num: int = len(self.coords.keys())
        self.edge_sets: list[EdgeSet] = list(edge_sets)
        self.groups: list[list[Node]] = list(
            list(sorted(set(g)))
            for g in (collapsible_groups or [])
            if g and len(set(g)) > 0
        )
        self.cfg = config or ModelConfig()
        self._gid: Dict[Node, int] = {node: -1 for node in self.nodes}
        for i, group in enumerate(self.groups):
            for node in group:
                self._gid[node] = i

    def to_json(self, path: Union[str, Path]) -> None:
        """Serialize the solution to JSON."""
        data = {
            "coords": {
                node: list(coord)
                for node, coord in self.coords.items()
            },
            "edge_sets": [asdict(es) for es in self.edge_sets],
            "collapsible_groups": self.groups,
            "config": asdict(self.cfg),
        }
        Path(path).write_text(
            json.dumps(data, indent=2), encoding="utf-8"
        )

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "GridSolution":
        """Load a GridSolution from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = ModelConfig.from_dict(data.get("config", {}))
        edge_sets = [EdgeSet(**es) for es in data["edge_sets"]]
        coords = {int(k): tuple(v) for k, v in data["coords"].items()}
        return cls(
            coords=coords,
            edge_sets=edge_sets,
            collapsible_groups=data.get("collapsible_groups"),
            config=cfg,
        )

    # --- verification utilities ---
    def _in_bounds(self, x: int, y: int) -> bool:
        if not self.cfg.bounds:
            return True
        b = self.cfg.bounds
        return (b.xmin <= x < b.xmax) and (b.ymin <= y < b.ymax)

    def _different_or_same_allowed(
        self, node1: Node, node2: Node
    ) -> bool:
        xi, yi = self.coords[node1]
        xj, yj = self.coords[node2]
        same_group = self._gid.get(node1) != -1 and (
            self._gid.get(node1) == self._gid.get(node2)
        )
        if same_group:
            return True
        return (xi != xj) or (yi != yj)

    def _edge_zero_length(self, u: int, v: int) -> bool:
        xu, yu = self.coords[u]
        xv, yv = self.coords[v]
        return (xu == xv) and (yu == yv)

    def _iter_edge_pairs(self, edges: Sequence[Tuple[Node, Node]]):
        work: List[Tuple[int, int]] = []
        if self.cfg.ignore_loops:
            work = [(u, v) for (u, v) in edges if u != v]
        else:
            work = list(edges)

        m = len(work)
        if self.cfg.unordered_pairs:
            for i in range(m):
                for j in range(i + 1, m):
                    yield work[i], work[j]
        else:
            for i in range(m):
                for j in range(m):
                    if i != j:
                        yield work[i], work[j]

    def _verify_edge(
        self, edges: Sequence[Tuple[Node, Node]]
    ) -> bool:
        for u, v in edges:
            if (u not in self.nodes) or (v not in self.nodes):
                return False
        return True

    # --- public API ---

    def verify(self, predicate: Type[EdgePairPredicate]) -> bool:
        """Verify that all constraints are satisfied."""
        logger.info(f"Verifying solution for {self.nodes_num} nodes")
        for node, (x, y) in self.coords.items():
            if not self._in_bounds(x, y):
                logger.error(
                    f"node {node} out of bound, here it is in {(x, y)}"
                )
                return False

        for i, node_i in enumerate(self.nodes[:-1]):
            for node_j in self.nodes[i + 1 :]:
                if not self._different_or_same_allowed(
                    node_i, node_j
                ):
                    return False

        for es in self.edge_sets:
            if not self._verify_edge(es.edges):
                return False

            for (u1, v1), (u2, v2) in self._iter_edge_pairs(es.edges):
                if not self.cfg.include_zero_length_edges:
                    if self._edge_zero_length(
                        u1, v1
                    ) or self._edge_zero_length(u2, v2):
                        continue
                e1 = DirectedLine.from_nodes(
                    start=self.coords[u1], end=self.coords[v1]
                )
                e2 = DirectedLine.from_nodes(
                    start=self.coords[u2], end=self.coords[v2]
                )

                if not predicate(e1, e2).check():
                    return False
        return True

    def __str__(self) -> str:
        lines = [f"GridSolution(n={self.nodes_num})"]
        for node, (x, y) in self.coords.items():
            lines.append(f"  node {node}: ({x}, {y})")
        return "\n".join(lines)

    def visualize_static(
        self,
        path: Union[Path, str] = None,
        show_nodes: list[Node] = None,
    ) -> None:
        """Visualize node coordinates and optionally edges."""
        if not show_nodes:
            show_nodes = self.nodes
        _, ax = plt.subplots()

        margin = 0.5
        xs = [self.coords[n][0] for n in show_nodes]
        ys = [self.coords[n][1] for n in show_nodes]
        xmin, xmax = min(xs) - margin, max(xs) + margin
        ymin, ymax = min(ys) - margin, max(ys) + margin
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

        cmap = cm.get_cmap("tab20")
        colors = {
            node: cmap(i % 20) for i, node in enumerate(show_nodes)
        }
        for node in show_nodes:
            x, y = self.coords[node]
            ax.scatter(x, y, color=colors[node], zorder=3)
            ax.text(
                x,
                y,
                str(node),
                color="black",
                ha="right",
                va="bottom",
            )

        for es in self.edge_sets:
            for u, v in es.edges:
                if u in show_nodes and v in show_nodes:
                    start = self.coords[u]
                    end = self.coords[v]
                    arrow = FancyArrowPatch(
                        posA=start,
                        posB=end,
                        arrowstyle="->",
                        color="grey",
                        mutation_scale=15,
                        zorder=2,
                    )
                    ax.add_patch(arrow)

        if path is not None:
            plt.savefig(path)
        else:
            plt.show()
