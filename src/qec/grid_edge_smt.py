"""SMT utilities for reasoning about directed edges on a grid.

The module exposes a small framework built on top of `z3` for modelling
geometric relationships between directed edges whose endpoints lie on an
integer grid.  The main entry point is :class:`GridEdgeSMT` which installs
constraints such as parallelism and non-crossing onto a solver and can also
verify concrete solutions.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Type, Union

import matplotlib.pyplot as plt
import z3
from loguru import logger
from matplotlib import cm
from matplotlib.patches import FancyArrowPatch

Node = int

# -------------------------- Predicates (Strategy) --------------------------

Num = Union[int, z3.ArithRef]
DirectedEdge = Tuple[Node, Node]  # directed edge connected two nodes


@dataclass(frozen=True)
class DirectedLine:
    """
    A directed line segment from (x_start, y_start) -> (x_end, y_end).
    Fields can be Python ints or z3 Int/Arith expressions.
    """

    x_start: Num
    x_end: Num
    y_start: Num
    y_end: Num
    is_int: bool = field(init=False)

    def __post_init__(self) -> None:
        """Validate that all coordinates share the same numeric type."""

        # Collect all fields
        values = [self.x_start, self.x_end, self.y_start, self.y_end]
        # Determine type categories
        is_ints = all(isinstance(v, int) for v in values)
        is_z3 = all(isinstance(v, z3.ArithRef) for v in values)
        if not (is_ints or is_z3):
            raise TypeError(
                f"All DirectedLine fields must be the same type "
                f"(int or z3.ArithRef). Got: {[type(v).__name__ for v in values]}"
            )
        object.__setattr__(self, "is_int", is_ints)

    @cached_property
    def dx(self) -> Num:
        """
        x distance
        """
        return self.x_end - self.x_start

    @cached_property
    def dy(self) -> Num:
        """
        y distance
        """
        return self.y_end - self.y_start

    @classmethod
    def from_nodes(cls, start: Tuple[Num, Num], end: Tuple[Num, Num]):
        """
        create cls form start node and end node,
        where the order of node coords should be (x, y)
        """
        return cls(x_start=start[0], x_end=end[0], y_start=start[1], y_end=end[1])


class EdgePairPredicate(ABC):
    """
    Strategy interface: given two DIRECTED edges self.e1 and self.e2,
    return either a fast Python bool (if all-int), or a z3 BoolRef (if any symbolic).
    """

    def __init__(self, edge1: DirectedLine, edge2: DirectedLine):
        assert (
            edge1.is_int == edge2.is_int
        ), "edeg1 and edge2 should have same type of Num."

        self.edge1 = edge1
        self.edge2 = edge2

    @abstractmethod
    def to_z3(self) -> z3.BoolRef:
        """Return a symbolic constraint encoding the predicate."""

    @abstractmethod
    def to_bool(self) -> bool:
        """Evaluate the predicate on purely concrete integer coordinates."""

    # t0_bool function should folloow same logic in to_z3, in order to keep consistent.

    def check(self) -> Union[bool, z3.BoolRef]:
        """
        Dispatcher:
        - if both lines are concrete (ints), return fast bool
        - otherwise, return a z3 BoolRef constraint
        """
        if self.edge1.is_int != self.edge2.is_int:
            raise TypeError("edge 1 and edge 2 should have same type to describe node")
        if self.edge1.is_int and self.edge2.is_int:
            return self.to_bool()
        return self.to_z3()


class ParallelAnyDir(EdgePairPredicate):
    """Edges are parallel (same or opposite direction)."""

    def to_z3(self) -> z3.BoolRef:
        dux, duy = self.edge1.dx, self.edge1.dy
        dvx, dvy = self.edge2.dx, self.edge2.dy
        cross = dux * dvy - duy * dvx
        nz1 = z3.Or(dux != 0, duy != 0)
        nz2 = z3.Or(dvx != 0, dvy != 0)
        return z3.And(cross == 0, nz1, nz2)

    def to_bool(self) -> bool:
        dux, duy = self.edge1.dx, self.edge1.dy
        dvx, dvy = self.edge2.dx, self.edge2.dy
        cross = dux * dvy - duy * dvx
        nz1 = (dux != 0) or (duy != 0)
        nz2 = (dvx != 0) or (dvy != 0)
        return (cross == 0) and nz1 and nz2


class ParallelSameDir(EdgePairPredicate):
    """Edges are parallel and oriented in the same direction (dot > 0)."""

    def to_z3(self) -> z3.BoolRef:
        dux, duy = self.edge1.dx, self.edge1.dy
        dvx, dvy = self.edge2.dx, self.edge2.dy
        cross = dux * dvy - duy * dvx
        dot = dux * dvx + duy * dvy
        nz1 = z3.Or(dux != 0, duy != 0)
        nz2 = z3.Or(dvx != 0, dvy != 0)
        return z3.And(cross == 0, dot > 0, nz1, nz2)

    def to_bool(self) -> bool:
        dux, duy = self.edge1.dx, self.edge1.dy
        dvx, dvy = self.edge2.dx, self.edge2.dy
        cross = dux * dvy - duy * dvx
        dot = dux * dvx + duy * dvy
        nz1 = (dux != 0) or (duy != 0)
        nz2 = (dvx != 0) or (dvy != 0)
        return (cross == 0) and (dot > 0) and nz1 and nz2


class NoStrictCrossing(EdgePairPredicate):
    """
    Forbid strict crossing by requiring the endpoint order along each axis
    to be the same (both increasing, both decreasing, or both equal).
    """

    def to_z3(self) -> z3.BoolRef:
        a0, a1, a2, a3 = (
            self.edge1.x_start,
            self.edge1.x_end,
            self.edge1.y_start,
            self.edge1.y_end,
        )
        b0, b1, b2, b3 = (
            self.edge2.x_start,
            self.edge2.x_end,
            self.edge2.y_start,
            self.edge2.y_end,
        )

        return z3.And(
            z3.Not(z3.And(a0 == b0, a1 != b1)),
            z3.Not(z3.And(a1 == b1, a0 != b0)),
            z3.Not(z3.And(a0 < b0, a1 >= b1)),
            z3.Not(z3.And(a0 > b0, a1 <= b1)),
            z3.Not(z3.And(a2 == b2, a3 != b3)),
            z3.Not(z3.And(a3 == b3, a2 != b2)),
            z3.Not(z3.And(a2 < b2, a3 >= b3)),
            z3.Not(z3.And(a2 > b2, a3 <= b3)),
        )

    def to_bool(self) -> bool:
        if (
            self.edge1.x_start == self.edge2.x_start
            and self.edge1.x_end != self.edge2.x_end
        ):
            return False
        if (
            self.edge1.x_end == self.edge2.x_end
            and self.edge1.x_start != self.edge2.x_start
        ):
            return False
        if (
            self.edge1.x_start < self.edge2.x_start
            and self.edge1.x_end >= self.edge2.x_end
        ):
            return False
        if (
            self.edge1.x_start > self.edge2.x_start
            and self.edge1.x_end <= self.edge2.x_end
        ):
            return False

        if (
            self.edge1.y_start == self.edge2.y_start
            and self.edge1.y_end != self.edge2.y_end
        ):
            return False
        if (
            self.edge1.y_end == self.edge2.y_end
            and self.edge1.y_start != self.edge2.y_start
        ):
            return False
        if (
            self.edge1.y_start < self.edge2.y_start
            and self.edge1.y_end >= self.edge2.y_end
        ):
            return False
        if (
            self.edge1.y_start > self.edge2.y_start
            and self.edge1.y_end <= self.edge2.y_end
        ):
            return False

        return True


# -------------------------- Configuration & DTOs --------------------------


@dataclass()
class Bounds:
    """Inclusive bounds for placing nodes on the grid."""

    xmax: int
    ymax: int
    xmin: int = field(default=0)
    ymin: int = field(default=0)

    def inc(self) -> None:
        """Expand the upper bounds by one in both directions."""
        self.xmax += 1
        self.ymax += 1

    def dec(self) -> None:
        """Shrink the upper bounds by one in both directions.

        Raises:
            ValueError: if the bounds would become invalid (xmax<=xmin or
            ymax<=ymin).
        """

        self.xmax -= 1
        self.ymax -= 1

        if self.xmax <= self.xmin:
            raise ValueError(
                f"xmax should bigger than xmin,"
                f"currently xmax:{self.xmax}, xmin:{self.xmin}"
            )

        if self.ymax <= self.ymin:
            raise ValueError(
                f"ymax should bigger than ymin,"
                f"currently ymax:{self.xmax}, ymin:{self.xmin}"
            )

    def size(self) -> int:
        """Return the total number of integer grid points in the bounds."""
        return (self.xmax - self.xmin) * (self.ymax - self.ymin)

    def copy(self):
        """deep copy to avoid shared state"""
        return deepcopy(self)

    @classmethod
    def from_dict(cls, data) -> "Bounds":
        """
        Create a bounds from a dictionary, filling in defaults
        for missing fields.
        """
        return cls(
            xmin=data.get("xmin", 0),
            xmax=data.get("xmax", 0),
            ymin=data.get("ymin", 0),
            ymax=data.get("ymax", 0),
        )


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
            include_zero_length_edges=data.get("include_zero_length_edges", False),
            unordered_pairs=data.get("unordered_pairs", True),
        )


@dataclass()
class EdgeSet:
    """Named collection of edges that share the same pairwise predicate."""

    name: Union[str, int]
    edges: List[DirectedEdge]

    def __post_init__(self) -> None:
        """Ensure no duplicate edges are present."""
        self._normalize()

        assert len(self.edges) == len(set(self.edges))

    def _normalize(self):
        """Normalize to tuples of Node and drop exact duplicates (order-preserving)."""
        # Ensure we have a concrete list
        if not isinstance(self.edges, list):
            self.edges = list(self.edges)

        normalized: list[DirectedEdge] = []
        seen: set[DirectedEdge] = set()

        for e in self.edges:
            # Accept either a pair-like (u, v) or an object supporting e[0], e[1]
            try:
                u_raw, v_raw = e  # unpack pair
            except Exception as exc:
                raise TypeError(
                    f"Each edge must be a 2-tuple/list like (u, v); got {e!r}"
                ) from exc

            # Wrap into Node if needed
            u = u_raw if isinstance(u_raw, Node) else Node(u_raw)
            v = v_raw if isinstance(v_raw, Node) else Node(v_raw)

            tup = (u, v)  # make hashable
            if tup not in seen:
                seen.add(tup)
                normalized.append(tup)

        self.edges = normalized

    def copy(self):
        """deep copy to avoid shared state"""
        return deepcopy(self)

    @property
    def nodes(self) -> set[Node]:
        """Return all nodes in this edge set."""
        return {node for edge in self.edges for node in edge}

    @property
    def len(self) -> int:
        """return the length of edges"""
        return len(self.edges)


class GridEdgeSMT:
    """SMT model operating on a collection of directed edges.

    Nodes live on integer coordinates.  Edges are partitioned into named sets and
    a single :class:`EdgePairPredicate` instance is applied to every pair of edges
    within a set.  Optionally, nodes can be grouped into ``collapsible_groups``
    allowing members of the same group to coincide while remaining distinct from
    nodes in other groups.
    """  # pylint: disable=too-many-instance-attributes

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
        self.groups = self._validate_and_freeze_groups(collapsible_groups or [])
        self.cfg = config or ModelConfig()

        logger.debug(
            f"Initializing GridEdgeSMT with {len(self.edge_sets)} edge sets "
            f"and {len(self.nodes)} nodes"
        )
        if self.groups:
            logger.debug(f"Collapsible groups: {self.groups}")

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

            # the node num in the grid should bigger
            # than the nodes number in this sat problem
            if self.cfg.bounds.size() <= nodes_num - len(set(collapsible_list)):
                logger.debug(
                    f"Bounds {self.cfg.bounds} too small for {nodes_num} nodes"
                )
                return False

        if self.predicate == NoStrictCrossing:
            for es in self.edge_sets:
                for n, m in es.edges:
                    # in some predicate function, the reverse edge is disallowed,
                    # e.g. NoStrictCrossing
                    if (m, n) in es.edges:
                        logger.debug(
                            f"Edge ({n}, {m}) has illegal reverse "
                            f"({m}, {n}) in set {es.name}"
                        )
                        return False

        return True

    def apply_constraints(self) -> None:
        """Create all solver variables and install global constraints."""
        logger.info(f"begin solve, config:\n{self.cfg}")

        logger.debug(f"Applying constraints for {self.nodes} nodes")
        logger.debug(f"Edge sets: {self.edge_sets}")
        self.solver = z3.Solver()
        self.coords = {
            node: (z3.Int(f"x_{node}"), z3.Int(f"y_{node}")) for node in self.nodes
        }

        self._install_bounds()
        self._install_distinctness()
        self._install_edge_pair_constraints()

    def edge_sets_pop(self):
        """Remove the last edge from the final edge set, dropping empty sets."""

        assert self.edge_sets, "there should some edge sets in this problem"
        assert self.edge_sets[-1].edges, ValueError("a null list")
        removed = self.edge_sets[-1].edges.pop()
        logger.debug(
            f"Removed edge {removed} from edge set '{self.edge_sets[-1].name}'"
        )
        if len(self.edge_sets[-1].edges) == 0:
            logger.debug(
                f"Edge set '{self.edge_sets[-1].name}'"
                f"empty after removal; deleting set"
            )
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

        # 1) pick the largest by number of edges (first max if tie)
        max_len = max(es.len for es in self.edge_sets)
        idx_max = max(i for i, es in enumerate(self.edge_sets) if es.len == max_len)
        target = self.edge_sets[idx_max]
        n = target.len

        if n < 2:
            # cannot split meaningfully
            raise ValueError(
                f"EdgeSet '{target.name}' has fewer than 2 edges (n={n}); cannot split."
            )

        # 2) split edges (preserve order). For odd n, second set gets the extra edge.
        mid = n // 2
        left_edges = target.edges[:mid]
        right_edges = target.edges[mid:]

        # 3) create two new EdgeSets with derived names
        left_name = f"{target.name}+"
        right_name = f"{target.name}-"

        left_set = EdgeSet(name=left_name, edges=deepcopy(left_edges))
        right_set = EdgeSet(name=right_name, edges=deepcopy(right_edges))

        # 4) build new edge_sets list (replace the target with the two new ones)
        new_sets: List[EdgeSet] = deepcopy(self.edge_sets)
        # remove the old one at idx_max and insert the two new
        new_sets.pop(idx_max)
        # keep stable ordering: insert right then left so left ends up before right
        new_sets.insert(idx_max, right_set)
        new_sets.insert(idx_max, left_set)

        return new_sets

    @property
    def solution(self) -> Optional[GridSolution]:
        """Return the most recent :class:`GridSolution`, if any."""
        return self._solution

    def solve(self, timeout_ms: Optional[int] = None) -> bool:
        """
        Run the solver once. Returns True on SAT and caches a GridSolution.
        On UNSAT/UNKNOWN returns False
        """

        if not self._quick_check():
            logger.critical("unSAT problem check by quick check")
            return False

        if timeout_ms is not None:
            logger.debug(f"Setting solver timeout to {timeout_ms} ms")
            self.solver.set(timeout=timeout_ms)

        logger.debug("Invoking solver.check()")
        status = self.solver.check()
        logger.debug(f"Solver finished with status: {status}")

        if status == z3.sat:
            m = self.solver.model()
            coords = {
                node: (
                    m.evaluate(self.coords[node][0], model_completion=True).as_long(),
                    m.evaluate(self.coords[node][1], model_completion=True).as_long(),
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

        if status == z3.unknown:
            # e.g., timeout or non-linear arithmetic fallback
            logger.critical("a timeout solve")
            self._solution = None
            return False

        logger.warning("Solver returned UNSAT")
        self._solution = None
        return False

    def add_symmetry_break(
        self, pin_node: Node, x_val: int = 0, y_val: int = 0
    ) -> None:
        """Pin a given node to a fixed coordinate to break symmetries."""
        if pin_node in self.nodes:
            self.solver.add(
                self.coords[pin_node][0] == x_val, self.coords[pin_node][1] == y_val
            )
            logger.debug(f"Pinned node {pin_node} to ({x_val}, {y_val})")
        else:
            logger.error(f"pin node:{pin_node} is not in nodes:{self.nodes}")

    def block_current_model(self) -> None:
        """
        Add a blocking clause to enumerate multiple solutions.
        """
        m = self.solver.model()
        equalities = []
        for node in self.nodes:
            equalities.append(
                z3.And(
                    self.coords[node][0] == m[self.coords[node][0]],
                    self.coords[node][1] == m[self.coords[node][1]],
                )
            )
        # Block the entire coordinate assignment
        self.solver.add(z3.Not(z3.And(*equalities)))
        logger.debug("Blocked current model to search for a new solution")

    # ----- internals -----
    def _validate_and_freeze_groups(
        self,
        groups: Sequence[Sequence[int]],
    ) -> Sequence[Sequence[int]]:
        seen: Dict[Node, int] = {}
        frozen: List[List[int]] = []
        for gid, g in enumerate(groups):
            sorted_g = sorted(set(g))
            if not sorted_g:
                continue
            for u in sorted_g:
                if u in seen:
                    raise ValueError(
                        f"Node {u} appears in multiple collapsible groups "
                        f"({seen[u]} and {gid})."
                    )
                if u not in self.nodes:
                    self.nodes.append(u)
                    logger.info(
                        f"node {u} is in collapsible groups," f"but not in edge sets"
                    )
                seen[u] = gid
            frozen.append(sorted_g)
        return frozen

    def _install_bounds(self) -> None:
        """Add bounding box constraints for each node coordinate."""

        if not self.cfg.bounds:
            logger.critical("this model is unbound")
            return
        b = self.cfg.bounds
        logger.debug(f"Applying bounds {b}")
        for node in self.nodes:
            logger.debug(f"Adding bounds for node {node}")
            self.solver.add(
                self.coords[node][0] >= b.xmin,
                self.coords[node][0] < b.xmax,
                self.coords[node][1] >= b.ymin,
                self.coords[node][1] < b.ymax,
            )

    def _install_distinctness(self) -> None:
        """Ensure nodes from different groups occupy distinct coordinates."""

        logger.debug(
            f"Installing distinctness constraints across {len(self.nodes)} nodes"
        )
        # Build quick map: node -> group id or -1
        gid = {node: -1 for node in self.nodes}
        for i, group in enumerate(self.groups):
            for node in group:
                gid[node] = i
        logger.debug(f"Group mapping: {gid}")

        for i, node_i in enumerate(self.nodes):
            for node_j in self.nodes[i + 1 :]:
                same_group = gid[node_i] != -1 and gid[node_i] == gid[node_j]
                if not same_group:
                    logger.debug(
                        f"Adding distinctness constraint between {node_i} and {node_j}"
                    )
                    # Enforce distinct coordinates for nodes across groups / ungrouped
                    self.solver.add(
                        z3.Or(
                            self.coords[node_i][0] != self.coords[node_j][0],
                            self.coords[node_i][1] != self.coords[node_j][1],
                        )
                    )
                # else: permissive — may coincide or differ; no constraint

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

    def _is_zero_length(self, u: Node, v: Node) -> z3.BoolRef:
        """Return a constraint enforcing zero-length for edge ``(u, v)``."""

        return z3.And(
            self.coords[u][0] == self.coords[v][0],
            self.coords[u][1] == self.coords[v][1],
        )

    def _install_edge_pair_constraints(self) -> None:
        """Apply pairwise predicates to all edges within each set."""

        logger.debug("Installing edge pair constraints")
        for es in self.edge_sets:
            logger.debug(f"Processing edge set {es.name} with {len(es.edges)} edges")
            for (u1, v1), (u2, v2) in self._iter_edge_pairs(es.edges):
                edge1 = DirectedLine.from_nodes(
                    start=self.coords[u1], end=self.coords[v1]
                )  # u1->v1
                edge2 = DirectedLine.from_nodes(
                    start=self.coords[u2], end=self.coords[v2]
                )  # u2->v2
                pred = self.predicate(edge1=edge1, edge2=edge2).check()
                if self.cfg.include_zero_length_edges:
                    # Always enforce predicate (even if an edge collapses to a point)
                    self.solver.add(pred)
                else:
                    # Gate out pairs involving a zero-length edge
                    self.solver.add(
                        z3.Implies(
                            z3.And(
                                z3.Not(self._is_zero_length(u1, v1)),
                                z3.Not(self._is_zero_length(u2, v2)),
                            ),
                            pred,
                        )
                    )


class GridSolution:
    """
    Result of a successful SMT solve: mapping of node -> (x,y) coordinates,
    plus the minimal context needed to self-verify.
    """

    def __init__(
        self,
        coords: map[Node, Tuple[int, int]],
        edge_sets: Sequence[EdgeSet],
        collapsible_groups: Optional[Sequence[Sequence[Node]]] = None,
        config: Optional[ModelConfig] = None,
    ) -> None:
        self.coords: map[Node, Tuple[int, int]] = coords
        self.nodes = list(self.coords.keys())

        self.nodes_num: int = len(self.coords.keys())
        self.edge_sets: list[EdgeSet] = list(edge_sets)
        self.groups: list[list[Node]] = list(
            list(sorted(set(g)))
            for g in (collapsible_groups or [])
            if g and len(set(g)) > 0
        )
        self.cfg: ModelConfig = config or ModelConfig()

        if not self.cfg.bounds:
            labels = [pos[0] for pos in self.coords.values()]
            labels.extend([pos[1] for pos in self.coords.values()])
            xy_min = min(labels)
            xy_max = max(labels)
            self.cfg.bounds = Bounds(
                xmax=xy_max + 1, ymax=xy_max + 1, xmin=xy_min, ymin=xy_min
            )

        # Build node -> group id map (-1 if not in any group)
        gid: Dict[Node, int] = {}
        for i, group in enumerate(self.groups):
            for node in group:
                if node in gid:
                    raise ValueError(
                        f"Node {node} appears in multiple collapsible groups."
                    )
                logger.debug(f"{node} have id:{i}")
                gid[node] = i
        for node in self.nodes:
            if not gid.get(node) and gid.get(node) != 0:
                gid[node] = -1

        self._gid = gid

        logger.debug(f"Group mapping: {self._gid}")

    def to_json(self, path: Union[str, Path]) -> None:
        """Export this solution to a JSON file."""
        data: dict[str, Any] = {
            "coords": {str(node): list(pos) for node, pos in self.coords.items()},
            "edge_sets": [
                {
                    "name": str(es.name),
                    "edges": list[es],
                }
                for es in self.edge_sets
            ],
            "collapsible_groups": [[node for node in group] for group in self.groups],
            "config": asdict(self.cfg) if self.cfg else None,
        }

        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "GridSolution":
        """Load a solution from a JSON file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))

        coords = {Node(node): tuple(pos) for node, pos in raw["coords"].items()}

        edge_sets = [
            EdgeSet(
                name=es["name"],
                edges=[(Node(u), Node(v)) for u, v in es.get("edges")],
            )
            for es in raw["edge_sets"]
        ]

        groups = [[Node(u) for u in group] for group in raw["collapsible_groups"]]

        config = (
            ModelConfig.from_dict(raw["config"]) if raw["config"] else ModelConfig()
        )

        return cls(coords, edge_sets, collapsible_groups=groups, config=config)

    # --- helpers ---

    def _in_bounds(self, x: int, y: int) -> bool:
        if not self.cfg.bounds:
            return True
        b = self.cfg.bounds
        return (b.xmin <= x < b.xmax) and (b.ymin <= y < b.ymax)

    def _different_or_same_allowed(self, node1: Node, node2: Node) -> bool:
        """Return True iff (i,j) respects the 'distinct
        except within same group' rule."""
        xi, yi = self.coords[node1]
        xj, yj = self.coords[node2]
        same_group = self._gid.get(node1) != -1 and (
            self._gid.get(node1) == self._gid.get(node2)
        )
        if same_group:
            # allowed to coincide OR differ
            return True
        # across groups / ungrouped => must differ
        return (xi != xj) or (yi != yj)

    def _edge_zero_length(self, u: int, v: int) -> bool:
        xu, yu = self.coords[u]
        xv, yv = self.coords[v]
        return (xu == xv) and (yu == yv)

    def _iter_edge_pairs(self, edges: Sequence[Tuple[Node, Node]]):
        """Yield directed edge pairs per config (unordered vs ordered),
        filtering explicit loops if requested."""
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

    def _verify_edge(self, edges: Sequence[Tuple[Node, Node]]) -> bool:
        for u, v in edges:
            if (u not in self.nodes) or (v not in self.nodes):
                return False
        return True

    # --- public API ---

    def verify(self, predicate: Type[EdgePairPredicate]) -> bool:
        """
        Verify that all constraints are satisfied:
          - bounds (if provided),
          - 'distinct except within same collapsible group',
          - universal pairwise predicate within each edge set,
            applied even when pairs share endpoints or coincide geometrically,
            with loop/zero-length handling following config.
        `predicate` can be an EdgePairPredicate instance or a callable
        with signature (xu,yu,xv,yv, xa,ya,xb,yb) -> bool.
        """
        logger.info(f"Verifying solution for {self.nodes_num} nodes")
        logger.debug(f"Using configuration: {self.cfg}")
        logger.debug(f"nodes group: {self.groups}")
        logger.debug(f"nodes group id: {self._gid}")
        # 1) bounds
        for node, (x, y) in self.coords.items():
            if not self._in_bounds(x, y):
                logger.error(f"node {node} out of bound, here it is in {(x, y)}")
                return False

        # 2) distinctness except within same group
        for i, node_i in enumerate(self.nodes[:-1]):
            for node_j in self.nodes[i + 1 :]:
                if not self._different_or_same_allowed(node_i, node_j):
                    logger.error(f"{node_i} and {node_j} wrong")
                    logger.error(
                        f"{node_i} is in group {self._gid[node_i]}, "
                        f"while {node_j} is in group {self._gid[node_j]}"
                    )
                    return False

        # 3) edge-set pairwise predicate
        # Evaluate predicate on ints for each required pair
        for es in self.edge_sets:
            logger.debug(f"Verifying edge set {es.name} with {len(es.edges)} edges")
            if not self._verify_edge(es.edges):
                logger.error(f"Edge set {es.name} contains unknown nodes")
                return False

            for (u1, v1), (u2, v2) in self._iter_edge_pairs(es.edges):
                logger.info(f"test {(u1, v1)} and {(u2, v2)}")
                # loop / zero-length policy
                if not self.cfg.include_zero_length_edges:
                    if self._edge_zero_length(u1, v1) or self._edge_zero_length(u2, v2):
                        continue
                # Fetch coordinates
                e1 = DirectedLine.from_nodes(start=self.coords[u1], end=self.coords[v1])
                e2 = DirectedLine.from_nodes(start=self.coords[u2], end=self.coords[v2])

                if not predicate(e1, e2).check():
                    logger.error(f"{e1} and {e2} wrong")
                    return False
        logger.info(
            f"all constraints have been verified under {len(self.edge_sets)} layers"
        )
        return True

    def __str__(self) -> str:
        lines = [f"GridSolution(n={self.nodes_num})"]
        for node, (x, y) in self.coords.items():
            lines.append(f"  node {node}: ({x}, {y})")
        return "\n".join(lines)

    def visualize_static(
        self, path: Union[Path, str] = None, show_nodes: list[Node] = None
    ) -> None:
        """Visualize node coordinates and optionally edges."""
        if not show_nodes:
            show_nodes = self.nodes
        _, ax = plt.subplots()

        margin = 0.5
        # Compute bounds with margin
        ax.set_xlim(self.cfg.bounds.xmin - margin, self.cfg.bounds.xmax + margin)
        ax.set_ylim(self.cfg.bounds.ymin - margin, self.cfg.bounds.ymax + margin)

        # colors
        special_fill = "#76a9c0"  # light blue
        special_edge = "#02537B"  # navy
        normal_fill = "#fb8500"  # strong orange
        normal_edge = "#AB3434"  # dark red-brown

        draw_group = set()
        # Draw nodes
        for node, (x, y) in self.coords.items():
            if self._gid[node] != -1:
                ax.scatter(
                    x, y, c=special_fill, s=100, zorder=2, edgecolor=special_edge
                )
                draw_group.add(self._gid[node])
            else:
                ax.scatter(x, y, c=normal_fill, s=100, zorder=2, edgecolors=normal_edge)

            if node in show_nodes:
                ax.text(x + 0.1, y + 0.1, str(node), ha="left", va="bottom", fontsize=9)

        # ax.set_aspect("equal", adjustable="box")
        ax.set_title("GridSolution Visualization")

        if path:
            plt.savefig(path)
        return ax, plt

    def visualize_move(self, folder_path: Path) -> None:
        """
        Visualize movements for each edge set and save as separate figures.
        """
        # make sure output folder exists
        folder_path.mkdir(parents=True, exist_ok=True)

        for i, edge_set in enumerate(self.edge_sets):
            ax, plt = self.visualize_static(show_nodes=edge_set.nodes)

            # draw edges
            for idx, (u, v) in enumerate(edge_set.edges):
                x1, y1 = self.coords[u]
                x2, y2 = self.coords[v]
                arrow = FancyArrowPatch(
                    (x1, y1),
                    (x2, y2),
                    arrowstyle="-|>",
                    # color= "#008000",
                    color=cm.get_cmap("tab10")(idx % 10),
                    linewidth=1.2,
                    alpha=0.7,
                    mutation_scale=12,  # arrow head size
                )
                ax.add_patch(arrow)

            ax.set_title(f"GridSolution Visualization of {edge_set.name}")
            # save figure
            save_path = folder_path / f"move_{i}.png"
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close()
