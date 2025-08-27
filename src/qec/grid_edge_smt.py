from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import z3

Node = int

# -------------------------- Predicates (Strategy) --------------------------

Num = Union[int, z3.ArithRef]
DirectedEdge = Tuple[Node, Node]  # directed edge connected two nodes


@dataclass()
class DirectedLine:
    """
    A directed line segment from (x_start, y_start) -> (x_end, y_end).
    Fields can be Python ints or z3 Int/Arith expressions.
    """

    x_start: Num
    x_end: Num
    y_start: Num
    y_end: Num

    @property
    def dx(self):
        return self.x_end - self.x_start

    @property
    def dy(self):
        return self.y_end - self.y_start


class EdgePairPredicate(ABC):
    """
    Strategy interface: given two DIRECTED edges e1 and e2,
    return a z3 BoolRef constraint over their endpoint coordinates.
    """

    @abstractmethod
    def to_z3(self, e1: DirectedLine, e2: DirectedLine) -> z3.BoolRef: ...


class ParallelAnyDir(EdgePairPredicate):
    """Edges are parallel (same or opposite direction)."""

    def to_z3(self, e1: DirectedLine, e2: DirectedLine) -> z3.BoolRef:
        dux, duy = e1.dx, e1.dy
        dvx, dvy = e2.dx, e2.dy
        cross = dux * dvy - duy * dvx
        nz1 = z3.Or(dux != 0, duy != 0)
        nz2 = z3.Or(dvx != 0, dvy != 0)
        return z3.And(cross == 0, nz1, nz2)


class ParallelSameDir(EdgePairPredicate):
    """Edges are parallel and oriented in the same direction (dot > 0)."""

    def to_z3(self, e1: DirectedLine, e2: DirectedLine) -> z3.BoolRef:
        dux, duy = e1.dx, e1.dy
        dvx, dvy = e2.dx, e2.dy
        cross = dux * dvy - duy * dvx
        dot = dux * dvx + duy * dvy
        nz1 = z3.Or(dux != 0, duy != 0)
        nz2 = z3.Or(dvx != 0, dvy != 0)
        return z3.And(cross == 0, dot > 0, nz1, nz2)


class NoStrictCrossing(EdgePairPredicate):
    """
    Forbid strict crossing by requiring the endpoint order along each axis
    to be the same (both increasing, both decreasing, or both equal).
    """

    @staticmethod
    def _same_order(a_start, a_end, b_start, b_end):
        d1, d2 = a_start - a_end, b_start - b_end
        # allowed iff both <, both >, or both == (no tie on only one axis)
        return z3.Or(
            z3.And(d1 < 0, d2 < 0),
            z3.And(d1 > 0, d2 > 0),
            z3.And(d1 == 0, d2 == 0),
        )

    def to_z3(self, e1: DirectedLine, e2: DirectedLine) -> z3.BoolRef:
        return z3.And(
            self._same_order(e1.x_start, e1.x_end, e2.x_start, e2.x_end),
            self._same_order(e1.y_start, e1.y_end, e2.y_start, e2.y_end),
        )


# -------------------------- Configuration & DTOs --------------------------


@dataclass()
class Bounds:
    xmax: int
    ymax: int
    xmin: int = field(default=0)
    ymin: int = field(default=0)

    def inc(self):
        self.xmax += 1
        self.ymax += 1

    def dec(self):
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

    def size(self):
        return (self.xmax - self.xmin) * (self.ymax - self.ymin)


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


@dataclass()
class EdgeSet:
    name: Union[str, int]
    edges: Sequence[DirectedEdge]

    def __post_init__(self):
        assert len(self.edges) == len(set(self.edges))


class GridEdgeSMT:
    """
    SMT model for nodes on an integer grid with directed edges partitioned into sets.
    Collapsible groups: nodes within the same group MAY coincide;
    across groups MUST differ.
    A single universal EdgePairPredicate is applied to all edge pairs within each set.
    """

    def __init__(
        self,
        n_nodes: int,
        edge_sets: Sequence[EdgeSet],
        predicate: EdgePairPredicate,
        collapsible_groups: Optional[Sequence[Sequence[int]]] = None,
        config: Optional[ModelConfig] = None,
    ) -> None:
        self.nodes_num = n_nodes
        self.edge_sets = edge_sets
        self.predicate = predicate
        self.groups = self._validate_and_freeze_groups(collapsible_groups or [])
        self.cfg = config or ModelConfig()

        self._solution: Optional[GridSolution] = None
        self.last_soultion: Optional[GridSolution] = None

        self.apply_constraints()

    def _quick_check(self) -> bool:
        if self.cfg.bounds:
            collapsibled_list: list[Node] = []
            for group in self.groups:
                collapsibled_list.extend(group)

            assert self.cfg.bounds.size() > self.nodes_num - len(set(collapsibled_list))

        return True

    def apply_constraints(self):
        self._quick_check()

        self.solver = z3.Solver()
        self.X = [z3.Int(f"x_{i}") for i in range(self.nodes_num)]
        self.Y = [z3.Int(f"y_{i}") for i in range(self.nodes_num)]

        self._install_bounds()
        self._install_distinctness()
        self._install_edge_pair_constraints()

    @property
    def soultion(self) -> Optional[GridSolution]:
        return self._solution

    def solve(self, timeout_ms: Optional[int] = None) -> bool:
        """
        Run the solver once. Returns True on SAT and caches a GridSolution.
        On UNSAT/UNKNOWN returns False; for UNKNOWN see `last_unknown_reason`.
        """
        if timeout_ms is not None:
            self.solver.set(timeout=timeout_ms)

        status = self.solver.check()

        if status == z3.sat:
            m = self.solver.model()
            coords = [
                (
                    m.evaluate(self.X[i], model_completion=True).as_long(),
                    m.evaluate(self.Y[i], model_completion=True).as_long(),
                )
                for i in range(self.nodes_num)
            ]
            self._solution = GridSolution(
                coords=coords,
                edge_sets=self.edge_sets,
                collapsible_groups=self.groups,
                config=self.cfg,
            )
            self.last_soultion = self._solution
            return True

        if status == z3.unknown:
            # e.g., timeout or non-linear arithmetic fallback
            try:
                self.last_unknown_reason = self.solver.reason_unknown()
            except Exception:
                self.last_unknown_reason = "unknown"

        self._solution = None
        return False

    def add_symmetry_break(self, pin_node: int, x_val: int = 0, y_val: int = 0) -> None:
        self.solver.add(self.X[pin_node] == x_val, self.Y[pin_node] == y_val)

    def block_current_model(self) -> None:
        """
        Add a blocking clause to enumerate multiple solutions.
        """
        m = self.solver.model()
        equalities = []
        for i in range(self.nodes_num):
            equalities.append(
                z3.And(self.X[i] == m[self.X[i]], self.Y[i] == m[self.Y[i]])
            )
        # Block the entire coordinate assignment
        self.solver.add(z3.Not(z3.And(*equalities)))

    # ----- internals -----

    @staticmethod
    def _validate_and_freeze_groups(
        groups: Sequence[Sequence[int]],
    ) -> Tuple[Tuple[int, ...], ...]:
        seen: Dict[int, int] = {}
        frozen: List[Tuple[int, ...]] = []
        for gid, g in enumerate(groups):
            g_tuple = tuple(sorted(set(g)))
            if not g_tuple:
                continue
            for u in g_tuple:
                if u in seen:
                    raise ValueError(
                        f"Node {u} appears in multiple collapsible groups "
                        f"({seen[u]} and {gid})."
                    )
                seen[u] = gid
            frozen.append(g_tuple)
        return tuple(frozen)

    def _install_bounds(self) -> None:
        if not self.cfg.bounds:
            return
        b = self.cfg.bounds
        for i in range(self.nodes_num):
            self.solver.add(
                self.X[i] >= b.xmin,
                self.X[i] <= b.xmax,
                self.Y[i] >= b.ymin,
                self.Y[i] <= b.ymax,
            )

    def _install_distinctness(self) -> None:
        # Build quick map: node -> group id or -1
        gid = [-1] * self.nodes_num
        for i, g in enumerate(self.groups):
            for u in g:
                gid[u] = i

        for i in range(self.nodes_num):
            for j in range(i + 1, self.nodes_num):
                same_group = gid[i] != -1 and gid[i] == gid[j]
                if not same_group:
                    # Enforce distinct coordinates for nodes across groups / ungrouped
                    self.solver.add(
                        z3.Or(self.X[i] != self.X[j], self.Y[i] != self.Y[j])
                    )
                # else: permissive — may coincide or differ; no constraint

    def _iter_edge_pairs(
        self, edges: Sequence[DirectedEdge]
    ) -> Iterator[Tuple[DirectedEdge, DirectedEdge]]:
        """
        Return directed edge pairs according to unordered/ordered setting.
        Loops (u,u) are optionally filtered at source.
        """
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

    def _is_zero_length(self, u: int, v: int) -> z3.BoolRef:
        return z3.And(self.X[u] == self.X[v], self.Y[u] == self.Y[v])

    def _install_edge_pair_constraints(self) -> None:
        for es in self.edge_sets:
            for (u1, v1), (u2, v2) in self._iter_edge_pairs(es.edges):
                edge1 = DirectedLine(  # u1->v1
                    x_start=self.X[u1],
                    x_end=self.X[v1],
                    y_start=self.Y[u1],
                    y_end=self.Y[v1],
                )
                edge2 = DirectedLine(  # u2->v2
                    x_start=self.X[u2],
                    x_end=self.X[v2],
                    y_start=self.Y[u2],
                    y_end=self.Y[v2],
                )
                pred = self.predicate.to_z3(e1=edge1, e2=edge2)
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
        coords: Iterable[Tuple[Node, Node]],
        edge_sets: Sequence[EdgeSet],
        collapsible_groups: Optional[Sequence[Sequence[Node]]] = None,
        config: Optional[ModelConfig] = None,
    ) -> None:
        self.coords: Tuple[Tuple[Node, Node], ...] = tuple(coords)
        self.n: int = len(self.coords)
        self.edge_sets: Tuple[EdgeSet, ...] = tuple(edge_sets)
        self.groups: Tuple[Tuple[Node, ...], ...] = tuple(
            tuple(sorted(set(g)))
            for g in (collapsible_groups or [])
            if g and len(set(g)) > 0
        )
        self.cfg: ModelConfig = config or ModelConfig()

        # Build node -> group id map (-1 if not in any group)
        gid: Dict[int, int] = {}
        for k, g in enumerate(self.groups):
            for u in g:
                if u in gid:
                    raise ValueError(
                        f"Node {u} appears in multiple collapsible groups."
                    )
                gid[u] = k
        self._gid = gid

    # --- helpers ---

    def _in_bounds(self, x: int, y: int) -> bool:
        if not self.cfg.bounds:
            return True
        b = self.cfg.bounds
        return (b.xmin <= x <= b.xmax) and (b.ymin <= y <= b.ymax)

    def _different_or_same_allowed(self, i: int, j: int) -> bool:
        """Return True iff (i,j) respects the 'distinct
        except within same group' rule."""
        xi, yi = self.coords[i]
        xj, yj = self.coords[j]
        same_group = self._gid.get(i, -1) != -1 and self._gid.get(
            i, -1
        ) == self._gid.get(j, -1)
        if same_group:
            # allowed to coincide OR differ
            return True
        # across groups / ungrouped => must differ
        return (xi != xj) or (yi != yj)

    def _edge_zero_length(self, u: int, v: int) -> bool:
        xu, yu = self.coords[u]
        xv, yv = self.coords[v]
        return (xu == xv) and (yu == yv)

    def _iter_edge_pairs(self, edges: Sequence[Tuple[int, int]]):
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

    # --- public API ---

    def verify(self, predicate) -> bool:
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
        # 1) bounds
        for x, y in self.coords:
            if not self._in_bounds(x, y):
                return False

        # 2) distinctness except within same group
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if not self._different_or_same_allowed(i, j):
                    return False

        # 3) edge-set pairwise predicate
        # Normalize predicate interface
        if hasattr(predicate, "to_z3"):
            # This is likely an EdgePairPredicate; wrap to Python bool using integers
            # NOTE: Here in pure Python verification, we evaluate numerically.
            def _pred(xu, yu, xv, yv, xa, ya, xb, yb):
                # Re-implement the same math as your predicate using Python ints.
                # If you pass a callable instead, that will be used directly.
                return predicate.to_z3(xu, yu, xv, yv, xa, ya, xb, yb)  # type: ignore

            # But the above returns a Z3 BoolRef; for pure Python verification you'd
            # typically pass a plain callable. So prefer passing a callable here.
            pass

        # If user passes a callable, use it directly:
        pred_call = predicate if callable(predicate) else None

        # If predicate is not a plain callable, we can support common built-ins by name.
        if pred_call is None:
            raise TypeError(
                "Please pass a plain Python callable as `predicate` for verification."
            )

        # Evaluate predicate on ints for each required pair
        for es in self.edge_sets:
            edges = list(es.edges)
            for (u1, v1), (u2, v2) in self._iter_edge_pairs(edges):
                # loop / zero-length policy
                if not self.cfg.include_zero_length_edges:
                    if self._edge_zero_length(u1, v1) or self._edge_zero_length(u2, v2):
                        continue
                # Fetch coordinates
                xu, yu = self.coords[u1]
                xv, yv = self.coords[v1]
                xa, ya = self.coords[u2]
                xb, yb = self.coords[v2]
                ok = bool(pred_call(xu, yu, xv, yv, xa, ya, xb, yb))
                if not ok:
                    return False

        return True

    def __str__(self) -> str:
        lines = [f"GridSolution(n={self.n})"]
        for i, (x, y) in enumerate(self.coords):
            lines.append(f"  node {i}: ({x}, {y})")
        return "\n".join(lines)
