"""
the geometry related class
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property
from math import sqrt
from typing import List, Tuple, Union

from ortools.sat.python import cp_model

Node = int
Num = Union[int, cp_model.IntVar]
DirectedEdge = Tuple[Node, Node]


@dataclass(frozen=True)
class DirectedLine:
    """A directed line segment from ``(x_start, y_start)`` to ``(x_end, y_end)``.

    Coordinates may be plain ``int`` values or symbolic OR-Tools ``IntVar``
    expressions, but all four coordinates must share the same type.
    """

    x_start: Num
    x_end: Num
    y_start: Num
    y_end: Num
    is_int: bool = field(init=False)

    def __post_init__(
        self,
    ) -> None:  # pragma: no cover - simple validation
        values = [self.x_start, self.x_end, self.y_start, self.y_end]
        is_ints = all(isinstance(v, int) for v in values)
        is_cp = all(isinstance(v, cp_model.IntVar) for v in values)
        if not (is_ints or is_cp):
            raise TypeError(
                "All DirectedLine fields must be the same type (int or IntVar)."
            )
        object.__setattr__(self, "is_int", is_ints)

    @cached_property
    def dx(self) -> Num:
        """Return the x displacement."""

        return self.x_end - self.x_start

    @cached_property
    def dy(self) -> Num:
        """Return the y displacement."""

        return self.y_end - self.y_start

    @classmethod
    def from_nodes(
        cls, start: Tuple[Num, Num], end: Tuple[Num, Num]
    ) -> "DirectedLine":
        """Construct a line from start/end nodes in ``(x, y)`` order."""

        return cls(
            x_start=start[0],
            x_end=end[0],
            y_start=start[1],
            y_end=end[1],
        )

    def distance(self) -> float:
        if not self.is_int:
            raise TypeError(
                "unsupported distance func for IntVar coordinates"
            )

        return sqrt(self.dx**2 + self.dy**2)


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

    @property
    def row_width(self):
        """return the grid's row width"""

        return self.xmax - self.xmin + 1

    @property
    def col_height(self):
        """return the grid's col height"""
        return self.ymax - self.ymin + 1

    @property
    def size(self) -> int:
        """Return the total number of integer grid points in the bounds."""
        return self.col_height * self.row_width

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

    def encoder_idx(
        self,
        model: cp_model.CpModel,
        x: cp_model.IntVar,
        y: cp_model.IntVar,
    ) -> cp_model.IntVar:
        """Return the 1D index of the grid point at (x, y)."""
        idx = model.NewIntVar(0, self.size - 1, f"idx_{x}_{y}")
        model.Add(idx == y * self.row_width + x)

        return idx

    def if_bound(self, x: int, y: int) -> bool:

        return (x >= self.xmin and x <= self.xmax) and (
            y >= self.ymin and y <= self.ymax
        )

    def distance(
        self,
        model: cp_model.CpModel,
        point1: Tuple[cp_model.IntVar, cp_model.IntVar],
        point2: Tuple[cp_model.IntVar, cp_model.IntVar],
    ) -> cp_model.IntVar:
        """Return the distance between two points."""
        dx = model.NewIntVar(-self.row_width, self.row_width, "dx")
        dy = model.NewIntVar(-self.col_height, self.col_height, "dy")
        ax = model.NewIntVar(0, self.row_width, "ax")
        ay = model.NewIntVar(0, self.col_height, "ay")
        dist = model.NewIntVar(
            0, self.row_width + self.col_height, "dist"
        )

        # build |xi - xj| + |yi - yj| ≤ D
        model.Add(dx == point1[0] - point2[0])
        model.Add(dy == point1[1] - point2[1])
        model.AddAbsEquality(ax, dx)
        model.AddAbsEquality(ay, dy)
        model.Add(dist == ax + ay)

        return dist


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
