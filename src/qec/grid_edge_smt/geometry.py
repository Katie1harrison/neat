from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Tuple, Union

import z3

Node = int
Num = Union[int, z3.ArithRef]
DirectedEdge = Tuple[Node, Node]


@dataclass(frozen=True)
class DirectedLine:
    """A directed line segment from ``(x_start, y_start)`` to ``(x_end, y_end)``.

    Coordinates may be plain ``int`` values or symbolic ``z3`` expressions, but
    all four coordinates must share the same type.
    """

    x_start: Num
    x_end: Num
    y_start: Num
    y_end: Num
    is_int: bool = field(init=False)

    def __post_init__(self) -> None:  # pragma: no cover - simple validation
        values = [self.x_start, self.x_end, self.y_start, self.y_end]
        is_ints = all(isinstance(v, int) for v in values)
        is_z3 = all(isinstance(v, z3.ArithRef) for v in values)
        if not (is_ints or is_z3):
            raise TypeError(
                "All DirectedLine fields must be the same type (int or z3.ArithRef)."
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
    def from_nodes(cls, start: Tuple[Num, Num], end: Tuple[Num, Num]) -> "DirectedLine":
        """Construct a line from start/end nodes in ``(x, y)`` order."""

        return cls(x_start=start[0], x_end=end[0], y_start=start[1], y_end=end[1])
