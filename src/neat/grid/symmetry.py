from typing import List, Tuple

from ortools.sat.python import cp_model

from .geometry import Bounds

MATS = {
    # "R0":    ( 1,  0,  0,  1),
    "R90": (0, -1, 1, 0),
    "R180": (-1, 0, 0, -1),
    "R270": (0, 1, -1, 0),
    "RefX": (
        1,
        0,
        0,
        -1,
    ),
    # reflect across horizontal axis through center
    "RefY": (
        -1,
        0,
        0,
        1,
    ),
    # reflect across vertical axis through center
    "RefD1": (
        0,
        1,
        1,
        0,
    ),
    # reflect across y=x through center
    "RefD2": (
        0,
        -1,
        -1,
        0,
    ),
    # reflect across y=-x through center
}


def apply_transform_matrix(
    model: cp_model,
    bound: Bounds,
    locs: List[Tuple[cp_model.IntVar, cp_model.IntVar]],
    M: Tuple[int, int, int, int],
    name: str,
):
    """
    Apply p' = c + M (p - c) around center c = (CX2/2, CY2/2) in doubled coords.
    pairs2: list of (X,Y) IntVars, X=2x, Y=2y
    CX2, CY2: ints (xmin + xmax), (ymin + ymax)
    M: (a,b,c,d) with entries in {-1,0,1}
    """
    # doubled center constants (always integers)
    double_cx = bound.xmin + bound.xmax  # = 2*cx
    double_cy = bound.ymin + bound.ymax  # = 2*cy
    a, b, c, d = M
    out = []
    for i, (x, y) in enumerate(locs):
        x_prime = model.NewIntVar(
            bound.xmin,
            bound.xmax,
            f"{name}_X_{i}",
        )
        y_prime = model.NewIntVar(
            bound.ymin,
            bound.ymax,
            f"{name}_Y_{i}",
        )
        # (2X' - CX2) = a*(2*X - CX2) + b*(2*Y - CY2)
        model.Add(
            2 * x_prime
            == 2 * a * x
            + 2 * b * y
            + double_cx
            - a * double_cx
            - b * double_cy
        )
        # (2Y' - CY2) = c*(2*X - CX2) + d*(2*Y - CY2)
        model.Add(
            2 * y_prime
            == 2 * c * x
            + 2 * d * y
            + double_cy
            - c * double_cx
            - d * double_cy
        )
        out.append((x_prime, y_prime))
    return out
