# Automated Syndrome Measurement Circuit Compiler

from datetime import datetime

from loguru import logger
from qldpc import codes
from sympy import symbols

from neat.grid import Bounds, NoStrictCrossing
from neat.grid.atom_grid import AtomVisitationModel

if __name__ == "__main__":
    # qecc = hgp_code
    logger.remove()
    logger.add(sink=f"logs/{datetime.now()}.log", level="INFO")

    x, y = symbols("x y")
    l, m = 3, 3
    poly_a = x + 1 + y**2
    poly_b = y + 1 + x**2
    qecc = codes.BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)

    timeout = 3600 * 4  # seconds
    model = AtomVisitationModel(
        qecc.matrix_x,
        qecc.matrix_z,
        Bounds(7, 7),
        NoStrictCrossing,
        symmetry_level=1,
    )

    model.find_min_depth(max_attempts=40, max_seconds=timeout)
