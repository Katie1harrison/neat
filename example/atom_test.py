# Automated Syndrome Measurement Circuit Compiler

from datetime import datetime

from loguru import logger
from numpy import count_nonzero
from qldpc import codes
from sympy import symbols

from qec.atom_compiler import AtomVisitationModel
from qec.grid import Bounds, NoStrictCrossing

if __name__ == "__main__":
    # qecc = hgp_code
    logger.remove()
    logger.add(sink=f"logs/{datetime.now()}.log", level="INFO")

    x, y = symbols("x y")
    l, m = 6, 6
    poly_a = x**3 + y + y**2
    poly_b = y**3 + x + x**2
    qecc = codes.BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)

    timeout = 600  # seconds
    m = AtomVisitationModel(
        qecc.matrix_x, qecc.matrix_z, Bounds(10, 10), NoStrictCrossing
    )

    d_min = 1
    d_max = (
        count_nonzero(qecc.matrix_x)
        + count_nonzero(qecc.matrix_z)
        + 1
    )
    while d_min < d_max:
        d_mid = (d_min + d_max) // 2
        res = m.solve(depth_limit=d_mid, max_seconds=timeout)
        if res is not None:
            logger.info(f"Found solution with depth {d_mid}")
            logger.critical(f"Solution: {res}")
            print(res)
            d_max = d_mid
        else:
            logger.info(f"No solution with depth {d_mid}")
            d_min = d_mid + 1
    logger.info(f"Optimal depth: {d_min}")
