# Automated Syndrome Measurement Circuit Compiler

from datetime import datetime

from loguru import logger
from qldpc import codes
from sympy import symbols
from qec.atom_compiler import AtomVisitationModel
from qec.grid import Bounds, NoStrictCrossing

if __name__ == "__main__":
    # qecc = hgp_code
    logger.remove()
    logger.add(sink=f"logs/{datetime.now()}.log", level="INFO")

    # qecc = codes.SurfaceCode(3, 3)

    x, y = symbols("x y")
    poly_a = x + 1 + y**2
    poly_b = y + 1 + x**2
    l, m = 3, 3
    qecc = codes.BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)
    m = AtomVisitationModel(
        qecc.matrix_x, qecc.matrix_z, Bounds(10, 10), NoStrictCrossing
    )

    timeout = 300  # seconds
    
    d_min = 6
    d_max = 360
    while d_min < d_max:
        d_mid = (d_min + d_max) // 2
        res = m.solve(depth_limit=d_mid, max_seconds=timeout)
        if res is not None:
            logger.info(f"Found solution with depth {d_mid}")
            print(res)
            d_max = d_mid
        else:
            logger.info(f"No solution with depth {d_mid}")
            d_min = d_mid + 1
    logger.info(f"Optimal depth: {d_min}")
            