# Automated Syndrome Measurement Circuit Compiler

from datetime import datetime

from loguru import logger
from qldpc import codes

from qec.atom_compiler import AtomVisitationModel
from qec.grid import Bounds, NoStrictCrossing

if __name__ == "__main__":
    # qecc = hgp_code
    logger.remove()
    logger.add(sink=f"logs/{datetime.now()}.log", level="DEBUG")

    qecc = codes.SurfaceCode(3, 3)

    m = AtomVisitationModel(
        qecc.matrix_x, qecc.matrix_z, Bounds(5, 5), NoStrictCrossing
    )

    timeout = 7200
    d = 10
    res = m.solve(d, timeout)
    while not res:
        print(f"unsat for d={d}")
        logger.info(f"unsat for d={d}")
        d = d + 1
        res = m.solve(d, timeout)
