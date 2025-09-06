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

    res = m.solve(4, 10)
    if res:
        print(res)
