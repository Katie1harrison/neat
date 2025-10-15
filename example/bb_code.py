# Automated Syndrome Measurement Circuit Compiler

from datetime import datetime

from loguru import logger
from qldpc import codes
from sympy import symbols

from qec.grid import Bounds, NoStrictCrossing
from qec.grid.atom_grid import AtomVisitationModel
from qec.scheduler import VisitationResult, naive_schedule

if __name__ == "__main__":
    # qecc = hgp_code
    logger.remove()

    x, y = symbols("x y")
    l, m = 3, 3
    poly_a = x + 1 + y**2
    poly_b = y + 1 + x**2
    qecc = codes.BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)

    logger.add(
        sink=f"logs/{qecc.name}_{datetime.now()}.log", level="INFO"
    )
    model = AtomVisitationModel(
        qecc.matrix_x,
        qecc.matrix_z,
        Bounds(7, 7),
        NoStrictCrossing,
        symmetry_level=1,
    )

    x_orders = naive_schedule(qecc.matrix_x)
    z_orders = naive_schedule(qecc.matrix_z)

    visit = VisitationResult(
        x_check_orders=x_orders,
        z_check_orders=z_orders.after(x_orders),
    )
    print(visit)

    optimial_depth = 100
    for window in range(visit.depth):
        res = model.try_order_solve(
            order_res=visit,
            max_seconds=60,
            window=window,
            max_attempt=50,
        )
        if res:
            d = len(res[1].light)
            logger.info(f"res: {res}, depth: {d}")
            if optimial_depth > d:
                optimial_depth = d

    logger.info(f"optimial depth: {d} ")
