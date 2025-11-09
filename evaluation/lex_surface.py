# Automated Syndrome Measurement Circuit Compiler

import csv
import time
from datetime import datetime
from pathlib import Path

from loguru import logger
from qldpc import codes

from neat.grid import Bounds, NoStrictCrossing, ParallelSameDir
from neat.grid.atom_grid import AtomVisitationModel


def run_one(
    d: int, level: int, timeout: int, predicate
) -> tuple[int, int, int, float, str]:
    """Run one experiment and return a CSV row tuple."""
    qecc = codes.SurfaceCode(d, d)
    model = AtomVisitationModel(
        qecc.matrix_x,
        qecc.matrix_z,
        Bounds(d + 2, d + 2),
        predicate,
        symmetry_level=level,
    )
    t0 = time.time()
    res = model.solve(depth_limit=4, max_seconds=timeout)
    dt = time.time() - t0
    return (d, level, int(bool(res)), round(dt, 3))


if __name__ == "__main__":
    # --- config ---
    DS = [3, 5, 7, 9, 11, 13, 15, 17, 21]
    LEVELS = [0, 1, 2]
    TIMEOUT = 3600 * 2  # seconds
    RESULT_FILE = Path("results.csv")
    LOG_DIR = Path("logs")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    # --------------

    # logging
    logger.remove()
    log_path = (
        LOG_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    logger.add(log_path.as_posix(), level="INFO")

    argu_list = {
        0: DS,
        1: DS,
        2: DS,
    }
    # prepare CSV (write header if new)
    need_header = not RESULT_FILE.exists()
    # open once; flush after every write so file updates immediately
    with RESULT_FILE.open("a", newline="") as f:
        writer = csv.writer(f)
        if need_header:
            writer.writerow(
                ["d", "level", "success", "time_sec", "finished_at"]
            )
            f.flush()

        for level in argu_list.keys():
            for d in argu_list.get(level):
                for predicate in [NoStrictCrossing, ParallelSameDir]:
                    print(d, level)
                    try:
                        d_, level_, ok, t_sec = run_one(
                            d, level, TIMEOUT, predicate
                        )
                        ts = datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                        writer.writerow(
                            [d_, level_, ok, f"{t_sec:.3f}", ts]
                        )
                        f.flush()  # ensure incremental writes

                        if ok:
                            logger.info(
                                f"d={d_}, level={level_} finished in {t_sec:.2f}s"
                            )
                        else:
                            logger.info(
                                f"d={d_}, level={level_} failed (timeout or infeasible)"
                            )
                            break

                    except Exception as e:
                        ts = datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                        # still record the failure in CSV so the run is accounted for
                        writer.writerow([d, level, 0, "NA", ts])
                        f.flush()
                        logger.error(
                            f"d={d}, level={level} crashed: {e}"
                        )
                        break

    logger.info("finish all")
