from pathlib import Path
from sys import stdout

from codes import REGISTRY
from loguru import logger

from neat.scheduler import VisitationModel
import csv, time
from datetime import datetime

logger.remove()
timeout = 3600*2
logger.add(sink=f"logs/{datetime.now()}.log", level="INFO")
RESULT_FILE = Path("results.csv")

with RESULT_FILE.open("a", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["code", "level", "depth", "time_sec"]
    )
    f.flush()

for code_name, code_func in REGISTRY.items():
    print(code_name)
    code = code_func()
    logger.info(f"{code_name} begin")

    m = VisitationModel(x_checks=code.matrix_x, z_checks=code.matrix_z)
    t0 = time.time()
    res = m.find_min_depth(max_seconds=timeout)
    t1= time.time()
    
    with RESULT_FILE.open("a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [f"{code_name}", 0, res.depth, round(t1-t0,3)]
        )
        f.flush()
    
    m.symmetry_level = 1
    t0 = time.time()
    res = m.find_min_depth(max_seconds=timeout)
    t1= time.time()
    
    with RESULT_FILE.open("a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [f"{code_name}", 1, res.depth, round(t1-t0,3)]
        )
        f.flush()
        
    m.symmetry_level = 2
    t0 = time.time()
    res = m.find_min_depth(max_seconds=timeout)
    t1= time.time()
    
    with RESULT_FILE.open("a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [f"{code_name}", 2, res.depth, round(t1-t0,3)]
        )
        f.flush()