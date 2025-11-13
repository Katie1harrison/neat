from datetime import datetime
from pathlib import Path

from codes import build_css_codes_and_params
from loguru import logger

from neat.auto_atom_compiler import AutoAtomCompiler
from neat.grid import Bounds

logger.remove()
log_path = f"logs/{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logger.add(sink=log_path, level="INFO")

time = 3600*2

res_folder = Path("RES")
res_folder.mkdir(parents=True, exist_ok=True)
for filename, l in [
    ("len_5_weight_2.txt", 5),
    ("len_6_weight_2.txt", 6),
]:
    codes = build_css_codes_and_params(filename, l)
    for code, params in codes:
        logger.info(f"[[{params}]] begin")
        model = AutoAtomCompiler(code, bound=Bounds(l + 3, l + 3))

        visit_op = model.compile_smt_visit(timeout=30)
        if visit_op:
            logger.info(f"optimal depth is {visit_op.depth}")
        if visit_op.depth > 4:
            logger.info(f"skip depth {visit_op.depth} > 4")
            continue
        hardware_res = model.compile_map_with_visit(
            timeout=time, max_attempts=visit_op.depth + 3
        )
        logger.info(hardware_res)
        if hardware_res:
            hardware_res[0].to_json_file(
                res_folder / f"gb_[[{params}]]_visit.json"
            )
            hardware_res[1].to_json_file(
                res_folder / f"gb_[[{params}]]_locs.json"
            )
