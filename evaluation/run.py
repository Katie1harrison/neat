from pathlib import Path
from sys import stdout

from codes import REGISTRY
from loguru import logger

from neat.auto_atom_compiler import AutoAtomCompiler
from neat.grid import Bounds

logger.remove()
logger.add(stdout, level="INFO")

for code_name in [
    "color_2d",
    "color_3d",
    "LDPC",
    "C4Code",
    "C6Code",
]:

    code = REGISTRY[code_name]()
    para = code.get_code_params()
    logger.info(f"{code_name} begin")
    res_folder = Path(f"res/{code_name}")
    res_folder.mkdir(parents=True, exist_ok=True)

    m = AutoAtomCompiler(code=code)

    lower_bound = m.compile_smt_visit(timeout=30).depth
    logger.info(f"{code_name} have minimal depth {lower_bound}")
    res = m.compile_map_with_visit(
        timeout=3600 * 2,
        max_attempts=lower_bound + 4,
        min_attempts=lower_bound,
    )
    print(res)

    if res:
        res[0].to_json_file(Path(res_folder / "visit.json"))
        res[1].to_json_file(Path(res_folder / "schedule.json"))
