from datetime import datetime
from pathlib import Path

from loguru import logger
from qldpc import codes

from neat.auto_atom_compiler import AutoAtomCompiler
from neat.grid import Bounds

logger.remove()
logger.add(
    f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.log", level="INFO"
)

for d in [3, 5, 7, 9, 11, 13, 15, 17, 19]:
    code = codes.SurfaceCode(d, d, rotated=False)
    para = code.get_code_params()
    code_name = code.name
    logger.info(f"{code_name} {d} begin")
    res_folder = Path(f"res/unrotated_{code_name}_{d}")
    res_folder.mkdir(parents=True, exist_ok=True)

    m = AutoAtomCompiler(code=code, bound=Bounds(d + 2, d + 2))

    res = m.compile_map_with_visit(timeout=3600 * 2, max_attempts=5)
    print(res)

    if res:
        res[0].to_json_file(Path(res_folder / "visit.json"))
        res[1].to_json_file(Path(res_folder / "schedule.json"))
