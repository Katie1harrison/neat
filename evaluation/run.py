from codes import REGISTRY
from neat.auto_atom_compiler import AutoAtomCompiler
from neat.grid import Bounds
from loguru import logger
from pathlib import Path
from sys import stdout

logger.remove()
logger.add(stdout, level="INFO")

for code_func in REGISTRY.values():
    code = code_func()
    para = code.get_code_params()
    logger.info(f"{para} begin")
    res_folder = Path(f"res/{para}")
    res_folder.mkdir(parents=True, exist_ok=True)
    
    m = AutoAtomCompiler(code=code, bound=Bounds(7,7))

    res = m.compile_map_with_visit(timeout=3600*2, max_attempts= 10)
    print(res)

    if res:
        res[0].to_json_file(Path(res_folder/"visit.json"))
        res[1].to_json_file(Path(res_folder/"locations.json"))
