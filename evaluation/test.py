from codes import REGISTRY
from neat.auto_atom_compiler import AutoAtomCompiler
from neat.grid import Bounds
from loguru import logger

from sys import stdout

logger.remove()
logger.add(stdout, level="INFO")

code = REGISTRY["SteaneCode"]()
m = AutoAtomCompiler(code=code, bound=Bounds(5,5))

res = m.compile_map_with_visit(timeout=3600, max_attempts= 10, min_attempts=7)
print(res)

if res:
    res[0].to_json_file("visit.json")
    res[1].to_json_file("locations.json")
