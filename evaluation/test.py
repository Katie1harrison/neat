
from codes import REGISTRY
from neat.auto_atom_compiler import AutoAtomCompiler
from neat.grid import Bounds
from loguru import logger

from sys import stdout
logger.remove()
logger.add(stdout, level="INFO")

code = REGISTRY['GBCode_126_2_12']()
m = AutoAtomCompiler(code=code, bound= Bounds(4,4))

res = m.compile_map_with_visit(timeout=3600, max_attempts= 10)

if res:
    res[0].save_json("visit.json")
    res[1].save_json("locations.json")
