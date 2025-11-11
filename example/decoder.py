# Automated Syndrome Measurement Circuit Compiler

from datetime import datetime

from loguru import logger
from qldpc import codes
from sympy import symbols

from neat.auto_atom_compiler import AutoAtomCompiler

if __name__ == "__main__":
    # qecc = hgp_code
    logger.remove()
    logger.add(sink=f"logs/{datetime.now()}.log", level="DEBUG")

    qecc = codes.SurfaceCode(3, 3)

    compiler = AutoAtomCompiler(qecc)
    schedule,locs = compiler.compile_map_with_visit()
    compiler.simulate(schedule,locs)
    
    compiler.update_simulate_config(matching_decode=True)
    wer, ler, _, _ = compiler.decoder()
    print("WER:", wer)
    print("LER:", ler)
