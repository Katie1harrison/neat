# Automated Syndrome Measurement Circuit Compiler

from datetime import datetime

from loguru import logger
from qldpc import codes
from sympy import symbols

from qec.auto_atom_compiler import AutoAtomCompiler

if __name__ == "__main__":
    # qecc = hgp_code
    logger.remove()
    logger.add(sink=f"logs/{datetime.now()}.log", level="DEBUG")

    x, y = symbols("x y")
    poly_a = x + 1 + y**2
    poly_b = y + 1 + x**2
    l, m = 3, 3
    qecc = codes.BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)

    compiler = AutoAtomCompiler(qecc)
    res = compiler.compile_naive_schedule()

    wer, ler = compiler.decoder(res)
    print("WER:", wer)
    print("LER:", ler)
