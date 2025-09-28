# Automated Syndrome Measurement Circuit Compiler

from datetime import datetime
from pathlib import Path

from loguru import logger
from qldpc import codes
from sympy import symbols

from qec.auto_atom_compiler import AutoAtomCompiler

if __name__ == "__main__":
    # L = 6
    # a_x = "x^13 + x^7"
    # b_x = "x^7 + x^2"
    # # # Create circulant matrices
    # circulant_a = utils.create_circulant_matrix_from_string(a_x, L=L, field=2)
    # circulant_b = utils.create_circulant_matrix_from_string(b_x, L=L, field=2)

    # # # Define Hx and Hz
    # hx_matrix = np.hstack((circulant_a, circulant_b))
    # hz_matrix = np.hstack((circulant_b.T, circulant_a.T))

    # qecc = codes.CSSCode(hx_matrix, hz_matrix)

    # qecc = codes.SteaneCode()

    # hamming_code = codes.HammingCode(3)
    # hgp_code = codes.HGPCode(hamming_code, hamming_code)
    # qecc = hgp_code
    logger.remove()
    logger.add(sink=f"logs/{datetime.now()}.log", level="DEBUG")

    x, y = symbols("x y")
    poly_a = x + 1 + y**2
    poly_b = y + 1 + x**2
    l, m = 3, 3
    qecc = codes.BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)

    compiler = AutoAtomCompiler(qecc)

    result = compiler.compile_all_schedule()
    Path("compiler_result.json").write_text(
        result.to_json(), encoding="utf8"
    )

    # compare whether the same
    if result.check():
        compiler.verify_compile(result.naive)
        compiler.verify_compile(result.color)
        compiler.verify_compile(result.smt)

        print(
            "All schedules contain the same elements (ignoring order)."
            "And the schedule have been verified"
        )
    else:
        print("Schedules are different.")
