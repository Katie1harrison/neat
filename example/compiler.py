# Automated Syndrome Measurement Circuit Compiler

from qldpc import codes
from sympy import symbols

from qec.auto_compiler import Auto_compiler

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

    x, y = symbols("x y")
    poly_a = x + 1 + y**2
    poly_b = y + 1 + x**2
    qecc = codes.SurfaceCode(3, 3)
    l, m = 3, 3
    qecc = codes.BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)

    schedules = Auto_compiler(qecc, cp_sat=True)
    naive_schedule = schedules.compile_naive()
    color_schedule = schedules.compile_color()
    smt_schedule = schedules.compile_smt()

    naive_schedule_flat = [
        item for sublist in naive_schedule.full_schedule for item in sublist
    ]
    color_schedule_flat = [
        item for sublist in color_schedule.full_schedule for item in sublist
    ]
    smt_schedule_flat = [
        item for sublist in smt_schedule.full_schedule for item in sublist
    ]

    # compare whether the same
    if (
        sorted(naive_schedule_flat)
        == sorted(color_schedule_flat)
        == sorted(smt_schedule_flat)
    ):
        print("All schedules contain the same elements (ignoring order).")
    else:
        print("Schedules are different.")
