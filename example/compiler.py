# Automated Syndrome Measurement Circuit Compiler

import numpy as np
from qldpc import codes

from qec.scheduler import (
    CircuitScheduler,
    ScheduleProblem,
    bipartite_edge_coloring_heuristic,
    convert_edge_coloring_schedule,
    convert_smt_schedule,
    max_row_column_weight,
    parity_check_to_bipartite,
)


def Auto_SM_Compiler(code, cp_sat=False):
    ancilla_qubits = list(range(code.num_checks_x + code.num_checks_z))
    x_ancilla_qubits = ancilla_qubits[: code.num_checks_x]
    z_ancilla_qubits = ancilla_qubits[code.num_checks_x :]
    data_qubits = list(range(code.num_checks, code.num_checks + code.num_qubits))

    print("ancilla qubits:", ancilla_qubits)
    print("x ancilla qubits:", x_ancilla_qubits)
    print("z ancilla qubits:", z_ancilla_qubits)
    print("data qubits:", data_qubits)

    hx_matrix = code.matrix_x
    hz_matrix = code.matrix_z

    hx_matrix = np.array(hx_matrix, dtype=int)
    hz_matrix = np.array(hz_matrix, dtype=int)

    print("hx_matrix shape:", hx_matrix.shape)
    print("hz_matrix shape:", hz_matrix.shape)

    max_row_weight_x, max_col_weight_x = max_row_column_weight(hx_matrix)
    max_row_weight_z, max_col_weight_z = max_row_column_weight(hz_matrix)
    tanner_graph_degree = max(
        [
            max_row_weight_x,
            max_col_weight_x,
            max_row_weight_z,
            max_col_weight_z,
        ]
    )

    print(
        f"max_weight for hx_matrix: row = {max_row_weight_x}, col = {max_col_weight_x}"
    )
    print(
        f"max_weight for hz_matrix: row = {max_row_weight_z}, col = {max_col_weight_z}"
    )
    print(f"Max Degree Tanner Graph = {tanner_graph_degree}")

    logical_ops_both = code.get_logical_ops()
    logical_x_ops = logical_ops_both[0]  # Logical X operator
    logical_z_ops = logical_ops_both[1]  # Logical Z operator

    # Convert GF(2) arrays to standard numpy arrays
    logical_x_ops = np.array(logical_x_ops, dtype=int)
    logical_z_ops = np.array(logical_z_ops, dtype=int)

    # Calculate the minimum weight of logical operators
    if logical_x_ops.size == 0 or logical_z_ops.size == 0:
        print(
            "Logical operators are empty, we just set the distance as 3.14 as a joke."
        )
        min_logical_weight_x = min_logical_weight_z = 3.14
    else:
        min_logical_weight_x = np.min(
            [np.sum(op) for op in logical_x_ops if np.any(op)]
        )
        min_logical_weight_z = np.min(
            [np.sum(op) for op in logical_z_ops if np.any(op)]
        )

    # Code distance is the minimum of the two
    code_distance = min(min_logical_weight_x, min_logical_weight_z)

    N, K, D = code.num_qubits, code.dimension, code_distance  # code parameters
    print(
        f"Code Parameters: [[n, k, d]] = [[{N}, {K}, {D}]], "
        f"code distance might be different, while the paper is right."
    )

    """1. Naive Scheduling"""
    print("========= 1. Naive Scheduling =========")
    problem = ScheduleProblem(
        hx_matrix, hz_matrix, x_ancilla_qubits, z_ancilla_qubits, data_qubits
    )
    sched = CircuitScheduler(problem)
    naive_result = sched.naive()
    schedule_x, schedule_z = naive_result.schedule_x, naive_result.schedule_z
    naive_schedule = naive_result.combined
    naive_depth = naive_result.depth
    print("schedule_x = ", schedule_x)
    print("schedule_z = ", schedule_z)

    print("naive_depth = ", naive_depth)
    print("naive_schedule = ", naive_schedule)
    naive_schedule_pair = (schedule_x, schedule_z)

    """2. Color-Based Scheduling"""
    print("========= 2. Color-Based Scheduling =========")
    G = parity_check_to_bipartite(
        hx_matrix, ancilla_qubits=x_ancilla_qubits, data_qubits=data_qubits
    )

    coloring = bipartite_edge_coloring_heuristic(G)

    schedule_x = convert_edge_coloring_schedule(edge_coloring=coloring, type="X")

    G = parity_check_to_bipartite(
        hz_matrix, ancilla_qubits=z_ancilla_qubits, data_qubits=data_qubits
    )

    coloring = bipartite_edge_coloring_heuristic(G)

    schedule_z = convert_edge_coloring_schedule(edge_coloring=coloring, type="Z")

    print("schedule_x = ", schedule_x)
    print("schedule_z = ", schedule_z)

    color_schedule = schedule_x + schedule_z
    color_depth = len(color_schedule)

    print("color_depth = ", color_depth)
    print("color_schedule = ", color_schedule)
    color_schedule_pair = (schedule_x, schedule_z)

    """3. SMT-Based Scheduling"""
    print("========= 3. SMT-Based Scheduling =========")
    max_attempts = 2 * tanner_graph_degree

    result = sched.find_minimal_t_max(
        start_t_max=tanner_graph_degree,
        max_attempts=max_attempts,
        cp_sat=cp_sat,
    )
    if result:
        print(f"Min T_max: {result['max_time']}")
        print("T_X:", result["T_X"])
        print("T_Z:", result["T_Z"])
        start_times_x = result["T_X"]
        start_times_z = result["T_Z"]
    else:
        print("No solution found within the attempt limit.")

    combined_depth, schedule_x, schedule_z = convert_smt_schedule(
        time_x=start_times_x,
        time_z=start_times_z,
        ancilla_qubits_x=x_ancilla_qubits,
        ancilla_qubits_z=z_ancilla_qubits,
        data_qubits=data_qubits,
    )

    smt_schedule = [[] for _ in range(combined_depth)]

    for i in range(combined_depth):
        if i < len(schedule_x):
            smt_schedule[i] += schedule_x[i]
        if i < len(schedule_z):
            smt_schedule[i] += schedule_z[i]

    smt_depth = len(smt_schedule)
    print("smt_depth = ", smt_depth)
    print("smt_schedule = ", smt_schedule)
    smt_schedule_pair = (schedule_x, schedule_z)
    return {
        "naive": naive_schedule,
        "naive-xz": naive_schedule_pair,
        "color": color_schedule,
        "color-xz": color_schedule_pair,
        "smt": smt_schedule,
        "smt-xz": smt_schedule_pair,
    }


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

    # x, y = symbols('x y')

    # # define poly
    # poly_a = x**3 + y + y**2
    # poly_b = y**3 + x + x**2
    # poly_a = x**9 + y + y**2
    # poly_b = y**3 + x**25 + x**26

    # qecc = bb_code = codes.BBCode(orders=(6, 6), poly_a=poly_a, poly_b=poly_b)
    qecc = codes.SurfaceCode(3, 3)

    schedules = Auto_SM_Compiler(qecc, cp_sat=True)
    naive_schedule = schedules["naive"]
    color_schedule = schedules["color"]
    smt_schedule = schedules["smt"]

    naive_schedule_flat = [item for sublist in naive_schedule for item in sublist]
    color_schedule_flat = [item for sublist in color_schedule for item in sublist]
    smt_schedule_flat = [item for sublist in smt_schedule for item in sublist]

    # compare whether the same
    if (
        sorted(naive_schedule_flat)
        == sorted(color_schedule_flat)
        == sorted(smt_schedule_flat)
    ):
        print("All schedules contain the same elements (ignoring order).")
    else:
        print("Schedules are different.")
