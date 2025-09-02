# Automated Syndrome Measurement Circuit Compiler

import numpy as np
from loguru import logger
from qldpc import codes
from sympy import symbols

import qec.scheduler as scheduler
from qec.grid_edge_smt import (
    EdgeSet,
    GridEdgeSMT,
    ModelConfig,
    NoStrictCrossing,
)


def Auto_SM_Compiler(code, cp_sat=False):
    ancilla_qubits = list(range(code.num_checks_x + code.num_checks_z))
    x_ancilla_qubits = ancilla_qubits[: code.num_checks_x]
    z_ancilla_qubits = ancilla_qubits[code.num_checks_x :]
    data_qubits = list(range(code.num_checks, code.num_checks + code.num_qubits))

    hx_matrix = code.matrix_x
    hz_matrix = code.matrix_z

    hx_matrix = np.array(hx_matrix, dtype=int)
    hz_matrix = np.array(hz_matrix, dtype=int)

    max_row_weight_x, max_col_weight_x = scheduler.max_row_column_weight(hx_matrix)
    max_row_weight_z, max_col_weight_z = scheduler.max_row_column_weight(hz_matrix)
    tanner_graph_degree = max(
        [
            max_row_weight_x,
            max_col_weight_x,
            max_row_weight_z,
            max_col_weight_z,
        ]
    )

    max_attempts = 2 * tanner_graph_degree

    result = scheduler.find_minimal_t_max(
        hx_matrix,
        hz_matrix,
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

    combined_depth, schedule_x, schedule_z = scheduler.convert_smt_schedule(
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
    smt_schedule_pair = (schedule_x, schedule_z)
    return {
        "smt": smt_schedule,
        "smt-xz": smt_schedule_pair,
    }


if __name__ == "__main__":
    qecc = codes.SurfaceCode(11, 11)
    x, y = symbols("x y")
    poly_a = x + 1 + y**2
    poly_b = y + 1 + x**2
    l, m = 3, 3
    qecc = codes.BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)
    logger.remove()
    logger.add(sink="test.log", level="DEBUG")

    schedules = Auto_SM_Compiler(qecc, cp_sat=True)
    print("smt schedule:", schedules["smt"])
    smt_schedule = schedules["smt"]
    smt_schedule = [[sorted(pair) for pair in pairs] for pairs in smt_schedule]
    print("smt schedule (sorted):", smt_schedule)
    ancilla_qubits = list(range(qecc.num_checks))
    n = qecc.num_checks

    related_elements = {i: [] for i in ancilla_qubits}
    for pairs in smt_schedule:
        Ancilla_qubits_loc = {i: None for i in ancilla_qubits}
        for pair in pairs:
            if pair[0] in related_elements:
                Ancilla_qubits_loc[pair[0]] = pair[1]
        for ancilla, loc in Ancilla_qubits_loc.items():
            if loc is not None:
                related_elements[ancilla].append(loc - n)
            else:
                related_elements[ancilla].append("_")

    collapsed_start = qecc.num_qubits
    collapsed = [[] for _ in ancilla_qubits]
    for qubit in ancilla_qubits:
        move_order = related_elements[qubit]
        for i in range(len(move_order)):
            if move_order[i] == "_":
                move_order[i] = collapsed_start
                collapsed[qubit].append(move_order[i])
                collapsed_start += 1

    print(related_elements)
    print(f"Collapsed elements: {collapsed}")

    edge_sets = {i: [] for i in range(len(smt_schedule) - 1)}
    for _, qubits in related_elements.items():
        for i in range(len(qubits) - 1):
            edge_sets[i].append((qubits[i], qubits[i + 1]))
    print("Edge set by edge_id:")
    print(edge_sets)

    # bounds = None

    # Collapsible groups: nodes in the same tuple MAY coincide;
    # across groups must differ
    collapsible_groups = [group for group in collapsed if group]
    print("Collapsible groups:")
    print(collapsible_groups)
    edge_sets = [EdgeSet(i, edges=edges) for i, edges in edge_sets.items()]

    cfg = ModelConfig(
        bounds=None,
        ignore_loops=True,  # drop (u,u) edges
        include_zero_length_edges=False,
        # do not enforce predicate if an edge collapses to a point
        unordered_pairs=False,  # each unordered pair checked once
    )

    model = GridEdgeSMT(
        edge_sets=edge_sets,
        predicate=NoStrictCrossing,
        collapsible_groups=collapsible_groups,
        config=cfg,
    )

    # Optional symmetry break to speed solving / avoid equivalent layouts
    # model.add_symmetry_break(pin_node=0, x_val=0, y_val=0)

    if model.solve():
        print("unbound sat")
        model.cfg.bounds = model.last_solution.cfg.bounds
        model.apply_constraints()

        while model.solve():
            print(model.cfg.bounds)
            model.cfg.bounds.dec()
            model.apply_constraints()

        print(model.last_solution)
        print(model.last_solution.verify(NoStrictCrossing))
        print(len(model.last_solution.edge_sets))
        i += 1
        model.last_solution.to_json("test.json")
        model.last_solution.visualize_static(f"{i}.png")

    else:
        print("UNSAT, try del edges")
        model.edge_sets = model.edge_sets_split()
        model.apply_constraints()
        while not model.solve():
            print(model.edge_sets)
            model.edge_sets = model.edge_sets_split()
            model.apply_constraints()

        print(f"SAT, when {len(model.edge_sets)} len:\n{model.edge_sets}")

        print("unbound sat")
        model.last_solution.visualize_static("0.png")
        model.cfg.bounds = model.last_solution.cfg.bounds
        model.apply_constraints()

        i = 0
        while model.solve():
            print(model.cfg.bounds)
            model.cfg.bounds.dec()
            model.apply_constraints()
            i += 1
            model.last_solution.visualize_static(f"{i}.png")

        print(model.last_solution)
        print(model.last_solution.verify(NoStrictCrossing))
        print(len(model.last_solution.edge_sets))
        i += 1
        model.last_solution.to_json("test.json")
        model.last_solution.visualize_static(f"{i}.png")
