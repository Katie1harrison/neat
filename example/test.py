# Automated Syndrome Measurement Circuit Compiler

from datetime import datetime

from loguru import logger
from qldpc import codes

from qec.auto_atom_compiler import AutoAtomCompiler
from qec.grid import (
    Bounds,
    EdgeSet,
    GridEdgeSMT,
    ModelConfig,
    NoStrictCrossing,
)

# from sympy import symbols


if __name__ == "__main__":
    qecc = codes.SurfaceCode(4, 4)
    # x, y = symbols("x y")
    # poly_a = x + 1 + y**2
    # poly_b = y + 1 + x**2
    # l, m = 3, 3
    # qecc = codes.BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)
    logger.remove()
    logger.add(sink=f"logs/{datetime.now()}.log", level="DEBUG")

    compiler = AutoAtomCompiler(qecc)
    scheduleInfo = compiler.compile_naive_schedule()
    logger.info(f"schedule:\n{scheduleInfo}")
    schedule = [
        [(gate.control, gate.target) for gate in layer]
        for layer in scheduleInfo.full_schedule
    ]

    schedule = [
        [sorted(pair) for pair in layer] for layer in schedule
    ]
    print("smt schedule (sorted):", schedule)
    ancilla_qubits = list(range(qecc.num_checks))
    n = qecc.num_checks

    related_elements = {i: [] for i in ancilla_qubits}
    for pairs in schedule:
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

    edge_sets = {i: [] for i in range(len(schedule) - 1)}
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
    edge_sets = [
        EdgeSet(i, edges=edges) for i, edges in edge_sets.items()
    ]

    cfg = ModelConfig(
        bounds=Bounds(10, 10),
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

        print(
            f"SAT, when {len(model.edge_sets)} len:\n{model.edge_sets}"
        )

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
