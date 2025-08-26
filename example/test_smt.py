from qec.grid_edge_smt import (
    Bounds,
    EdgeSet,
    GridEdgeSMT,
    ModelConfig,
    NoStrictCrossing,
)

if __name__ == "__main__":
    # Problem setup
    n = 6
    bounds = Bounds(xmax=5, ymax=5)

    # Collapsible groups: nodes in the same tuple MAY coincide;
    # across groups must differ
    collapsible_groups = [
        [2, 3],
        [4, 5],
    ]

    edge_sets = (
        EdgeSet("S1", edges={(0, 1), (2, 4), (3, 5)}),
        EdgeSet("S2", edges={(1, 2), (1, 4), (5, 0)}),
    )

    cfg = ModelConfig(
        bounds=bounds,
        ignore_loops=True,  # drop (u,u) edges
        include_zero_length_edges=False,
        # do not enforce predicate if an edge collapses to a point
        unordered_pairs=True,  # each unordered pair checked once
    )

    # Choose ONE universal predicate for ALL sets:
    predicate = NoStrictCrossing()

    model = GridEdgeSMT(
        n_nodes=n,
        edge_sets=edge_sets,
        predicate=predicate,
        collapsible_groups=collapsible_groups,
        config=cfg,
    )

    # Optional symmetry break to speed solving / avoid equivalent layouts
    model.add_symmetry_break(pin_node=0, x_val=0, y_val=0)

    if model.solve():
        print("SAT")
        print(model.soultion)
    else:
        print("UNSAT")
