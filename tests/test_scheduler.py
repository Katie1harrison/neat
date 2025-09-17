import numpy as np

from qec.scheduler import (
    CodeLayout,
    ColoringModel,
    VisitationResult,
    convert_smt_schedule,
    max_row_column_weight,
    naive_schedule,
)


def test_naive_schedule_basic() -> None:
    x_check = np.array([[1, 0], [0, 1]])
    z_check = np.array([[1, 0], [0, 1]])
    x_anc = [0, 1]
    z_anc = [2, 3]
    data = [4, 5]
    sx, sz = naive_schedule(x_check, z_check, x_anc, z_anc, data)

    assert len(sx.layers) == 1
    assert {(g.control, g.target) for g in sx.layers[0]} == {
        (0, 4),
        (1, 5),
    }
    qubits_x = [
        q for g in sx.layers[0] for q in (g.control, g.target)
    ]
    assert len(qubits_x) == len(set(qubits_x))

    assert len(sz.layers) == 1
    assert {(g.control, g.target) for g in sz.layers[0]} == {
        (4, 2),
        (5, 3),
    }
    qubits_z = [
        q for g in sz.layers[0] for q in (g.control, g.target)
    ]
    assert len(qubits_z) == len(set(qubits_z))


def test_coloring_schedule_layers_and_orientation() -> None:
    check = np.array([[1, 1]])
    model = ColoringModel(
        check, ancilla_qubits=[0], data_qubits=[2, 3]
    )

    sched_x = model.schedule("X")
    assert len(sched_x.layers) == 2
    assert all(len(layer) == 1 for layer in sched_x.layers)
    x_all = {
        (g.control, g.target)
        for layer in sched_x.layers
        for g in layer
    }
    assert x_all == {(0, 2), (0, 3)}

    sched_z = model.schedule("Z")
    z_all = {
        (g.control, g.target)
        for layer in sched_z.layers
        for g in layer
    }
    assert z_all == {(2, 0), (3, 0)}


def test_convert_smt_schedule_and_weights() -> None:
    visit = VisitationResult(
        x_check_orders=[[0, 1]], z_check_orders=[[-1, -1]]
    )
    layout = CodeLayout(
        x_ancillas=[0], z_ancillas=[3], data_qubits=[1, 2]
    )
    info = convert_smt_schedule(visit, layout)

    assert [
        {(g.control, g.target) for g in layer}
        for layer in info.x_schedule.layers
    ] == [{(0, 1)}, {(0, 2)}]
    assert all(len(layer) == 0 for layer in info.z_schedule.layers)
    assert [
        {(g.control, g.target) for g in layer}
        for layer in info.full_schedule.layers
    ] == [{(0, 1)}, {(0, 2)}]

    matrix = np.array([[1, 0, 1], [0, 1, 0]])
    row_w, col_w = max_row_column_weight(matrix)
    assert row_w == 2 and col_w == 1
