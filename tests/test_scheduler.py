import numpy as np

from qec.scheduler import (
    CodeLayout,
    ColoringModel,
    ScheduleInfo,
    VisitationResult,
    build_time_schedule,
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
    x_check_orders = naive_schedule(x_check)
    z_check_orders = naive_schedule(z_check)
    assert x_check_orders == [[0, -1], [-1, 0]]
    assert z_check_orders == [[0, -1], [-1, 0]]

    layout = CodeLayout(
        x_ancillas=x_anc, z_ancillas=z_anc, data_qubits=data
    )

    x_schedule = build_time_schedule(
        x_check_orders,
        layout.x_ancillas,
        layout.data_qubits,
        reverse=False,
    )
    z_schedule = build_time_schedule(
        z_check_orders,
        layout.z_ancillas,
        layout.data_qubits,
        reverse=True,
    )
    info = ScheduleInfo(
        full_schedule=x_schedule + z_schedule,
        x_schedule=x_schedule,
        z_schedule=z_schedule,
    )

    x_layers = [
        layer for layer in info.x_schedule.layers if len(layer)
    ]
    assert len(x_layers) == 1
    assert {(g.control, g.target) for g in x_layers[0]} == {
        (0, 4),
        (1, 5),
    }
    qubits_x = [q for g in x_layers[0] for q in (g.control, g.target)]
    assert len(qubits_x) == len(set(qubits_x))

    z_layers = [
        layer for layer in info.z_schedule.layers if len(layer)
    ]
    assert len(z_layers) == 1
    assert {(g.control, g.target) for g in z_layers[0]} == {
        (4, 2),
        (5, 3),
    }
    qubits_z = [q for g in z_layers[0] for q in (g.control, g.target)]
    assert len(qubits_z) == len(set(qubits_z))


def test_coloring_schedule_layers_and_orientation() -> None:
    check = np.array([[1, 1]])
    model_x = ColoringModel(check)
    model_z = ColoringModel(check)

    layout = CodeLayout(
        x_ancillas=[0], z_ancillas=[4], data_qubits=[2, 3]
    )
    x_schedule = build_time_schedule(
        model_x.visitation_orders(),
        layout.x_ancillas,
        layout.data_qubits,
        reverse=False,
    )
    z_schedule = build_time_schedule(
        model_z.visitation_orders(),
        layout.z_ancillas,
        layout.data_qubits,
        reverse=True,
    )
    info = ScheduleInfo(
        full_schedule=x_schedule + z_schedule,
        x_schedule=x_schedule,
        z_schedule=z_schedule,
    )

    assert len(info.x_schedule.layers) == 2
    assert all(len(layer) == 1 for layer in info.x_schedule.layers)
    x_all = {
        (g.control, g.target)
        for layer in info.x_schedule.layers
        for g in layer
    }
    assert x_all == {(0, 2), (0, 3)}

    z_all = {
        (g.control, g.target)
        for layer in info.z_schedule.layers
        for g in layer
    }
    assert z_all == {(2, 4), (3, 4)}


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
