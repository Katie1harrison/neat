from datetime import datetime

from loguru import logger
from qldpc import codes
from sympy import symbols

from qec.grid import AtomVisitationModel, Bounds, NoStrictCrossing, ParallelSameDir
from qec.scheduler import CodeLayout


def create_gb_code_layout(m: int, code_layout: CodeLayout):
    """Create a layout for GB code based on the ancilla and data qubit lists.

    Args:
        ancilla_x_qubit_list (List[Int]): List of X ancilla qubits.
        ancilla_z_qubit_list (List[Int]): List of Z ancilla qubits.
        data_qubit_list (List[Int]): List of data qubits.

    Returns:
        dict: A dictionary containing the layout information of each unique qubit index.
    """
    layout = {"X Check": [], "Z Check": [], "Data": []}
    shift_size = 1
    block_size = 2
    for i, qubit in enumerate(code_layout.x_ancillas):
        x_check_shift = (0, shift_size)
        # For X ancilla qubits: map to X-check grid
        row = (i % m) * block_size + x_check_shift[0]
        col = (i // m) * block_size + x_check_shift[1]
        layout["X Check"].append((row, col))

    for i, qubit in enumerate(code_layout.z_ancillas):
        z_check_shift = (shift_size, 0)
        row = (i % m) * block_size + z_check_shift[0]
        col = (i // m) * block_size + z_check_shift[1]
        layout["Z Check"].append((row, col))

    data_qubit_list_a = code_layout.data_qubits[
        : code_layout.num_data // 2
    ]
    data_qubit_list_b = code_layout.data_qubits[
        code_layout.num_data // 2 :
    ]

    for i, qubit in enumerate(data_qubit_list_a):
        a_data_shift = (0, 0)
        row = (i % m) * block_size + a_data_shift[0]
        col = (i // m) * block_size + a_data_shift[1]
        layout["Data"].append((row, col))

    for i, qubit in enumerate(data_qubit_list_b):
        b_data_shift = (shift_size, shift_size)
        row = (i % m) * block_size + b_data_shift[0]
        col = (i // m) * block_size + b_data_shift[1]
        layout["Data"].append((row, col))

    return layout


if __name__ == "__main__":

    # qecc = codes.SurfaceCode(3, 3)

    x, y = symbols("x y")
    poly_a = x + 1 + y**2
    poly_b = y + 1 + x**2
    l, m = 3, 3
    qecc = codes.BBCode(orders=(l, m), poly_a=poly_a, poly_b=poly_b)
    logger.remove()
    logger.add(
        sink=f"logs/{qecc.name}_{datetime.now()}.log", level="INFO"
    )

    layout = create_gb_code_layout(
        m,
        CodeLayout(
            x_ancillas=list(range(qecc.num_checks_x)),
            z_ancillas=list(
                range(qecc.num_checks_x, qecc.num_checks)
            ),
            data_qubits=list(
                range(
                    qecc.num_checks, qecc.num_qubits + qecc.num_checks
                )
            ),
        ),
    )
    # print(layout)

    model = AtomVisitationModel(
        qecc.matrix_x,
        qecc.matrix_z,
        Bounds(xmax=3*l, ymax=3*m, xmin=-l, ymax= -m),
        ParallelSameDir,
        symmetry_level=0,
    )
    model.set_location_hints(layout)

    timeout = 3600*2  # seconds

    res = model.find_min_depth(max_attempts=21, max_seconds=timeout)
    print(res)
