from collections import defaultdict

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from ortools.sat.python import cp_model


def naive_schedule(
    matrix_x, matrix_z, ancilla_qubits_x_list, ancilla_qubits_z_list, data_qubit_list
):
    """
    naive scheduling for the stabilizer measurement

    Args:
        H_X (numpy.2darray | List[List[Int]]): X check matrix
        H_Z (numpy.2darray | List[List[Int]]): Z check matrix
        ancilla_qubits_x_list (List[Int]): X stabilizer ancilla qubits
        ancilla_qubits_z_list (List[Int]): Z stabilizer ancilla qubits
        data_qubit_list (List[Int]): data qubits list

    Returns:
        depth (Int): circuit depth
        schedule_x (List[Int]): X stabilizer measurement circuit scheduling
        schedule_z (List[Int]): Z stabilizer measurement circuit scheduling
    """
    all_cnot_ops = []
    for idx, ancilla_qubit in enumerate(ancilla_qubits_x_list):
        stabilizer = matrix_x[idx]
        data_qubits = [data_qubit_list[j] for j in np.where(stabilizer == 1)[0]]
        cnot_ops = [(ancilla_qubit, data_qubit) for data_qubit in data_qubits]
        all_cnot_ops.extend(cnot_ops)

    schedule_x = []
    while any(all_cnot_ops):
        step_ops = []
        used_qubits = set()
        remaining_ops = []
        for op in all_cnot_ops:
            if op[0] not in used_qubits and op[1] not in used_qubits:
                step_ops.append(op)
                used_qubits.update(op)
            else:
                remaining_ops.append(op)
        schedule_x.append(step_ops)
        all_cnot_ops = remaining_ops

    all_cnot_ops = []
    for idx, ancilla_qubit in enumerate(ancilla_qubits_z_list):
        stabilizer = matrix_z[idx]
        data_qubits = [data_qubit_list[j] for j in np.where(stabilizer == 1)[0]]
        cnot_ops = [(data_qubit, ancilla_qubit) for data_qubit in data_qubits]
        all_cnot_ops.extend(cnot_ops)

    schedule_z = []
    while any(all_cnot_ops):
        step_ops = []
        used_qubits = set()
        remaining_ops = []
        for op in all_cnot_ops:
            if op[0] not in used_qubits and op[1] not in used_qubits:
                step_ops.append(op)
                used_qubits.update(op)
            else:
                remaining_ops.append(op)
        schedule_z.append(step_ops)
        all_cnot_ops = remaining_ops
    depth = len(schedule_x) + len(schedule_z)

    return depth, schedule_x, schedule_z


def parity_check_to_bipartite(check_matrix, ancilla_qubits, data_qubits):
    """Convert the parity-check matrix H into a bipartite graph.

    Args:
        H (numpy.array | List): an m x n check matrix.
        ancilla_qubits (List): ancilla qubit list
        data_qubits (List): data qubit lise

    Returns:
        G: A networkx.Graph object representing the bipartite graph.
    """
    m, n = (
        check_matrix.shape
    )  # m is the number of check equations, n is the number of bits
    graph = nx.Graph()

    # Add left-side nodes (Checks): named A1, A2, ..., AM
    for ancilla_qubit in ancilla_qubits:
        graph.add_node(ancilla_qubit, bipartite=0)

    # Add right-side nodes (Bits): named Q1, Q2, ..., QN
    for data_qubit in data_qubits:
        graph.add_node(data_qubit, bipartite=1)

    # Add edges: connect Check and Bit nodes where H has 1
    for i in range(m):
        for j in range(n):
            if check_matrix[i][j] == 1:
                graph.add_edge(ancilla_qubits[i], data_qubits[j])

    return graph


def bipartite_edge_coloring_heuristic(bi_graph):
    """
    Heuristic edge coloring for bipartite graphs.

    Args:
        bi_graph (networkx.Graph): A bipartite graph.

    Returns:
        dict: A dictionary mapping edges to colors.
    """
    # Check if the graph is bipartite
    if not nx.is_bipartite(bi_graph):
        raise ValueError("The input graph is not bipartite")

    # Calculate the maximum degree
    delta = max(bi_graph.degree(v) for v in bi_graph.nodes())

    # Initialize the edge coloring dictionary
    coloring = {edge: None for edge in bi_graph.edges()}

    color_cnt = 0
    # Initial greedy coloring: at most delta iterations
    for color in range(delta):
        remaining_edges = [edge for edge in bi_graph.edges() if coloring[edge] is None]
        if not remaining_edges:
            break  # All edges are colored
        remaining_graph = bi_graph.edge_subgraph(remaining_edges)
        matching = nx.max_weight_matching(remaining_graph, maxcardinality=True)
        for u, v in matching:
            edge = (u, v) if (u, v) in coloring else (v, u)
            coloring[edge] = color
            color_cnt += 1

    if color_cnt == len(bi_graph.edges()):
        print("Simple case, coloring completed within Δ time steps!")
        return coloring

    # Supplementary steps: handle uncolored edges
    # Build the set of used colors for each vertex
    used_colors = {v: set() for v in bi_graph.nodes()}
    for edge, color in coloring.items():
        if color is not None:
            u, v = edge
            used_colors[u].add(color)
            used_colors[v].add(color)

    # Find all uncolored edges
    uncolored_edges = [edge for edge in bi_graph.edges() if coloring[edge] is None]

    # Process each uncolored edge
    for uncolored_edge in uncolored_edges:
        x, y = uncolored_edge

        # Calculate the set of unused colors for x and y
        free_colors_x = set(range(delta)) - used_colors[x]
        free_colors_y = set(range(delta)) - used_colors[y]

        # Check if there are any common unused colors
        common_free_colors = free_colors_x & free_colors_y
        if common_free_colors:
            # If there is an intersection, choose one color (minimum value)
            c = min(common_free_colors)
            coloring[uncolored_edge] = c
            used_colors[x].add(c)
            used_colors[y].add(c)
        else:
            # No intersection, adjust coloring
            # Choose an unused color c for x
            c = min(free_colors_x)

            # Find an edge (y, z) that uses color c
            for z in bi_graph.neighbors(y):
                e_prime = (y, z) if (y, z) in coloring else (z, y)
                if coloring[e_prime] == c:
                    break

            # Choose an unused color d for y
            d = min(free_colors_y)

            # Build an alternating path of c-d colors, starting from y
            path = [y]
            current = y
            current_color = c

            # search for c-d colored subgraph from vertex y
            while True:
                next_vertex = None
                for u in bi_graph.neighbors(current):
                    edge = (current, u) if (current, u) in coloring else (u, current)
                    if coloring[edge] == current_color:
                        next_vertex = u
                        break
                if next_vertex is None:
                    break  # Path cannot continue
                path.append(next_vertex)
                current = next_vertex
                # Switch required colors
                current_color = d if current_color == c else c

            # Swap colors along the path
            for i in range(len(path) - 1):
                u = path[i]
                v = path[i + 1]
                edge = (u, v) if (u, v) in coloring else (v, u)
                if coloring[edge] == c:
                    coloring[edge] = d
                elif coloring[edge] == d:
                    coloring[edge] = c

            # Update the used_colors for vertices at the ends of the path
            for v in [path[0], path[-1]]:
                used_colors[v] = set()
                for e in bi_graph.edges(v):
                    u, v = e
                    edge = (u, v) if (u, v) in coloring else (v, u)
                    if coloring[edge] is not None:
                        used_colors[v].add(coloring[edge])

            # Now color c is available for y and can be used for the uncolored edge
            coloring[uncolored_edge] = c
            used_colors[x].add(c)
            used_colors[y].add(c)

    return coloring


def convert_edge_coloring_schedule(edge_coloring, type="Z"):
    """
    Convert edge coloring to circuit schedule.

    Args:
        edge_coloring (List[tuple]): edge coloring tuples list for all edges (Hx or Hz)
        type (str, optional): Stabilizer measurement type. Defaults to 'Z'.

    Returns:
        schedule (List[Int]): stabilizer measurement circuit scheduling
    """
    # Group edges by color
    color_groups = defaultdict(list)

    if type == "Z":
        for edge, color in edge_coloring.items():
            color_groups[color].append(edge[::-1])
    elif type == "X":
        for edge, color in edge_coloring.items():
            color_groups[color].append(edge)
    else:
        raise ValueError(f"Invalid type '{type}'. Supported types: 'Z', 'X'.")

    schedule = [edges for _, edges in sorted(color_groups.items())]
    return schedule


def visualize_graph(graph, coloring):
    """Visualize the graph and edge coloring"""
    # Get the two sets of nodes in the bipartite graph
    left_nodes = {n for n, d in graph.nodes(data=True) if d.get("bipartite") == 0}
    right_nodes = {n for n, d in graph.nodes(data=True) if d.get("bipartite") == 1}

    # Set the y-coordinate of left nodes to 5, right nodes to 0
    pos = {}

    # Left nodes, y = 5, different x coordinates
    for idx, node in enumerate(left_nodes):  # Left nodes
        pos[node] = (idx, 5)  # Different x, fixed y = 5

    # Right nodes, y = 0, different x coordinates
    for idx, node in enumerate(right_nodes):  # Right nodes
        pos[node] = (idx, 0)  # Different x, fixed y = 0

    # Get edge colors
    edge_colors = [coloring[edge] for edge in graph.edges()]

    # Draw the graph
    nx.draw(
        graph,
        pos,
        with_labels=True,
        node_color="lightblue",
        edge_color=edge_colors,
        edge_cmap=plt.cm.rainbow,
        width=2,
    )

    plt.title("Bipartite Graph Coloring")
    plt.show()


def check_visitation(matrix_x, matrix_z, time_max):
    """
    Check if the visitation constraints are satisfiable using Z3.

    Parameters:
        H_X (list[list[int]]): mx x n matrix,
            where H_X[i][j] = 1 indicates X_i accesses d_j
        H_Z (list[list[int]]): mz x n matrix,
            where H_Z[i][j] = 1 indicates Z_i accesses d_j
        T_max (int): Maximum time TICKs

    Returns:
        dict or None:
        Returns a solution containing T_X and T_Z if satisfiable;
        otherwise, returns None.
    """

    n = len(matrix_x[0])  # number of data qubit
    mx = len(matrix_x)  # number of X_i
    mz = len(matrix_z)  # number of Z_i

    # print(f"n = {n}, mx = {mx}, mz = {mz}")

    s = cp_model.CpModel()

    X = [
        [[s.NewBoolVar(f"X_{i}_{j}_{k}") for k in range(time_max)] for j in range(n)]
        for i in range(mx)
    ]
    Z = [
        [[s.NewBoolVar(f"Z_{i}_{j}_{k}") for k in range(time_max)] for j in range(n)]
        for i in range(mz)
    ]

    T_X = [
        [s.NewIntVar(-1, time_max - 1, f"T_X_{i}_{j}") for j in range(n)]
        for i in range(mx)
    ]
    T_Z = [
        [s.NewIntVar(-1, time_max - 1, f"T_Z_{i}_{j}") for j in range(n)]
        for i in range(mz)
    ]

    # Constraint 1: sum_k X[i][j][k] = H_X[i][j]
    for i in range(mx):
        for j in range(n):
            if matrix_x[i][j] == 1:
                s.Add(sum(X[i][j][k] for k in range(time_max)) == 1)
            else:
                for k in range(time_max):
                    s.Add(X[i][j][k] == 0)

    # Constraint 2: sum_k Z[i][j][k] = H_Z[i][j]
    for i in range(mz):
        for j in range(n):
            if matrix_z[i][j] == 1:
                s.Add(sum(Z[i][j][k] for k in range(time_max)) == 1)
            else:
                for k in range(time_max):
                    s.Add(Z[i][j][k] == 0)

    # Constraint 3: for all j and k,
    # sum_i X[i][j][k] + sum_i Z[i][j][k] <= 1,
    # at most one access at d[j] at time k
    for j in range(n):
        for k in range(time_max):
            s.Add(
                sum(X[i][j][k] for i in range(mx)) + sum(Z[i][j][k] for i in range(mz))
                <= 1
            )

    # Constraint 4:
    # sum_j X[i][j][k] <= 1 and sum_j Z[i][j][k] <= 1
    # Each Xi/Zi can access at most one d at time k
    for i in range(mx):
        for k in range(time_max):
            s.Add(sum(X[i][j][k] for j in range(n)) <= 1)
    for i in range(mz):
        for k in range(time_max):
            s.Add(sum(Z[i][j][k] for j in range(n)) <= 1)

    # Constraint 5-A: T_X[i][j] = k iff X[i][j][k] = 1
    # Implemented via linear expression:
    # T_X = sum((k+1)*X) - 1 so that one-hot gives correct k, all-zero gives -1
    for i in range(mx):
        for j in range(n):
            s.Add(T_X[i][j] == sum((k + 1) * X[i][j][k] for k in range(time_max)) - 1)

    # Constraint 5-B: T_Z[i][j] = k iff Z[i][j][k] = 1
    for i in range(mz):
        for j in range(n):
            s.Add(T_Z[i][j] == sum((k + 1) * Z[i][j][k] for k in range(time_max)) - 1)

    # Constraint 6:
    # sum_k I(T_X[i][k] < T_Z[j][k]) %2 == 0
    # for all H_X[i][k] == H_Z[j][k]
    for x_i in range(mx):
        for z_j in range(mz):
            common = [k for k in range(n) if matrix_x[x_i][k] and matrix_z[z_j][k]]
            if not common:
                continue
            comps = []
            for k in common:
                b = s.NewBoolVar(f"cmp_x{x_i}_z{z_j}_k{k}")
                s.Add(T_X[x_i][k] < T_Z[z_j][k]).OnlyEnforceIf(b)
                s.Add(T_X[x_i][k] >= T_Z[z_j][k]).OnlyEnforceIf(b.Not())
                comps.append(b)
            # enforce even parity: sum(comps) == 2 * e
            e = s.NewIntVar(0, len(common) // 2, f"even_x{x_i}_z{z_j}")
            s.Add(sum(comps) == 2 * e)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 300
    status = solver.Solve(s)
    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        print(f"Perfect Solution for T_max = {time_max}:")
        result = {
            "T_X": [[solver.Value(T_X[i][j]) for j in range(n)] for i in range(mx)],
            "T_Z": [[solver.Value(T_Z[i][j]) for j in range(n)] for i in range(mz)],
        }
        # print(result)
        return result
    if status == cp_model.INFEASIBLE:
        print("No solution exists! (no timeout problem)")
        return None
    if status == cp_model.UNKNOWN:
        print("No solution found within time limit (timeout).")
        return None

    if status == cp_model.MODEL_INVALID:
        print("The model is invalid — check constraints/variables.")
        return None

    print("Error: Unexpected solver status!")
    return None
    # else:
    #     print("No solution")
    #     # print(solver.ResponseStats())
    #     return None


def check_visitation_cp_sat(matrix_x, matrix_z, t_max):
    """
    Check if a solution exists for the given T_max.

    Parameters:
        H_X (list[list[int]]): mx x n matrix,
            where H_X[i][j] = 1 indicates X_i accesses d_j
        H_Z (list[list[int]]): mz x n matrix,
            where H_Z[i][j] = 1 indicates Z_i accesses d_j
        T_max (int): Maximum time TICKs

    Returns:
        dict or None:
        Returns a solution containing T_X and T_Z if satisfiable;
        otherwise, returns None.
    """
    n = len(matrix_x[0])  # number of data qubit
    mx = len(matrix_x)  # number of X_i
    mz = len(matrix_z)  # number of Z_i

    model = cp_model.CpModel()

    X = [
        [[model.NewBoolVar(f"X_{i}_{j}_{k}") for k in range(t_max)] for j in range(n)]
        for i in range(mx)
    ]
    Z = [
        [[model.NewBoolVar(f"Z_{i}_{j}_{k}") for k in range(t_max)] for j in range(n)]
        for i in range(mz)
    ]

    T_X = [
        [model.NewIntVar(-1, t_max - 1, f"T_X_{i}_{j}") for j in range(n)]
        for i in range(mx)
    ]
    T_Z = [
        [model.NewIntVar(-1, t_max - 1, f"T_Z_{i}_{j}") for j in range(n)]
        for i in range(mz)
    ]

    # Constraint 1: sum_k X[i][j][k] = H_X[i][j]
    for i in range(mx):
        for j in range(n):
            if matrix_x[i][j] == 1:
                model.Add(sum(X[i][j][k] for k in range(t_max)) == 1)
            else:
                for k in range(t_max):
                    model.Add(X[i][j][k] == 0)

    # Constraint 2: sum_k Z[i][j][k] = H_Z[i][j]
    for i in range(mz):
        for j in range(n):
            if matrix_z[i][j] == 1:
                model.Add(sum(Z[i][j][k] for k in range(t_max)) == 1)
            else:
                for k in range(t_max):
                    model.Add(Z[i][j][k] == 0)

    # Constraint 3: for all j and k,
    # sum_i X[i][j][k] + sum_i Z[i][j][k] <= 1,
    # at most one access at d[j] at time k
    for j in range(n):
        for k in range(t_max):
            model.Add(
                sum(X[i][j][k] for i in range(mx)) + sum(Z[i][j][k] for i in range(mz))
                <= 1
            )

    # Constraint 4:
    # sum_j X[i][j][k] <= 1 and sum_j Z[i][j][k] <= 1
    # Each Xi/Zi can access at most one d at time k
    for i in range(mx):
        for k in range(t_max):
            model.Add(sum(X[i][j][k] for j in range(n)) <= 1)
    for i in range(mz):
        for k in range(t_max):
            model.Add(sum(Z[i][j][k] for j in range(n)) <= 1)

    # Constraint 5-A: T_X[i][j] = k iff X[i][j][k] = 1
    # Implemented via linear expression:
    # T_X = sum((k+1)*X) - 1 so that one-hot gives correct k, all-zero gives -1
    for i in range(mx):
        for j in range(n):
            model.Add(T_X[i][j] == sum((k + 1) * X[i][j][k] for k in range(t_max)) - 1)

    # Constraint 5-B: T_Z[i][j] = k iff Z[i][j][k] = 1
    for i in range(mz):
        for j in range(n):
            model.Add(T_Z[i][j] == sum((k + 1) * Z[i][j][k] for k in range(t_max)) - 1)

    # Constraint 6:
    # sum_k I(T_X[i][k] < T_Z[j][k]) %2 == 0
    # for all H_X[i][k] == H_Z[j][k]
    for x_i in range(mx):
        for z_j in range(mz):
            common = [k for k in range(n) if matrix_x[x_i][k] and matrix_z[z_j][k]]
            if not common:
                continue
            comps = []
            for k in common:
                b = model.NewBoolVar(f"cmp_x{x_i}_z{z_j}_k{k}")
                model.Add(T_X[x_i][k] < T_Z[z_j][k]).OnlyEnforceIf(b)
                model.Add(T_X[x_i][k] >= T_Z[z_j][k]).OnlyEnforceIf(b.Not())
                comps.append(b)
            # enforce even parity: sum(comps) == 2 * e
            e = model.NewIntVar(0, len(common) // 2, f"even_x{x_i}_z{z_j}")
            model.Add(sum(comps) == 2 * e)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 2 * 3600
    status = solver.Solve(model)
    if status in (cp_model.OPTIMAL, status == cp_model.FEASIBLE):
        print(f"Perfect Solution for T_max = {t_max}:")
        result = {
            "T_X": [[solver.Value(T_X[i][j]) for j in range(n)] for i in range(mx)],
            "T_Z": [[solver.Value(T_Z[i][j]) for j in range(n)] for i in range(mz)],
        }
        # print(result)
        return result
    if status == cp_model.INFEASIBLE:
        print("No solution exists! (no timeout problem)")
        return None
    if status == cp_model.UNKNOWN:
        print("No solution found within time limit (timeout).")
        return None

    if status == cp_model.MODEL_INVALID:
        print("The model is invalid — check constraints/variables.")
        return None

    print("Error: Unexpected solver status!")
    return None
    # else:
    #     print("No solution")
    #     # print(solver.ResponseStats())
    #     return None


def find_minimal_t_max(
    matrix_x, matrix_z, start_t_max=1, max_attempts=20, cp_sat=False
):
    """
    Find the minimal T_max that satisfies the visitation constraints.

    Parameters:
        H_X (list[list[int]]): n x p matrix
        H_Z (list[list[int]]): m x p matrix
        start_T_max (int): Initial value of T_max
        max_attempts (int): Maximum number of attempts

    Returns:
        dict:
        Contains the minimal T_max and its corresponding solution,
        or None if no solution is found.
    """
    t_max = start_t_max
    for _ in range(max_attempts):
        print(f"Attempting T_max = {t_max}...")
        if cp_sat:
            result = check_visitation_cp_sat(matrix_x, matrix_z, t_max)
        else:
            result = check_visitation(matrix_x, matrix_z, t_max)
        if result:
            return {"max_time": t_max, "T_X": result["T_X"], "T_Z": result["T_Z"]}
        t_max += 1

    return None


def max_row_column_weight(matrix):
    """
    Calculate the maximum weight of row vectors
    and column vectors in a 0/1 matrix.
    The weight is the number of 1's in the vector.

    Args:
    - matrix (numpy.ndarray): A 0/1 matrix (numpy array).

    Returns:
    - max_row_weight (int): Maximum weight among rows.
    - max_col_weight (int): Maximum weight among columns.
    """
    # Calculate row weights (number of 1's in each row)
    row_weights = np.sum(matrix, axis=1)
    max_row_weight = np.max(row_weights)

    # Calculate column weights (number of 1's in each column)
    col_weights = np.sum(matrix, axis=0)
    max_col_weight = np.max(col_weights)

    return max_row_weight, max_col_weight


def convert_smt_schedule(
    time_x, time_z, ancilla_qubits_x, ancilla_qubits_z, data_qubits
):
    """
    Convert the smt results to time scheduling arrays

    Args:
        TX (List[Int]): Time TICKs for X stabilizer measurement
        TZ (List[Int]): Time TICKs for Z stabilizer measurement
        ancilla_qubits_x (List[Int]): X ancilla qubits list
        ancilla_qubits_z (List[Int]): Z ancilla qubits list
        data_qubits (List[Int]): data qubits list

    Returns:
        depth (Int): circuit depth, which equals to Tmax + 1
        schedule_x (List[Int]): X stabilizer measurement circuit scheduling
        schedule_z (List[Int]): Z stabilizer measurement circuit scheduling
    """
    max_value_tx = max(max(row) for row in time_x)
    max_value_tz = max(max(row) for row in time_z)
    t_max = max(max_value_tx, max_value_tz)
    schedule_x = [[] for _ in range(t_max + 1)]
    schedule_z = [[] for _ in range(t_max + 1)]

    for idx, ancilla_qubit_x in enumerate(ancilla_qubits_x):
        tx_i = time_x[idx]
        for j, k in enumerate(tx_i):
            if k == -1:
                pass
            else:
                schedule_x[k].append((ancilla_qubit_x, data_qubits[j]))

    for idx, ancilla_qubit_z in enumerate(ancilla_qubits_z):
        tz_i = time_z[idx]
        for j, k in enumerate(tz_i):
            if k == -1:
                pass
            else:
                schedule_z[k].append((data_qubits[j], ancilla_qubit_z))
    depth = t_max + 1

    return depth, schedule_x, schedule_z
