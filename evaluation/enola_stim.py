from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Any

import json
from loguru import logger

from codes import REGISTRY
from neat.auto_atom_compiler import AutoAtomCompiler
from neat.grid import AtomLocations
from neat.scheduler import CodeLayout
import csv


Coord = Tuple[int, int]
logger.remove()
RESULT_FILE = Path("decoder_enola.csv")
res = Path("res")
simulate_time = 1_000_000
        
def extract_layer_coords(layer_qubits: Iterable[Dict[str, Any]]) -> List[Coord]:
    """Convert list of {'x': int, 'y': int} dicts into list of (x, y) tuples."""
    return [(loc["x"], loc["y"]) for loc in layer_qubits]


def parse_qubit_loc(layout: CodeLayout, qubit_locs: List[Coord]) -> Tuple[List[Coord], List[Coord], List[Coord]]:
    """Split a full qubit location list into data / X ancilla / Z ancilla locations."""
    data_locs: List[Coord] = []
    x_locs: List[Coord] = []
    z_locs: List[Coord] = []

    for q, (x, y) in enumerate(qubit_locs):
        if q in layout.data_qubits:
            data_locs.append((x, y))
        elif q in layout.x_ancillas:
            x_locs.append((x, y))
        elif q in layout.z_ancillas:
            z_locs.append((x, y))
        else:
            raise ValueError(f"Qubit index {q} not found in layout.")

    assert len(data_locs) == layout.num_data
    assert len(x_locs) == layout.num_x_ancilla
    assert len(z_locs) == layout.num_z_ancilla

    return data_locs, x_locs, z_locs


def process_code(code_name: str, code_func) -> None:
    enola_path = Path(f"res/{code_name}/enola_data_list.json")
    if not enola_path.exists():
        logger.info("Skip {code} (no enola_data_list.json).", code=code_name)
        return

    # Instantiate code and compiler once
    code = code_func()
    model = AutoAtomCompiler(code=code)

    with enola_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    layout = model.layout

    data_locs: List[List[Coord]] = [[] for _ in range(layout.num_data)]
    x_locs: List[List[Coord]] = [[] for _ in range(layout.num_x_ancilla)]
    z_locs: List[List[Coord]] = [[] for _ in range(layout.num_z_ancilla)]
    light: List[bool] = []

    for layer in data:
        for item in layer["layers"]:
            all_qubit_coords = extract_layer_coords(item["qubits"])
            data_coords, x_coords, z_coords = parse_qubit_loc(layout, all_qubit_coords)

            for idx, coord in enumerate(data_coords):
                data_locs[idx].append(coord)
            for idx, coord in enumerate(x_coords):
                x_locs[idx].append(coord)
            for idx, coord in enumerate(z_coords):
                z_locs[idx].append(coord)

            light.append(bool(item["gates"]))

    locs = AtomLocations(
        data_locations=data_locs,
        x_visit_locations=x_locs,
        z_visit_locations=z_locs,
        light=light,
    )

    visit = locs.to_visit()
    schedule = visit.to_schedule(layout)

    # Use the same code instance to get params
    move_edges = [locs.moved_edges(t) for t in range(locs.stage_num-1)]
    move_times = sum([1 for edges in move_edges if len(edges) > 0])
    total_distance = sum([edge.distance() for edges in move_edges for edge in edges])
    print(f"{code_name} & {move_times} & {total_distance} \\\\")
    model.update_simulate_config(repeat_time=code.get_code_params()[2])
    if "SurfaceCode" in code.name:
            model.update_simulate_config(matching_decode=True)
            
    model.simulate(schedule_info=schedule, atom_visit_locations=locs)

    result = model.decoder(simulate_time, 64)
    print(f"{code_name}: {result}")
    with RESULT_FILE.open("a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([code_name, result[0], result[1], result[2], result[3]])
        f.flush()


def main() -> None:
    # prepare CSV (write header if new)
    need_header = not RESULT_FILE.exists()
    # open once; flush after every write so file updates immediately
    with RESULT_FILE.open("a", newline="") as f:
        writer = csv.writer(f)
        if need_header:
            writer.writerow(["code name", "wer", "ler", "wer_std", "ler_std"])
            f.flush()
    for code_name in ["color_3d", "SteaneCode"]:
        code_func = REGISTRY.get(code_name)
        process_code(code_name, code_func)


if __name__ == "__main__":
    main()
