from neat.auto_atom_compiler import AutoAtomCompiler
from neat.grid import Bounds, AtomLocations
from neat.scheduler import ScheduleInfo, VisitationResult
from loguru import logger
from pathlib import Path
from qiskit import qasm2
from qldpc import codes
import csv

RESULT_FILE = Path("decoder.csv")
res = Path("res")
simulate_time = 100000

# prepare CSV (write header if new)
need_header = not RESULT_FILE.exists()
# open once; flush after every write so file updates immediately
with RESULT_FILE.open("a", newline="") as f:
    writer = csv.writer(f)
    if need_header:
        writer.writerow(
            ["code name", "wer", "ler", "wer_std", "ler_std"]
        )
        f.flush()

for d in [3,5,7,9,11,13,15,17,19,21]:
    code = codes.SurfaceCode(d,d)
    folder = Path(f"{code.name}_{d}")
    locs_path = Path(f"res/{code.name}_{d}/locations.json")
    visit_path = Path(f"res/{code.name}_{d}/schedule.json")

    model = AutoAtomCompiler(code=code)
    _,_, d = code.get_code_params()
    if not locs_path.exists():
        continue
    else:
        print(code.name)
        locs = AtomLocations.from_json_file(locs_path)
        schedule = ScheduleInfo.from_json_file(visit_path)
        model.simulate(schedule_info=schedule, atom_visit_locations= locs)
        model.update_simulate_config(repeat_time = d*10)
        model.update_simulate_config(matching_decode=True)
        res = model.decoder(simulate_time)
        
        with RESULT_FILE.open("a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [f"{code.name}_{d}", res[0], res[1], res[2], res[3]]
            )
            f.flush()
        