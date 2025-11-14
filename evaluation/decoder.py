from neat.auto_atom_compiler import AutoAtomCompiler
from neat.grid import Bounds, AtomLocations
from neat.scheduler import ScheduleInfo, VisitationResult
from loguru import logger
from pathlib import Path
from qiskit import qasm2
from codes import REGISTRY
import csv

RESULT_FILE = Path("decoder_neat.csv")
res = Path("res")
simulate_time = 1_000_000

# prepare CSV (write header if new)
need_header = not RESULT_FILE.exists()
# open once; flush after every write so file updates immediately
with RESULT_FILE.open("a", newline="") as f:
    writer = csv.writer(f)
    if need_header:
        writer.writerow(["code name", "wer", "ler", "wer_std", "ler_std"])
        f.flush()

for code_name in ["SurfaceCode_13", "HGP_7", "HGP_13", "color_3d", "C4Code", "C6Code"]:
    code_func = REGISTRY.get(code_name)
    code = code_func()
    locs_path = Path(f"res/{code_name}/locations.json")
    schedule_path = Path(f"res/{code_name}/schedule.json")

    model = AutoAtomCompiler(code=code)
    _, _, d = code.get_code_params()
    if not locs_path.exists():
        continue
    else:
        print(code_name)
        logger.info(f"Processing {code_name}...")
        logger.info(f"Loading locations from {locs_path}")
        logger.info(f"Loading schedule from {schedule_path}")
        locs = AtomLocations.from_json_file(locs_path)
        schedule = ScheduleInfo.from_json_file(schedule_path)
        model.update_simulate_config(repeat_time=d)
        
        if "SurfaceCode" in code_name:
            model.update_simulate_config(matching_decode=True)
            
        model.simulate(schedule_info=schedule, atom_visit_locations=locs)
        res = model.decoder(simulate_time, 64)

        with RESULT_FILE.open("a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([f"{code_name}", res[0], res[1], res[2], res[3]])
            f.flush()
