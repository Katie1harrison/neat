# Automated Syndrome Measurement Circuit Compiler

from datetime import datetime
import argparse
import json
from pathlib import Path
from dataclasses import asdict

from loguru import logger
from qldpc import codes
from sympy import symbols

from neat.auto_atom_compiler import AutoAtomCompiler

if __name__ == "__main__":
    # Command-line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    # Experiment parameters
    distance = 3
    shots = 10000
    num_runs = 5

    config = AtomDecoderConfig(matching_decode=True)

    # qecc = hgp_code
    logger.remove()
    if args.save:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")

        repo_root = Path(__file__).resolve().parent.parent
        run_dir = repo_root / "runs" / f"{timestamp}_d{distance}"
        run_dir.mkdir(parents=True, exist_ok=False)

        logger.add(run_dir / "execution.log", level="INFO")

    qecc = codes.SurfaceCode(distance, distance)

    compiler = AutoAtomCompiler(qecc)
    schedule, locs = compiler.compile_map_with_visit()
    # Save compilation and configuration
    if args.save:
        schedule.to_json_file(run_dir / "schedule.json")
        locs.to_json_file(run_dir / "locations.json")

        with open(run_dir / "config.json", "w") as f:
            json.dump(
                {
                    "distance": distance,
                    "shots": shots,
                    "num_runs": num_runs,
                    "decoder_config": asdict(config),
                    "t2": config.t2,
                },
                f,
                indent=4,
            )

    # Build simulation circuit
    compiler.simulate(schedule, locs, decoder_config=config)

    results = []

    for i in range(num_runs):
        detector_output = run_dir / f"detectors_run_{i + 1}.npz" if args.save else None

        wer, ler, wer_std, ler_std = compiler.decoder(
            shots=shots,
            detector_output=detector_output,
        )

    # Save simulation results
    if args.save:
        with open(run_dir / "results.json", "w") as f:
            json.dump(results, f, indent=4)

        print(f"Results saved to: {run_dir}")
