# Automated Syndrome Measurement Circuit Compiler
from neat.grid import AtomLocations
from neat.scheduler import ScheduleInfo
import argparse
import json
from datetime import datetime
from pathlib import Path
from dataclasses import asdict

from loguru import logger
from qldpc import codes

from neat.auto_atom_compiler import AutoAtomCompiler
from neat.decoder import AtomDecoderConfig

from neat.calibration.rydberg_error_model import RydbergErrorModel

if __name__ == "__main__":
    # Command-line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true", help="Save experimental data")
    parser.add_argument(
        "--load-run",
        type=Path,
        default=None,
        help="Load a previously compiled schedule and atom locations",
    )
    parser.add_argument("--applied-control", type=float, default=0.0)
    parser.add_argument("--optimal-control", type=float, default=0.0)

    args = parser.parse_args()

    # Experiment parameters
    distance = 3
    shots = 10000
    num_runs = 5

    config = AtomDecoderConfig(matching_decode=True)

    config.rydberg_model = RydbergErrorModel(
        baseline_error=config.error_2q,
        applied_control=args.applied_control,
        optimal_control=args.optimal_control,
    )

    # Set up logging and experiment directory
    logger.remove()

    if args.save:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")

        repo_root = Path(__file__).resolve().parent.parent
        run_dir = repo_root / "runs" / f"{timestamp}_d{distance}"
        run_dir.mkdir(parents=True, exist_ok=False)

        logger.add(run_dir / "execution.log", level="INFO")

    # Compile surface code
    qecc = codes.SurfaceCode(distance, distance)
    compiler = AutoAtomCompiler(qecc)

    if args.load_run is not None:
        schedule = ScheduleInfo.from_json_file(args.load_run / "schedule.json")

        locs = AtomLocations.from_json_file(args.load_run / "locations.json")

        print(f"Loaded compilation from: {args.load_run}")

    else:
        print("Generating new compilation...")
        schedule, locs = compiler.compile_map_with_visit()

    # Save compilation and configuration
    if args.save:
        schedule.to_json_file(run_dir / "schedule.json")
        locs.to_json_file(run_dir / "locations.json")

        with open(run_dir / "config.json", "w") as f:
            json.dump(
                {
                    "distance": distance,
                    "source_run": (
                        str(args.load_run.resolve())
                        if args.load_run is not None
                        else None
                    ),
                    "shots": shots,
                    "num_runs": num_runs,
                    "decoder_config": asdict(config),
                    "t2": config.t2,
                },
                f,
                indent=4,
            )

    print("Applied control:", config.rydberg_model.applied_control)
    print("Optimal control:", config.rydberg_model.optimal_control)
    print("Effective 2q error:", config.rydberg_model.two_qubit_error())
    # Build simulation circuit
    compiler.simulate(schedule, locs, decoder_config=config)

    results = []

    # Decode the same compiled circuit multiple times
    for i in range(num_runs):
        # Optional detector data output
        detector_output = run_dir / f"detectors_run_{i + 1}.npz" if args.save else None

        wer, ler, wer_std, ler_std = compiler.decoder(
            shots=shots,
            detector_output=detector_output,
        )

        print(f"\nRun {i + 1}:")
        print("WER:", wer)
        print("LER:", ler)
        print("LER Std:", ler_std)

        results.append(
            {
                "run": i + 1,
                "wer": float(wer),
                "ler": float(ler),
                "wer_std": float(wer_std),
                "ler_std": float(ler_std),
            }
        )

    # Calculate average error rates
    mean_ler = sum(r["ler"] for r in results) / num_runs
    mean_wer = sum(r["wer"] for r in results) / num_runs

    print(f"\nMean LER: {mean_ler:.6f}")
    print(f"Mean WER: {mean_wer:.6f}")

    # Save simulation results
    if args.save:
        with open(run_dir / "results.json", "w") as f:
            json.dump(
                {
                    "mean_ler": mean_ler,
                    "mean_wer": mean_wer,
                    "individual_runs": results,
                },
                f,
                indent=4,
            )

        print(f"\nResults saved to: {run_dir}")
