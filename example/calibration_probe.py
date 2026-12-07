import argparse
import json
from pathlib import Path
from datetime import datetime

import numpy as np
from loguru import logger
from qldpc import codes

from neat.grid import AtomLocations
from neat.scheduler import ScheduleInfo
from neat.auto_atom_compiler import AutoAtomCompiler
from neat.decoder import AtomDecoderConfig

from neat.calibration.rydberg_controls import RydbergControls
from neat.calibration.vector_drift_model import VectorDriftModel
from neat.calibration.coupled_rydberg_error_model import (
    CoupledRydbergErrorModel,
)
from neat.calibration.execution_timing import memory_shot_time

from tempfile import TemporaryDirectory

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--load-run", type=Path, required=True)
    parser.add_argument("--drift-time", type=float, default=250.0)
    parser.add_argument("--drift-amplitude", type=float, default=10.0)
    parser.add_argument("--probe-strength", type=float, default=5.0)
    parser.add_argument("--shots", type=int, default=5000)
    parser.add_argument("--save", action="store_true")

    args = parser.parse_args()

    if args.probe_strength <= 0 or args.shots < 2:
        parser.error("Invalid probe strength or shot count")

    logger.remove()

    # Experiment parameters
    distance = 3
    shots = args.shots
    probe_strength = args.probe_strength

    parameter_names = [
        "power_420",
        "power_1015",
        "detuning",
    ]

    # Initialize drift model
    drift = VectorDriftModel(
        num_sites=1,
        global_amplitude=args.drift_amplitude,
        local_amplitude=0.0,
        drift_frequency=0.001,
        seed=42,
    )

    # Keep optimal controls fixed during gradient acquisition
    optimal_controls = drift.global_drift(args.drift_time)

    # Current operating point
    applied_controls = np.zeros(3)

    model = CoupledRydbergErrorModel(
        applied_controls=RydbergControls.from_array(applied_controls)
    )

    config = AtomDecoderConfig(
        matching_decode=True,
        coupled_rydberg_model=model,
        rydberg_optimal_controls=tuple(float(x) for x in optimal_controls),
    )

    # Load existing compilation
    qecc = codes.SurfaceCode(distance, distance)
    compiler = AutoAtomCompiler(qecc)

    schedule = ScheduleInfo.from_json_file(args.load_run / "schedule.json")

    locs = AtomLocations.from_json_file(args.load_run / "locations.json")

    # Create experiment directory
    if args.save:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")

        repo_root = Path(__file__).resolve().parent.parent
        run_dir = repo_root / "runs" / f"{timestamp}_probe_d3"
        run_dir.mkdir(parents=True)

    else:
        temp_dir = TemporaryDirectory()
        run_dir = Path(temp_dir.name)

    shot_time = float(memory_shot_time(locs, config))

    print("Applied controls:", applied_controls)
    print("Optimal controls:", optimal_controls)
    print("Probe strength:", probe_strength)

    gradient = np.zeros(3)
    gradient_std = np.zeros(3)

    results = []

    # Probe each control parameter independently
    for i, parameter in enumerate(parameter_names):
        probe_results = {}

        for sign in [1, -1]:
            # Perturb only the selected parameter
            probe_controls = applied_controls.copy()
            probe_controls[i] += sign * probe_strength

            model.applied_controls = RydbergControls.from_array(probe_controls)

            # Rebuild Stim circuit with perturbed controls
            compiler.simulate(
                schedule,
                locs,
                decoder_config=config,
            )

            polarity = "positive" if sign == 1 else "negative"

            detector_output = run_dir / f"{parameter}_{polarity}.npz"

            wer, ler, wer_std, ler_std = compiler.decoder(
                shots=shots,
                detector_output=detector_output,
            )

            # Calculate calibration cost from detector data
            with np.load(detector_output) as data:
                detectors = data["detectors"]

            cost = float(detectors.mean())

            # Estimate uncertainty using independent shots
            shot_costs = detectors.mean(axis=1)

            cost_std = float(shot_costs.std(ddof=1) / np.sqrt(shots))

            physical_error = float(model.two_qubit_errors(optimal_controls))

            probe_results[polarity] = {
                "controls": probe_controls.tolist(),
                "cost": cost,
                "cost_std": cost_std,
                "ler": float(ler),
                "physical_error": physical_error,
            }

        # Central finite-difference gradient
        positive = probe_results["positive"]
        negative = probe_results["negative"]

        gradient[i] = (positive["cost"] - negative["cost"]) / (2 * probe_strength)

        gradient_std[i] = np.sqrt(
            positive["cost_std"] ** 2 + negative["cost_std"] ** 2
        ) / (2 * probe_strength)

        results.append(
            {
                "parameter": parameter,
                "positive": positive,
                "negative": negative,
                "gradient": float(gradient[i]),
                "gradient_std": float(gradient_std[i]),
            }
        )

        print(f"\nParameter: {parameter}")
        print("Positive cost:", positive["cost"])
        print("Negative cost:", negative["cost"])
        print("Gradient:", gradient[i])
        print("Gradient uncertainty:", gradient_std[i])

    # Restore the original applied controls
    model.applied_controls = RydbergControls.from_array(applied_controls)

    compiler.simulate(schedule, locs, decoder_config=config)

    total_shots = 2 * len(parameter_names) * shots
    acquisition_time = total_shots * shot_time

    print("\nEstimated gradient:", gradient)
    print("Gradient uncertainty:", gradient_std)
    print("Total shots:", total_shots)
    print("Modeled acquisition time:", acquisition_time)

    with open(run_dir / "results.json", "w") as f:
        json.dump(
            {
                "source_run": str(args.load_run.resolve()),
                "distance": distance,
                "drift_time": args.drift_time,
                "drift_amplitude": args.drift_amplitude,
                "drift_frequency": 0.001,
                "drift_seed": 42,
                "probe_strength": probe_strength,
                "applied_controls": applied_controls.tolist(),
                "optimal_controls": optimal_controls.tolist(),
                "shots_per_probe": shots,
                "total_shots": total_shots,
                "shot_time": shot_time,
                "acquisition_time": acquisition_time,
                "gradient": gradient.tolist(),
                "gradient_std": gradient_std.tolist(),
                "individual_probes": results,
            },
            f,
            indent=4,
        )

    if args.save:
        print("Results saved to:", run_dir)
    else:
        temp_dir.cleanup()
