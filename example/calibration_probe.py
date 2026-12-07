import argparse
import json
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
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

from neat.calibration.adam_optimizer import AdamOptimizer
from neat.calibration.execution_timing import (
    ExecutionClock,
    CalibrationTiming,
    memory_shot_time,
)

from tempfile import TemporaryDirectory

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--load-run", type=Path, required=True)
    parser.add_argument("--drift-time", type=float, default=250.0)
    parser.add_argument("--drift-amplitude", type=float, default=10.0)
    parser.add_argument("--probe-strength", type=float, default=5.0)
    parser.add_argument("--shots", type=int, default=5000)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=0.5)
    parser.add_argument("--eval-runs", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--advance-time", action="store_true")
    parser.add_argument("--no-calibration", action="store_true")
    parser.add_argument("--amplification-depth", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--distance", type=int, default=3)

    args = parser.parse_args()

    depth = args.amplification_depth

    if depth < 1 or depth % 2 == 0:
        parser.error("Amplification depth must be positive and odd")

    if args.probe_strength <= 0 or args.shots < 2:
        parser.error("Invalid probe strength or shot count")

    if args.eval_runs < 1 or args.iterations < 1:
        parser.error("Evaluation runs and iterations must be positive")

    if args.rounds < 2:
        parser.error("At least two rounds are required")

    logger.remove()

    # Experiment parameters
    distance = args.distance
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

    # Initial optimal controls (fixed only when --advance-time is disabled)
    optimal_controls = drift.global_drift(args.drift_time)

    # Current operating point
    applied_controls = np.zeros(3)

    model = CoupledRydbergErrorModel(
        applied_controls=RydbergControls.from_array(applied_controls)
    )

    config = AtomDecoderConfig(
        repeat_time=args.rounds - 1,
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
        run_dir = repo_root / "runs" / f"{timestamp}_probe_d{distance}"
        run_dir.mkdir(parents=True)

    else:
        temp_dir = TemporaryDirectory()
        run_dir = Path(temp_dir.name)

    shot_time = float(memory_shot_time(locs, config))
    clock = ExecutionClock(elapsed_time=args.drift_time)
    calibration_timing = CalibrationTiming()

    print("Applied controls:", applied_controls)
    print("Optimal controls:", optimal_controls)
    print("Probe strength:", probe_strength)

    def run_batch(controls, detector_output, amplification_depth=1):

        config.amplification_depth = amplification_depth
        batch_shot_time = float(memory_shot_time(locs, config))
        batch_start = clock.elapsed_time
        batch_duration = shots * batch_shot_time
        batch_midpoint = batch_start + batch_duration / 2

        # Choose when to evaluate hardware drift
        drift_time = batch_midpoint if args.advance_time else args.drift_time

        current_optimal = drift.global_drift(drift_time)

        config.rydberg_optimal_controls = tuple(float(x) for x in current_optimal)

        model.applied_controls = RydbergControls.from_array(controls)

        physical_error = float(model.two_qubit_errors(current_optimal))

        compiler.simulate(
            schedule,
            locs,
            decoder_config=config,
        )

        wer, ler, wer_std, ler_std = compiler.decoder(
            shots=shots,
            detector_output=detector_output,
        )

        with np.load(detector_output) as data:
            detectors = data["detectors"]

        shot_costs = detectors.mean(axis=1)

        clock.advance_batch(shots, batch_shot_time)

        return {
            "controls": controls.tolist(),
            "optimal_controls": current_optimal.tolist(),
            "cost": float(detectors.mean()),
            "cost_std": float(shot_costs.std(ddof=1) / np.sqrt(shots)),
            "physical_error": physical_error,
            "ler": float(ler),
            "wer": float(wer),
            "batch_start": batch_start,
            "batch_midpoint": batch_midpoint,
            "batch_end": clock.elapsed_time,
            "drift_evaluation_time": drift_time,
            "amplification_depth": amplification_depth,
            "shot_time": batch_shot_time,
            "batch_duration": batch_duration,
        }

    # Evaluate ordinary operation without probing
    def evaluate_controls(controls, label):

        batches = []

        for i in range(args.eval_runs):
            detector_output = run_dir / f"{label}_{i + 1}.npz"

            batch = run_batch(
                controls,
                detector_output,
            )

            batches.append(batch)

        return {
            "controls": controls.tolist(),
            "physical_error": float(np.mean([b["physical_error"] for b in batches])),
            "detector_cost": float(np.mean([b["cost"] for b in batches])),
            "ler": float(np.mean([b["ler"] for b in batches])),
            "start_time": batches[0]["batch_start"],
            "end_time": batches[-1]["batch_end"],
            "evaluation_batches": batches,
        }

    # Initialize Adam once and preserve its state
    optimizer = AdamOptimizer(
        num_parameters=3,
        learning_rate=args.learning_rate,
    )

    history = []

    # Evaluate initial uncalibrated performance
    before = evaluate_controls(applied_controls, "initial")

    history.append(
        {
            "iteration": 0,
            **before,
        }
    )

    for iteration in range(1, args.iterations + 1):
        print(f"\n===== ITERATION {iteration} =====")

        if args.no_calibration:
            # Run ordinary operations instead of calibration probes
            background_batches = []

            for i in range(2 * len(parameter_names)):
                batch = run_batch(
                    applied_controls,
                    run_dir / f"background_{iteration}_{i}.npz",
                )

                background_batches.append(batch)

            evaluation = evaluate_controls(
                applied_controls,
                f"iteration_{iteration}",
            )

            history.append(
                {
                    "iteration": iteration,
                    "background_batches": background_batches,
                    **evaluation,
                }
            )

            continue

        gradient = np.zeros(3)
        gradient_std = np.zeros(3)

        controls_before = applied_controls.copy()
        results = []

        # Probe each control parameter
        for i, parameter in enumerate(parameter_names):
            probe_results = {}

            for sign in [1, -1]:
                probe_controls = applied_controls.copy()
                probe_controls[i] += sign * probe_strength / depth

                polarity = "positive" if sign == 1 else "negative"

                detector_output = (
                    run_dir / f"iter_{iteration}_{parameter}_{polarity}.npz"
                )

                probe_results[polarity] = run_batch(
                    probe_controls,
                    detector_output,
                    amplification_depth=depth,
                )

            positive = probe_results["positive"]
            negative = probe_results["negative"]

            gradient[i] = (positive["cost"] - negative["cost"]) / (
                2 * probe_strength * depth
            )

            gradient_std[i] = np.sqrt(
                positive["cost_std"] ** 2 + negative["cost_std"] ** 2
            ) / (2 * probe_strength * depth)

            results.append(
                {
                    "parameter": parameter,
                    "positive": positive,
                    "negative": negative,
                    "gradient": float(gradient[i]),
                    "gradient_std": float(gradient_std[i]),
                }
            )

        update_time = clock.elapsed_time

        current_optimal = drift.global_drift(
            update_time if args.advance_time else args.drift_time
        )

        model.applied_controls = RydbergControls.from_array(applied_controls)

        error_before_update = float(model.two_qubit_errors(current_optimal))

        # Update the current controls using Adam
        applied_controls = optimizer.step(
            applied_controls,
            gradient,
        )

        model.applied_controls = RydbergControls.from_array(applied_controls)
        error_after_update = float(model.two_qubit_errors(current_optimal))

        print("Control update time:", update_time)
        print("Physical error before update:", error_before_update)
        print("Physical error after update:", error_after_update)

        # Evaluate the corrected controls
        evaluation = evaluate_controls(
            applied_controls,
            f"iteration_{iteration}",
        )

        history.append(
            {
                "iteration": iteration,
                "controls_before": controls_before.tolist(),
                "gradient": gradient.tolist(),
                "gradient_std": gradient_std.tolist(),
                "probes": results,
                "update_time": update_time,
                "error_before_update": error_before_update,
                "error_after_update": error_after_update,
                **evaluation,
            }
        )

        print("\nGradient:", gradient)
        print("Gradient uncertainty:", gradient_std)
        print("Updated controls:", applied_controls)
        print("Physical error:", evaluation["physical_error"])
        print("Detector cost:", evaluation["detector_cost"])
        print("LER:", evaluation["ler"])

    # Calculate experiment overhead
    calibration_shots = args.iterations * 2 * len(parameter_names) * shots

    total_probe_shots = 0 if args.no_calibration else calibration_shots

    total_background_shots = calibration_shots if args.no_calibration else 0

    total_eval_shots = (args.iterations + 1) * args.eval_runs * shots

    total_shots = total_probe_shots + total_background_shots + total_eval_shots

    probe_acquisition_time = sum(
        probe[polarity]["batch_duration"]
        for entry in history
        for probe in entry.get("probes", [])
        for polarity in ["positive", "negative"]
    )

    total_duration = clock.elapsed_time - args.drift_time

    print("\n===== CALIBRATION SUMMARY =====")

    for entry in history:
        print(
            f"Iteration {entry['iteration']}: "
            f"t={entry['end_time']:.2f}s, "
            f"p2q={entry['physical_error']:.8f}, "
            f"cost={entry['detector_cost']:.6f}, "
            f"LER={entry['ler']:.6f}"
        )

    print("\nFinal applied controls:", applied_controls)
    final_optimal_controls = drift.global_drift(
        clock.elapsed_time if args.advance_time else args.drift_time
    )
    print("Final optimal controls:", final_optimal_controls)

    print("Total probe shots:", total_probe_shots)
    print("Total evaluation shots:", total_eval_shots)
    print("Total shots:", total_shots)
    print("Total background shots:", total_background_shots)

    print("Amplification depth:", depth)
    print("Probe acquisition time:", probe_acquisition_time)
    print("Total modeled duration:", total_duration)

    if args.save:
        with open(run_dir / "results.json", "w") as f:
            json.dump(
                {
                    "source_run": str(args.load_run.resolve()),
                    "distance": distance,
                    "drift_time": args.drift_time,
                    "drift_amplitude": args.drift_amplitude,
                    "drift_frequency": 0.001,
                    "drift_seed": 42,
                    "optimal_controls": optimal_controls.tolist(),
                    "final_optimal_controls": final_optimal_controls.tolist(),
                    "learning_rate": args.learning_rate,
                    "beta1": optimizer.beta1,
                    "beta2": optimizer.beta2,
                    "epsilon": optimizer.epsilon,
                    "probe_strength": probe_strength,
                    "iterations": args.iterations,
                    "shots_per_probe": shots,
                    "eval_runs": args.eval_runs,
                    "shot_time": shot_time,
                    "total_probe_shots": total_probe_shots,
                    "total_background_shots": total_background_shots,
                    "total_eval_shots": total_eval_shots,
                    "total_shots": total_shots,
                    "total_modeled_duration": total_shots * shot_time,
                    "history": history,
                    "advance_time": args.advance_time,
                    "initial_time": args.drift_time,
                    "final_time": clock.elapsed_time,
                    "calibration_timing": asdict(calibration_timing),
                    "amplification_depth": depth,
                    "probe_acquisition_time": probe_acquisition_time,
                    "total_modeled_duration": total_duration,
                },
                f,
                indent=4,
            )

        print("Results saved to:", run_dir)

    else:
        temp_dir.cleanup()
