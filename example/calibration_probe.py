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
    parser.add_argument("--background-batches", type=int, default=0)
    parser.add_argument("--probe-shots", type=int, default=None)
    parser.add_argument("--extra-background-shots", type=int, default=0)
    parser.add_argument(
        "--amplification-stages",
        type=int,
        nargs="*",
        default=None,
    )

    args = parser.parse_args()

    depth = args.amplification_depth

    if depth < 1 or depth % 2 == 0:
        parser.error("Amplification depth must be positive and odd")

    if args.probe_strength <= 0 or args.shots < 2:
        parser.error("Invalid probe strength or shot count")

    if args.background_batches < 0:
        parser.error("Background batches cannot be negative")

    if args.eval_runs < 1 or args.iterations < 1:
        parser.error("Evaluation runs and iterations must be positive")

    if args.rounds < 2:
        parser.error("At least two rounds are required")

    if args.extra_background_shots < 0 or args.extra_background_shots == 1:
        parser.error("Extra background shots must be zero or at least two")

    logger.remove()

    # Experiment parameters
    distance = args.distance
    shots = args.shots
    probe_strength = args.probe_strength

    probe_shots = args.probe_shots if args.probe_shots is not None else shots

    if probe_shots < 2:
        parser.error("Probe shots must be at least 2")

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

    if args.amplification_stages is not None:
        valid_stages = {t for t in range(locs.stage_num) if locs.light[t]}

        if not set(args.amplification_stages).issubset(valid_stages):
            parser.error("Invalid amplification stage")

        config.amplification_stages = tuple(args.amplification_stages)

    else:
        config.amplification_stages = None

    print("Selected amplification stages:", config.amplification_stages)

    print(
        "Requested probe layer depths:",
        [
            args.amplification_depth
            if config.amplification_stages is None or t in config.amplification_stages
            else 1
            for t in range(locs.stage_num)
            if locs.light[t]
        ],
    )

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

    def run_batch(
        controls,
        detector_output,
        amplification_depth=1,
        batch_shots=None,
    ):
        if batch_shots is None:
            batch_shots = shots

        config.amplification_depth = amplification_depth
        batch_shot_time = float(memory_shot_time(locs, config))
        batch_start = clock.elapsed_time
        batch_duration = batch_shots * batch_shot_time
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
            shots=batch_shots,
            detector_output=detector_output,
        )

        with np.load(detector_output) as data:
            detectors = data["detectors"]

        shot_costs = detectors.mean(axis=1)

        clock.advance_batch(batch_shots, batch_shot_time)

        return {
            "controls": controls.tolist(),
            "optimal_controls": current_optimal.tolist(),
            "cost": float(detectors.mean()),
            "cost_std": float(shot_costs.std(ddof=1) / np.sqrt(batch_shots)),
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
            "shots": batch_shots,
            "amplification_stages": args.amplification_stages,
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

        # Ordinary operations between calibrations
        background_batches = []

        for i in range(args.background_batches):
            batch = run_batch(
                applied_controls,
                run_dir / f"background_{iteration}_{i}.npz",
            )

            background_batches.append(batch)

        # Uncalibrated baseline
        if args.no_calibration:
            for i in range(2 * len(parameter_names)):
                batch = run_batch(
                    applied_controls,
                    run_dir / f"baseline_{iteration}_{i}.npz",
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

        if args.extra_background_shots > 0:
            batch = run_batch(
                applied_controls,
                run_dir / f"background_extra_{iteration}.npz",
                batch_shots=args.extra_background_shots,
            )

            background_batches.append(batch)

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
                    batch_shots=probe_shots,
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
                "background_batches": background_batches,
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

    total_probe_shots = sum(
        probe[polarity]["shots"]
        for entry in history
        for probe in entry.get("probes", [])
        for polarity in ["positive", "negative"]
    )

    total_background_shots = sum(
        batch.get("shots", shots)
        for entry in history
        for batch in entry.get("background_batches", [])
    )

    total_eval_shots = (args.iterations + 1) * args.eval_runs * shots

    total_shots = total_probe_shots + total_background_shots + total_eval_shots

    probe_acquisition_time = sum(
        probe[polarity]["batch_duration"]
        for entry in history
        for probe in entry.get("probes", [])
        for polarity in ["positive", "negative"]
    )

    total_duration = clock.elapsed_time - args.drift_time

    initial_eval_duration = history[0]["end_time"] - history[0]["start_time"]

    overall_duty_cycle = probe_acquisition_time / total_duration

    recurring_duration = total_duration - initial_eval_duration

    recurring_duty_cycle = (
        probe_acquisition_time / recurring_duration if recurring_duration > 0 else 0.0
    )

    # Collect all unperturbed execution batches
    normal_batches = []

    for entry in history:
        normal_batches.extend(entry.get("background_batches", []))
        normal_batches.extend(entry.get("evaluation_batches", []))

    normal_duration = sum(batch["batch_duration"] for batch in normal_batches)

    mean_normal_physical_error = (
        sum(
            batch["physical_error"] * batch["batch_duration"]
            for batch in normal_batches
        )
        / normal_duration
    )

    baseline_error = config.coupled_rydberg_model.baseline_error

    mean_excess_physical_error = mean_normal_physical_error - baseline_error

    mean_normal_ler = sum(
        batch["ler"] * batch.get("shots", shots) for batch in normal_batches
    ) / sum(batch.get("shots", shots) for batch in normal_batches)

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
    print("Background batches per iteration:", args.background_batches)
    print("Overall duty cycle:", overall_duty_cycle)
    print("Recurring duty cycle:", recurring_duty_cycle)

    print("Normal execution duration:", normal_duration)
    print("Mean normal physical error:", mean_normal_physical_error)
    print("Mean excess physical error (ppm):", mean_excess_physical_error * 1e6)
    print("Mean normal LER:", mean_normal_ler)

    print("Shots per probe:", probe_shots)
    print("Shots per normal batch:", shots)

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
                    "shots_per_probe": probe_shots,
                    "shots_per_normal_batch": shots,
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
                    "background_batches_per_iteration": args.background_batches,
                    "overall_duty_cycle": overall_duty_cycle,
                    "recurring_duty_cycle": recurring_duty_cycle,
                    "normal_duration": normal_duration,
                    "mean_normal_physical_error": mean_normal_physical_error,
                    "mean_excess_physical_error": mean_excess_physical_error,
                    "mean_normal_ler": mean_normal_ler,
                },
                f,
                indent=4,
            )

        print("Results saved to:", run_dir)

    else:
        temp_dir.cleanup()
