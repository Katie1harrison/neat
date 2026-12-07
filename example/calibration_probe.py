import argparse
import json
from dataclasses import asdict, replace
from datetime import datetime
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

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


def nonnegative_seconds(value):
    seconds = float(value)
    if not isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("Latency must be finite and nonnegative")
    return seconds


def first_error_budget_crossing(drift, zero_control_model, excess_error_budget):
    """Find the first crossing for the zero-control sinusoidal drift model."""
    lower = 0.0
    upper = 0.25 / drift.drift_frequency
    limit = zero_control_model.baseline_error + excess_error_budget
    if zero_control_model.two_qubit_errors(drift.global_drift(upper)) < limit:
        return None

    # With zero controls the error increases monotonically to the first drift peak.
    for _ in range(50):
        midpoint = (lower + upper) / 2
        if zero_control_model.two_qubit_errors(drift.global_drift(midpoint)) < limit:
            lower = midpoint
        else:
            upper = midpoint
    return upper


def main(argv=None):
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
        "--shot-overhead",
        type=nonnegative_seconds,
        default=0.0,
        help="Additional preparation, reset, and readout seconds per shot",
    )
    parser.add_argument(
        "--processing-latency",
        type=nonnegative_seconds,
        default=0.0,
        help="Additional assumed classical feedback seconds per calibration",
    )
    parser.add_argument(
        "--control-update-latency",
        type=nonnegative_seconds,
        default=0.0,
        help="Assumed seconds to apply corrected runtime controls",
    )
    parser.add_argument(
        "--probe-switch-latency",
        type=nonnegative_seconds,
        default=0.0,
        help="Assumed seconds to change controls before each probe batch",
    )
    parser.add_argument(
        "--include-measured-compute-time",
        action="store_true",
        help="Advance the modeled clock during measured calibration computation",
    )
    parser.add_argument(
        "--amplification-stages",
        type=int,
        nargs="*",
        default=None,
    )

    args = parser.parse_args(argv)
    experiment_start = perf_counter()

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

    # Accepted runtime controls start at zero. Probe controls use a separate model.
    model = CoupledRydbergErrorModel()
    excess_error_budget = 50e-6
    error_budget_crossing = (
        first_error_budget_crossing(drift, model, excess_error_budget)
        if args.advance_time
        else None
    )

    config = AtomDecoderConfig(
        repeat_time=args.rounds - 1,
        matching_decode=True,
        coupled_rydberg_model=model,
        rydberg_optimal_controls=tuple(float(x) for x in optimal_controls),
    )

    # Load the existing compilation and bind it once before executing batches.
    schedule_setup_start = perf_counter()
    schedule = ScheduleInfo.from_json_file(args.load_run / "schedule.json")
    locs = AtomLocations.from_json_file(args.load_run / "locations.json")
    compiler = AutoAtomCompiler(codes.SurfaceCode(distance, distance))
    simulator = compiler.prepare_simulator(schedule, locs, config)
    schedule_load_wall_time = perf_counter() - schedule_setup_start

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
            (
                args.amplification_depth
                if config.amplification_stages is None
                or t in config.amplification_stages
                else 1
            )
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

    shot_time = float(memory_shot_time(locs, config, shot_overhead=args.shot_overhead))
    clock = ExecutionClock(elapsed_time=args.drift_time)

    print("Applied controls:", model.applied_controls.to_array())
    print("Optimal controls:", optimal_controls)
    print("Probe strength:", probe_strength)

    def run_batch(
        detector_output,
        *,
        probe_controls=None,
        amplification_depth=1,
        batch_shots=None,
    ):
        if batch_shots is None:
            batch_shots = shots

        batch_model = model
        if probe_controls is not None:
            batch_model = replace(
                model, applied_controls=RydbergControls.from_array(probe_controls)
            )

        batch_config = replace(
            config,
            amplification_depth=amplification_depth,
            coupled_rydberg_model=batch_model,
        )
        batch_shot_time = float(
            memory_shot_time(locs, batch_config, shot_overhead=args.shot_overhead)
        )
        batch_start = clock.elapsed_time
        batch_duration = batch_shots * batch_shot_time
        batch_midpoint = batch_start + batch_duration / 2

        # Choose when to evaluate hardware drift
        drift_time = batch_midpoint if args.advance_time else args.drift_time

        current_optimal = drift.global_drift(drift_time)

        batch_config.rydberg_optimal_controls = tuple(float(x) for x in current_optimal)
        simulator.config = batch_config
        physical_error = float(batch_model.two_qubit_errors(current_optimal))

        build_start = perf_counter()
        simulator.rebuild_circuit()
        stim_circuit_rebuild_wall_time = perf_counter() - build_start
        wer, ler, _, _ = simulator.decode(
            shots=batch_shots,
            detector_output=detector_output,
        )
        clock.advance_batch(batch_shots, batch_shot_time)

        with np.load(detector_output) as data:
            detectors = data["detectors"]

        reduction_start = perf_counter()
        shot_costs = detectors.mean(axis=1)
        cost = float(detectors.mean())
        cost_std = float(shot_costs.std(ddof=1) / np.sqrt(batch_shots))
        detector_processing_wall_time = perf_counter() - reduction_start

        return {
            "controls": batch_model.applied_controls.to_array().tolist(),
            "optimal_controls": current_optimal.tolist(),
            "cost": cost,
            "cost_std": cost_std,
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
            "detector_processing_wall_time": detector_processing_wall_time,
            "stim_circuit_rebuild_wall_time": stim_circuit_rebuild_wall_time,
            "matching_decoder_build_wall_time": simulator.matching_decoder_build_wall_time,
        }

    # Evaluate ordinary operation without probing
    def evaluate_controls(label):
        batches = [
            run_batch(run_dir / f"{label}_{i + 1}.npz") for i in range(args.eval_runs)
        ]
        return {
            "controls": model.applied_controls.to_array().tolist(),
            "physical_error": float(np.mean([b["physical_error"] for b in batches])),
            "detector_cost": float(np.mean([b["cost"] for b in batches])),
            "ler": float(np.mean([b["ler"] for b in batches])),
            "start_time": batches[0]["batch_start"],
            "end_time": batches[-1]["batch_end"],
            "evaluation_batches": batches,
        }

    # Initialize Adam once and preserve its state
    optimizer = AdamOptimizer(num_parameters=3, learning_rate=args.learning_rate)

    def account_compute_time(duration):
        if args.include_measured_compute_time:
            clock.advance(duration)

    def calibrate_controls(iteration):
        calibration_start_time = clock.elapsed_time
        controls_before = model.applied_controls.to_array()
        gradient = np.zeros(3)
        gradient_std = np.zeros(3)
        timing = CalibrationTiming()
        results = []
        acquisition_duration = 0.0
        probe_switch_duration = 0.0

        for i, parameter in enumerate(parameter_names):
            probe_results = {}
            for polarity, sign in (("positive", 1), ("negative", -1)):
                probe_controls = controls_before.copy()
                probe_controls[i] += sign * probe_strength / depth
                detector_output = (
                    run_dir / f"iter_{iteration}_{parameter}_{polarity}.npz"
                )

                clock.advance(args.probe_switch_latency)
                probe_switch_duration += args.probe_switch_latency
                probe = run_batch(
                    detector_output,
                    probe_controls=probe_controls,
                    amplification_depth=depth,
                    batch_shots=probe_shots,
                )
                probe_results[polarity] = probe
                acquisition_duration += probe["batch_duration"]
                timing.time_stim_circuit_rebuild += probe[
                    "stim_circuit_rebuild_wall_time"
                ]
                timing.time_matching_decoder_build += probe[
                    "matching_decoder_build_wall_time"
                ]
                duration = probe["detector_processing_wall_time"]
                timing.time_detector_processing += duration
                account_compute_time(duration)

            positive = probe_results["positive"]
            negative = probe_results["negative"]

            compute_start = perf_counter()
            gradient[i] = (positive["cost"] - negative["cost"]) / (
                2 * probe_strength * depth
            )
            duration = perf_counter() - compute_start
            timing.time_gradient += duration
            account_compute_time(duration)

            compute_start = perf_counter()
            gradient_std[i] = np.sqrt(
                positive["cost_std"] ** 2 + negative["cost_std"] ** 2
            ) / (2 * probe_strength * depth)
            duration = perf_counter() - compute_start
            timing.time_gradient_uncertainty += duration
            account_compute_time(duration)

            results.append(
                {
                    "parameter": parameter,
                    "positive": positive,
                    "negative": negative,
                    "gradient": float(gradient[i]),
                    "gradient_std": float(gradient_std[i]),
                }
            )

        acquisition_end_time = results[-1]["negative"]["batch_end"]
        compute_start = perf_counter()
        corrected_controls = optimizer.step(controls_before, gradient)
        timing.time_adam = perf_counter() - compute_start
        account_compute_time(timing.time_adam)

        # Keep the old accepted controls until the feedback has taken effect.
        clock.advance(args.processing_latency)
        clock.advance(args.control_update_latency)
        update_time = clock.elapsed_time
        update_drift_time = update_time if args.advance_time else args.drift_time
        current_optimal = drift.global_drift(update_drift_time)
        error_before_update = float(model.two_qubit_errors(current_optimal))

        application_start = perf_counter()
        model.applied_controls = RydbergControls.from_array(corrected_controls)
        timing.time_software_control_application = perf_counter() - application_start
        error_after_update = float(model.two_qubit_errors(current_optimal))

        modeled_compute_time = (
            timing.processing_time() if args.include_measured_compute_time else 0.0
        )
        classical_duration = args.processing_latency + modeled_compute_time
        total_calibration_duration = (
            acquisition_duration
            + probe_switch_duration
            + classical_duration
            + args.control_update_latency
        )
        return {
            "controls_before": controls_before.tolist(),
            "controls_after": corrected_controls.tolist(),
            "gradient": gradient.tolist(),
            "gradient_std": gradient_std.tolist(),
            "probes": results,
            "calibration_start_time": calibration_start_time,
            "probe_acquisition_end_time": acquisition_end_time,
            "probe_acquisition_time": acquisition_duration,
            "probe_switch_duration": probe_switch_duration,
            "calibration_timing": asdict(timing),
            "modeled_measured_compute_time": modeled_compute_time,
            "modeled_classical_processing_latency": args.processing_latency,
            "classical_processing_duration": classical_duration,
            "modeled_hardware_update_latency": args.control_update_latency,
            "feedback_latency": update_time - acquisition_end_time,
            "total_calibration_duration": total_calibration_duration,
            "update_time": update_time,
            "control_update_drift_time": update_drift_time,
            "optimal_controls_at_update": current_optimal.tolist(),
            "error_before_update": error_before_update,
            "error_after_update": error_after_update,
            "latency_margin": (
                error_budget_crossing - update_time
                if error_budget_crossing is not None
                else None
            ),
        }

    before = evaluate_controls("initial")
    history = [{"iteration": 0, **before}]

    for iteration in range(1, args.iterations + 1):
        print(f"\n===== ITERATION {iteration} =====")
        background_batches = [
            run_batch(run_dir / f"background_{iteration}_{i}.npz")
            for i in range(args.background_batches)
        ]
        calibration = {}
        if args.no_calibration:
            background_batches.extend(
                run_batch(run_dir / f"baseline_{iteration}_{i}.npz")
                for i in range(2 * len(parameter_names))
            )
        else:
            if args.extra_background_shots > 0:
                background_batches.append(
                    run_batch(
                        run_dir / f"background_extra_{iteration}.npz",
                        batch_shots=args.extra_background_shots,
                    )
                )
            calibration = calibrate_controls(iteration)
            print("Calibration start time:", calibration["calibration_start_time"])
            print(
                "Probe acquisition end time:", calibration["probe_acquisition_end_time"]
            )
            print("Control update time:", calibration["update_time"])
            print("Physical error before update:", calibration["error_before_update"])
            print("Physical error after update:", calibration["error_after_update"])
            print(
                "Measured calibration computation (s):",
                calibration["calibration_timing"],
            )
            print(
                "Modeled calibration duration:",
                calibration["total_calibration_duration"],
            )
            print(
                "Feedback latency after acquisition:", calibration["feedback_latency"]
            )
            if calibration["latency_margin"] is not None:
                print(
                    "Latency margin to zero-control error budget:",
                    calibration["latency_margin"],
                )

        evaluation = evaluate_controls(f"iteration_{iteration}")
        if calibration:
            calibration["first_subsequent_normal_batch"] = evaluation[
                "evaluation_batches"
            ][0]
            print("\nGradient:", calibration["gradient"])
            print("Gradient uncertainty:", calibration["gradient_std"])
            print("Updated controls:", evaluation["controls"])
            print("Physical error:", evaluation["physical_error"])
            print("Detector cost:", evaluation["detector_cost"])
            print("LER:", evaluation["ler"])

        history.append(
            {
                "iteration": iteration,
                "background_batches": background_batches,
                **calibration,
                **evaluation,
            }
        )

    background_batches = [
        batch for entry in history for batch in entry.get("background_batches", [])
    ]
    evaluation_batches = [
        batch for entry in history for batch in entry["evaluation_batches"]
    ]
    probe_batches = [
        probe[polarity]
        for entry in history
        for probe in entry.get("probes", [])
        for polarity in ("positive", "negative")
    ]
    normal_batches = background_batches + evaluation_batches
    total_probe_shots = sum(batch["shots"] for batch in probe_batches)
    total_background_shots = sum(batch["shots"] for batch in background_batches)
    total_eval_shots = sum(batch["shots"] for batch in evaluation_batches)
    total_shots = total_probe_shots + total_background_shots + total_eval_shots

    probe_acquisition_time = sum(batch["batch_duration"] for batch in probe_batches)
    total_calibration_duration = sum(
        entry.get("total_calibration_duration", 0.0) for entry in history
    )
    normal_duration = sum(batch["batch_duration"] for batch in normal_batches)
    total_duration = normal_duration + total_calibration_duration
    initial_eval_duration = sum(
        batch["batch_duration"] for batch in before["evaluation_batches"]
    )
    overall_duty_cycle = total_calibration_duration / total_duration
    recurring_duration = total_duration - initial_eval_duration
    recurring_duty_cycle = total_calibration_duration / recurring_duration
    calibration_timings = [
        entry["calibration_timing"]
        for entry in history
        if "calibration_timing" in entry
    ]
    calibration_timing = {
        key: sum(timing[key] for timing in calibration_timings)
        for key in asdict(CalibrationTiming())
    }

    mean_normal_physical_error = (
        sum(
            batch["physical_error"] * batch["batch_duration"]
            for batch in normal_batches
        )
        / normal_duration
    )

    mean_excess_physical_error = mean_normal_physical_error - model.baseline_error

    mean_normal_ler = sum(batch["ler"] * batch["shots"] for batch in normal_batches) / (
        total_background_shots + total_eval_shots
    )

    print("\n===== CALIBRATION SUMMARY =====")

    for entry in history:
        print(
            f"Iteration {entry['iteration']}: "
            f"t={entry['end_time']:.2f}s, "
            f"p2q={entry['physical_error']:.8f}, "
            f"cost={entry['detector_cost']:.6f}, "
            f"LER={entry['ler']:.6f}"
        )

    print("\nFinal applied controls:", model.applied_controls.to_array())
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
    print("Total modeled calibration duration:", total_calibration_duration)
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
    if error_budget_crossing is not None:
        print("Offline zero-control error budget crossing:", error_budget_crossing)

    experiment_wall_time = perf_counter() - experiment_start
    print("Schedule load and verification wall time:", schedule_load_wall_time)
    print("Experiment wall time:", experiment_wall_time)

    results = {
        "source_run": str(args.load_run.resolve()),
        "distance": distance,
        "drift_time": args.drift_time,
        "drift_amplitude": args.drift_amplitude,
        "drift_frequency": drift.drift_frequency,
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
        "shot_overhead": args.shot_overhead,
        "processing_latency": args.processing_latency,
        "control_update_latency": args.control_update_latency,
        "probe_switch_latency": args.probe_switch_latency,
        "include_measured_compute_time": args.include_measured_compute_time,
        "total_probe_shots": total_probe_shots,
        "total_background_shots": total_background_shots,
        "total_eval_shots": total_eval_shots,
        "total_shots": total_shots,
        "history": history,
        "advance_time": args.advance_time,
        "initial_time": args.drift_time,
        "final_time": clock.elapsed_time,
        "calibration_timing": calibration_timing,
        "amplification_depth": depth,
        "amplification_stages": args.amplification_stages,
        "probe_acquisition_time": probe_acquisition_time,
        "total_calibration_duration": total_calibration_duration,
        "total_modeled_duration": total_duration,
        "schedule_load_wall_time": schedule_load_wall_time,
        "experiment_wall_time": experiment_wall_time,
        "background_batches_per_iteration": args.background_batches,
        "overall_duty_cycle": overall_duty_cycle,
        "recurring_duty_cycle": recurring_duty_cycle,
        "normal_duration": normal_duration,
        "mean_normal_physical_error": mean_normal_physical_error,
        "mean_excess_physical_error": mean_excess_physical_error,
        "mean_normal_ler": mean_normal_ler,
        "excess_physical_error_budget": excess_error_budget,
        "zero_control_error_budget_crossing_time": error_budget_crossing,
    }

    if args.save:
        with (run_dir / "results.json").open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)
        print("Results saved to:", run_dir)
    else:
        temp_dir.cleanup()

    return results


if __name__ == "__main__":
    main()
