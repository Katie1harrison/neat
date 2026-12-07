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

from neat.calibration.adam_optimizer import AdamOptimizer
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
    parser.add_argument("--learning-rate", type=float, default=0.5)
    parser.add_argument("--eval-runs", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=3)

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

    # Evaluate ordinary operation without probing
    def evaluate_controls(controls, label):

        model.applied_controls = RydbergControls.from_array(controls)

        compiler.simulate(
            schedule,
            locs,
            decoder_config=config,
        )

        costs = []
        lers = []

        for i in range(args.eval_runs):
            detector_output = run_dir / f"{label}_{i + 1}.npz"

            wer, ler, wer_std, ler_std = compiler.decoder(
                shots=shots,
                detector_output=detector_output,
            )

            with np.load(detector_output) as data:
                costs.append(float(data["detectors"].mean()))

            lers.append(float(ler))

        return {
            "controls": controls.tolist(),
            "physical_error": float(model.two_qubit_errors(optimal_controls)),
            "detector_cost": float(np.mean(costs)),
            "ler": float(np.mean(lers)),
            "individual_costs": costs,
            "individual_lers": lers,
        }

    # gradient = np.zeros(3)
    # gradient_std = np.zeros(3)

    # results = []

    # # Probe each control parameter independently
    # for i, parameter in enumerate(parameter_names):
    #     probe_results = {}

    #     for sign in [1, -1]:
    #         # Perturb only the selected parameter
    #         probe_controls = applied_controls.copy()
    #         probe_controls[i] += sign * probe_strength

    #         model.applied_controls = RydbergControls.from_array(probe_controls)

    #         # Rebuild Stim circuit with perturbed controls
    #         compiler.simulate(
    #             schedule,
    #             locs,
    #             decoder_config=config,
    #         )

    #         polarity = "positive" if sign == 1 else "negative"

    #         detector_output = run_dir / f"{parameter}_{polarity}.npz"

    #         wer, ler, wer_std, ler_std = compiler.decoder(
    #             shots=shots,
    #             detector_output=detector_output,
    #         )

    #         # Calculate calibration cost from detector data
    #         with np.load(detector_output) as data:
    #             detectors = data["detectors"]

    #         cost = float(detectors.mean())

    #         # Estimate uncertainty using independent shots
    #         shot_costs = detectors.mean(axis=1)

    #         cost_std = float(shot_costs.std(ddof=1) / np.sqrt(shots))

    #         physical_error = float(model.two_qubit_errors(optimal_controls))

    #         probe_results[polarity] = {
    #             "controls": probe_controls.tolist(),
    #             "cost": cost,
    #             "cost_std": cost_std,
    #             "ler": float(ler),
    #             "physical_error": physical_error,
    #         }

    #     # Central finite-difference gradient
    #     positive = probe_results["positive"]
    #     negative = probe_results["negative"]

    #     gradient[i] = (positive["cost"] - negative["cost"]) / (2 * probe_strength)

    #     gradient_std[i] = np.sqrt(
    #         positive["cost_std"] ** 2 + negative["cost_std"] ** 2
    #     ) / (2 * probe_strength)

    #     results.append(
    #         {
    #             "parameter": parameter,
    #             "positive": positive,
    #             "negative": negative,
    #             "gradient": float(gradient[i]),
    #             "gradient_std": float(gradient_std[i]),
    #         }
    #     )

    #     print(f"\nParameter: {parameter}")
    #     print("Positive cost:", positive["cost"])
    #     print("Negative cost:", negative["cost"])
    #     print("Gradient:", gradient[i])
    #     print("Gradient uncertainty:", gradient_std[i])

    # # Measure performance before calibration
    # before = evaluate_controls(applied_controls, "before")

    # # Initialize optimizer
    # optimizer = AdamOptimizer(
    #     num_parameters=3,
    #     learning_rate=args.learning_rate,
    # )

    # # Calculate correction using measured gradients only
    # updated_controls = optimizer.step(
    #     applied_controls,
    #     gradient,
    # )

    # # Measure performance after calibration
    # after = evaluate_controls(updated_controls, "after")

    # print("\n========== CALIBRATION RESULTS ==========")

    # print("Original controls:", applied_controls)
    # print("Updated controls:", updated_controls)
    # print("Optimal controls:", optimal_controls)

    # print("\nPhysical error before:", before["physical_error"])
    # print("Physical error after:", after["physical_error"])

    # print("\nDetector cost before:", before["detector_cost"])
    # print("Detector cost after:", after["detector_cost"])

    # print("\nLER before:", before["ler"])
    # print("LER after:", after["ler"])

    # total_shots = 2 * len(parameter_names) * shots
    # acquisition_time = total_shots * shot_time

    # print("\nEstimated gradient:", gradient)
    # print("Gradient uncertainty:", gradient_std)
    # print("Total shots:", total_shots)
    # print("Modeled acquisition time:", acquisition_time)

    # with open(run_dir / "results.json", "w") as f:
    #     json.dump(
    #         {
    #             "source_run": str(args.load_run.resolve()),
    #             "distance": distance,
    #             "drift_time": args.drift_time,
    #             "drift_amplitude": args.drift_amplitude,
    #             "drift_frequency": 0.001,
    #             "drift_seed": 42,
    #             "probe_strength": probe_strength,
    #             "applied_controls": applied_controls.tolist(),
    #             "optimal_controls": optimal_controls.tolist(),
    #             "shots_per_probe": shots,
    #             "total_shots": total_shots,
    #             "shot_time": shot_time,
    #             "acquisition_time": acquisition_time,
    #             "gradient": gradient.tolist(),
    #             "gradient_std": gradient_std.tolist(),
    #             "individual_probes": results,
    #             "learning_rate": args.learning_rate,
    #             "eval_runs": args.eval_runs,
    #             "updated_controls": updated_controls.tolist(),
    #             "before_calibration": before,
    #             "after_calibration": after,
    #             "evaluation_shots": 2 * args.eval_runs * shots,
    #             "evaluation_time": 2 * args.eval_runs * shots * shot_time,
    #         },
    #         f,
    #         indent=4,
    #     )

    # if args.save:
    #     print("Results saved to:", run_dir)
    # else:
    #     temp_dir.cleanup()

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

        gradient = np.zeros(3)
        gradient_std = np.zeros(3)

        controls_before = applied_controls.copy()
        results = []

        # Probe each control parameter
        for i, parameter in enumerate(parameter_names):
            probe_results = {}

            for sign in [1, -1]:
                probe_controls = applied_controls.copy()
                probe_controls[i] += sign * probe_strength

                model.applied_controls = RydbergControls.from_array(probe_controls)

                compiler.simulate(
                    schedule,
                    locs,
                    decoder_config=config,
                )

                polarity = "positive" if sign == 1 else "negative"

                detector_output = (
                    run_dir / f"iter_{iteration}_{parameter}_{polarity}.npz"
                )

                wer, ler, wer_std, ler_std = compiler.decoder(
                    shots=shots,
                    detector_output=detector_output,
                )

                with np.load(detector_output) as data:
                    detectors = data["detectors"]

                cost = float(detectors.mean())

                shot_costs = detectors.mean(axis=1)

                cost_std = float(shot_costs.std(ddof=1) / np.sqrt(shots))

                probe_results[polarity] = {
                    "controls": probe_controls.tolist(),
                    "cost": cost,
                    "cost_std": cost_std,
                    "physical_error": float(model.two_qubit_errors(optimal_controls)),
                    "ler": float(ler),
                }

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

        # Update the current controls using Adam
        applied_controls = optimizer.step(
            applied_controls,
            gradient,
        )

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
    total_probe_shots = args.iterations * 2 * len(parameter_names) * shots

    total_eval_shots = (args.iterations + 1) * args.eval_runs * shots

    total_shots = total_probe_shots + total_eval_shots

    print("\n===== CALIBRATION SUMMARY =====")

    for entry in history:
        print(
            f"Iteration {entry['iteration']}: "
            f"p2q={entry['physical_error']:.8f}, "
            f"cost={entry['detector_cost']:.6f}, "
            f"LER={entry['ler']:.6f}"
        )

    print("\nFinal applied controls:", applied_controls)
    print("Optimal controls:", optimal_controls)

    print("Total probe shots:", total_probe_shots)
    print("Total evaluation shots:", total_eval_shots)
    print("Total shots:", total_shots)

    print("Probe acquisition time:", total_probe_shots * shot_time)
    print("Total modeled duration:", total_shots * shot_time)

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
                    "total_eval_shots": total_eval_shots,
                    "total_shots": total_shots,
                    "total_modeled_duration": total_shots * shot_time,
                    "history": history,
                },
                f,
                indent=4,
            )

        print("Results saved to:", run_dir)

    else:
        temp_dir.cleanup()
