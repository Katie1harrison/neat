import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from qldpc import codes

from neat.auto_atom_compiler import AutoAtomCompiler
from neat.calibration.coupled_rydberg_error_model import CoupledRydbergErrorModel
from neat.calibration.execution_timing import memory_shot_time
from neat.calibration.rydberg_controls import RydbergControls
from neat.calibration.vector_drift_model import VectorDriftModel
from neat.decoder import AtomDecoderConfig, AtomMemoryStimSimulator


@pytest.fixture
def calibration_probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from example import calibration_probe

    return calibration_probe


@pytest.fixture(scope="module")
def compiled_run(tmp_path_factory):
    directory = tmp_path_factory.mktemp("compiled")
    compiler = AutoAtomCompiler(codes.SurfaceCode(3, 3))
    schedule, locs = compiler.compile_map_with_visit()
    schedule.to_json_file(directory / "schedule.json")
    locs.to_json_file(directory / "locations.json")
    return directory, schedule, locs


def test_runtime_feedback_reuses_schedule_and_accounts_for_latency(
    calibration_probe, compiled_run, monkeypatch
):
    directory, schedule, locs = compiled_run
    stage = next(t for t, lit in enumerate(locs.light) if lit)
    schedule_snapshot = schedule.full_schedule.to_json()
    locations_snapshot = json.dumps(locs.to_dict())
    trajectory_snapshot = [locs.moved_edges(t) for t in range(locs.stage_num)]
    prepare_simulator = AutoAtomCompiler.prepare_simulator
    rebuild_circuit = AtomMemoryStimSimulator.rebuild_circuit
    prepared = []
    rebuilt = []
    detector_paths = []

    def track_preparation(compiler, *args):
        simulator = prepare_simulator(compiler, *args)
        prepared.append(
            (simulator.schedule, simulator.locs, simulator.config.coupled_rydberg_model)
        )
        return simulator

    def track_rebuild(simulator):
        bound_schedule, bound_locs, _ = prepared[-1]
        assert simulator.schedule is bound_schedule
        assert simulator.locs is bound_locs
        assert simulator.schedule.to_json() == schedule_snapshot
        assert json.dumps(simulator.locs.to_dict()) == locations_snapshot
        assert [simulator.locs.moved_edges(t) for t in range(locs.stage_num)] == (
            trajectory_snapshot
        )
        config = simulator.config
        batch_model = config.coupled_rydberg_model
        rebuilt.append(
            (
                batch_model,
                batch_model.applied_controls.to_array().tolist(),
                [config.depth_for_stage(t) for t in range(locs.stage_num)],
            )
        )
        rebuild_circuit(simulator)

    def deterministic_detectors(simulator, shots, detector_output):
        # Supply costs with a reproducible, nonzero gradient while building real circuits.
        controls = simulator.config.coupled_rydberg_model.applied_controls.to_array()
        detectors = np.full((shots, 2), controls.sum() > 0, dtype=bool)
        np.savez_compressed(detector_output, detectors=detectors)
        detector_paths.append(detector_output)
        simulator.matching_decoder_build_wall_time = 0.05
        return (0.0, 0.0, 0.0, 0.0)

    monkeypatch.setattr(AutoAtomCompiler, "prepare_simulator", track_preparation)
    monkeypatch.setattr(AtomMemoryStimSimulator, "rebuild_circuit", track_rebuild)
    monkeypatch.setattr(AtomMemoryStimSimulator, "decode", deterministic_detectors)
    ticks = itertools.count()
    monkeypatch.setattr(calibration_probe, "perf_counter", lambda: next(ticks) * 0.001)

    arguments = [
        "--load-run",
        str(directory),
        "--drift-time",
        "17",
        "--advance-time",
        "--iterations",
        "2",
        "--eval-runs",
        "2",
        "--background-batches",
        "1",
        "--shots",
        "10",
        "--probe-shots",
        "6",
        "--extra-background-shots",
        "4",
        "--amplification-depth",
        "3",
        "--amplification-stages",
        str(stage),
    ]
    zero = calibration_probe.main(arguments)
    assert len(prepared) == 1
    rebuilt.clear()
    delayed = calibration_probe.main(
        arguments
        + [
            "--shot-overhead",
            "0.0002",
            "--probe-switch-latency",
            "0.007",
            "--processing-latency",
            "0.1",
            "--control-update-latency",
            "0.01",
            "--include-measured-compute-time",
        ]
    )
    assert len(prepared) == 2

    base_shot = memory_shot_time(locs, AtomDecoderConfig())
    probe_shot = base_shot + 2 * (3 - 1) * AtomDecoderConfig().time_2q
    zero_acquisition = 2 * 6 * 6 * probe_shot
    assert zero["probe_acquisition_time"] == pytest.approx(zero_acquisition)
    assert zero["total_calibration_duration"] == pytest.approx(zero_acquisition)
    assert zero["total_modeled_duration"] == pytest.approx(
        88 * base_shot + zero_acquisition
    )
    assert zero["history"][1]["feedback_latency"] == 0
    assert zero["history"][1]["calibration_timing"]["time_detector_processing"] > 0
    assert delayed["total_modeled_duration"] - zero[
        "total_modeled_duration"
    ] == pytest.approx(
        delayed["total_shots"] * 0.0002 + 2 * (6 * 0.007 + 0.1 + 0.01 + 0.013)
    )
    assert delayed["total_modeled_duration"] == pytest.approx(
        delayed["final_time"] - delayed["initial_time"]
    )
    assert delayed["total_modeled_duration"] == pytest.approx(
        delayed["normal_duration"] + delayed["total_calibration_duration"]
    )
    assert delayed["overall_duty_cycle"] == pytest.approx(
        delayed["total_calibration_duration"] / delayed["total_modeled_duration"]
    )
    initial_eval = 20 * (base_shot + 0.0002)
    assert delayed["recurring_duty_cycle"] == pytest.approx(
        delayed["total_calibration_duration"]
        / (delayed["total_modeled_duration"] - initial_eval)
    )

    _, first, second = delayed["history"]
    assert first["calibration_start_time"] - zero["history"][1][
        "calibration_start_time"
    ] == pytest.approx(34 * 0.0002)
    assert first["controls_after"] != first["controls_before"]
    assert second["controls_before"] == first["controls_after"]
    assert second["background_batches"][0]["controls"] == first["controls_after"]
    assert delayed["zero_control_error_budget_crossing_time"] == pytest.approx(
        114.2653863
    )
    drift = VectorDriftModel(global_amplitude=10.0)
    for entry in (first, second):
        new_controls = entry["controls_after"]
        old_controls = np.array(entry["controls_before"])
        assert entry["modeled_measured_compute_time"] == pytest.approx(0.013)
        assert entry["feedback_latency"] == pytest.approx(0.114)
        assert entry["probe_switch_duration"] == pytest.approx(6 * 0.007)
        assert entry["total_calibration_duration"] == pytest.approx(
            entry["update_time"] - entry["calibration_start_time"]
        )
        assert entry["control_update_drift_time"] == entry["update_time"]
        optimal = drift.global_drift(entry["update_time"])
        assert entry["optimal_controls_at_update"] == pytest.approx(optimal)
        assert not np.array_equal(
            optimal, drift.global_drift(entry["probe_acquisition_end_time"])
        )
        for which, controls in (("before", old_controls), ("after", new_controls)):
            model = CoupledRydbergErrorModel(
                applied_controls=RydbergControls.from_array(controls)
            )
            assert entry[f"error_{which}_update"] == pytest.approx(
                model.two_qubit_errors(optimal)
            )
        assert entry["latency_margin"] == pytest.approx(
            114.2653863 - entry["update_time"]
        )

        batch = entry["first_subsequent_normal_batch"]
        assert batch == entry["evaluation_batches"][0]
        assert batch["batch_start"] == entry["update_time"]
        assert batch["controls"] == new_controls
        assert batch["amplification_depth"] == 1
        previous_end = entry["calibration_start_time"]
        for i, probe in enumerate(entry["probes"]):
            for polarity, sign in (("positive", 1), ("negative", -1)):
                batch = probe[polarity]
                perturbed = old_controls.copy()
                perturbed[i] += sign * 5 / 3
                assert batch["controls"] == pytest.approx(perturbed)
                gap = 0.007 + (0.001 if polarity == "negative" else 0.003 if i else 0)
                assert batch["batch_start"] - previous_end == pytest.approx(gap)
                assert batch["drift_evaluation_time"] == pytest.approx(
                    (batch["batch_start"] + batch["batch_end"]) / 2
                )
                previous_end = batch["batch_end"]

    accepted_model = prepared[-1][2]
    probe_depths = [3 if t == stage else 1 for t in range(locs.stage_num)]
    for i, entry in enumerate((first, second)):
        probe_start = 4 + i * 10
        for batch_model, _, depths in rebuilt[probe_start : probe_start + 6]:
            assert batch_model is not accepted_model
            assert depths == probe_depths
        batch_model, controls, depths = rebuilt[probe_start + 6]
        assert batch_model is accepted_model
        assert controls == entry["controls_after"]
        assert depths == [1] * locs.stage_num
    assert all(not path.parent.exists() for path in detector_paths)


def test_no_calibration_only_accounts_for_normal_shots(calibration_probe, compiled_run):
    directory, _, locs = compiled_run
    results = calibration_probe.main(
        [
            "--load-run",
            str(directory),
            "--shots",
            "4",
            "--iterations",
            "1",
            "--eval-runs",
            "1",
            "--no-calibration",
            "--shot-overhead",
            "0.002",
            "--processing-latency",
            "0.1",
            "--control-update-latency",
            "0.01",
            "--probe-switch-latency",
            "0.05",
            "--include-measured-compute-time",
        ]
    )
    assert results["total_calibration_duration"] == results["total_probe_shots"] == 0
    assert results["overall_duty_cycle"] == results["recurring_duty_cycle"] == 0
    expected = 32 * (memory_shot_time(locs, AtomDecoderConfig()) + 0.002)
    assert results["normal_duration"] == pytest.approx(expected)
    assert results["total_modeled_duration"] == pytest.approx(expected)
    assert results["final_time"] - results["initial_time"] == pytest.approx(expected)
    assert "update_time" not in results["history"][1]


@pytest.mark.parametrize(
    "flag",
    [
        "--shot-overhead",
        "--processing-latency",
        "--control-update-latency",
        "--probe-switch-latency",
    ],
)
@pytest.mark.parametrize("invalid", ["-1", "nan", "inf"])
def test_cli_rejects_invalid_latency(calibration_probe, flag, invalid, capsys):
    with pytest.raises(SystemExit) as error:
        calibration_probe.main(["--load-run", "unused", flag, invalid])
    assert error.value.code == 2
    assert "Latency must be finite and nonnegative" in capsys.readouterr().err
