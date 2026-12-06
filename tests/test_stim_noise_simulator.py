"""Integration tests for the StimNoiseSimulator."""

from qldpc import codes


import numpy as np
import pymatching
import pytest


from neat.auto_atom_compiler import AutoAtomCompiler
from neat.decoder import AtomDecoderConfig, AtomMemoryStimSimulator


def test_simulator_returns_error_rates() -> None:
    """StimNoiseSimulator should return finite error rates."""

    code = codes.SurfaceCode(3, 3)
    compiler = AutoAtomCompiler(code)
    schedule_info, locs = compiler.compile_map_with_visit()

    simulator = AtomMemoryStimSimulator(
        compiler.layout,
        code.get_logical_ops(),
        AtomDecoderConfig(),
    )
    simulator.update_simulator(schedule_info.full_schedule, locs)
    wer, ler, _, _ = simulator.decode(10)
    print(f"wer:{wer}, ler:{ler}")
    assert 0.0 <= wer <= 1.0
    assert 0.0 <= ler <= 1.0


def test_detector_data_export(tmp_path) -> None:
    """Verify that detector data is correctly exported."""

    shots = 1000

    code = codes.SurfaceCode(3, 3)
    compiler = AutoAtomCompiler(code)

    schedule, locs = compiler.compile_map_with_visit()

    config = AtomDecoderConfig(
        matching_decode=True,
        repeat_time=1,
    )

    compiler.simulate(schedule, locs, decoder_config=config)

    # Save detector data to a temporary directory
    output = tmp_path / "detectors.npz"

    wer, ler, _, _ = compiler.decoder(
        shots=shots,
        detector_output=output,
    )

    # Verify that the file exists
    assert output.is_file()

    with np.load(output) as data:
        detectors = data["detectors"]
        coordinates = data["coordinates"]
        observables = data["actual_observables"]

    # Verify dimensions
    assert detectors.shape == (shots, 16)
    assert coordinates.shape == (16, 3)
    assert observables.shape == (shots, 1)

    # Verify data types
    assert detectors.dtype == np.bool_
    assert observables.dtype == np.bool_

    # Verify detector coordinates
    circuit = compiler._simulator.circuit
    expected_coords = circuit.get_detector_coordinates()

    np.testing.assert_array_equal(
        coordinates,
        np.array([expected_coords[i] for i in range(16)]),
    )

    # Independently decode the saved detector data
    dem = circuit.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)

    predictions = matching.decode_batch(detectors)

    calculated_ler = np.mean(predictions != observables)

    # Verify saved data reproduces the reported LER
    assert calculated_ler == pytest.approx(ler)
