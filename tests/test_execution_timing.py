import pytest

from neat.decoder.config import AtomDecoderConfig
from neat.calibration.execution_timing import (
    ExecutionClock,
    CalibrationTiming,
    syndrome_round_time,
    memory_shot_time,
)

from types import SimpleNamespace


def test_movement_time():
    config = AtomDecoderConfig()

    assert config.move_time(1) == pytest.approx(73.8549e-6)


def test_clock_initialization():
    clock = ExecutionClock()

    assert clock.elapsed_time == 0.0


def test_advance_time():
    clock = ExecutionClock()

    clock.advance(2.5)

    assert clock.elapsed_time == pytest.approx(2.5)


def test_multiple_batches():
    clock = ExecutionClock()

    for _ in range(5):
        clock.advance_batch(
            shots=10000,
            shot_time=0.0005,
        )

    assert clock.elapsed_time == pytest.approx(25.0)


def test_negative_duration():
    clock = ExecutionClock()

    with pytest.raises(ValueError):
        clock.advance(-1.0)


def test_calibration_processing_time():
    timing = CalibrationTiming(
        time_detector_processing=0.001,
        time_gradient=0.002,
        time_adam=0.003,
    )

    assert timing.processing_time() == pytest.approx(0.006)


def test_syndrome_round_time():
    config = AtomDecoderConfig()

    # Mock schedule with two gate layers and one movement stage
    locs = SimpleNamespace(
        stage_num=3,
        light=[True, False, True],
        moved_atoms=lambda t: ([0, 1], [], []) if t == 1 else ([], [], []),
        moved_edges=lambda t: [
            SimpleNamespace(distance=lambda: 1),
            SimpleNamespace(distance=lambda: 4),
        ],
    )

    expected = 2 * config.time_2q + config.move_time(4) + 2 * config.time_transfer

    assert syndrome_round_time(locs, config) == pytest.approx(expected)


def test_memory_shot_time():
    config = AtomDecoderConfig(repeat_time=3)

    locs = SimpleNamespace(
        stage_num=1,
        light=[True],
        moved_atoms=lambda t: ([], [], []),
    )

    expected = 4 * config.time_2q

    assert memory_shot_time(locs, config) == pytest.approx(expected)
