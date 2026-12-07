import numpy as np
import pytest

from neat.calibration.gate_error_amplification import (
    amplified_gate_error,
)


def test_depth_one():
    error = amplified_gate_error(
        single_gate_error=0.0031,
        baseline_error=0.003,
        depth=1,
    )

    assert np.isclose(error, 0.0031)


def test_coherent_amplification():
    error = amplified_gate_error(
        single_gate_error=0.00001,
        baseline_error=0.0,
        depth=3,
    )

    # Small coherent errors scale approximately as depth²
    assert np.isclose(error, 9e-5, rtol=0.001)


def test_baseline_accumulation():
    error = amplified_gate_error(
        single_gate_error=0.003,
        baseline_error=0.003,
        depth=3,
    )

    expected = (15 / 16) * (1 - (1 - 16 * 0.003 / 15) ** 3)

    assert np.isclose(error, expected)


def test_zero_error():
    assert amplified_gate_error(0, 0, depth=3) == 0


def test_invalid_depth():
    with pytest.raises(ValueError):
        amplified_gate_error(0.0031, 0.003, depth=2)


def test_amplification_increases_error():
    original = 0.0031

    amplified = amplified_gate_error(
        original,
        baseline_error=0.003,
        depth=3,
    )

    assert amplified > original
