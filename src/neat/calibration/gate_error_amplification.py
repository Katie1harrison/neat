import numpy as np


def amplified_gate_error(
    single_gate_error,
    baseline_error,
    depth=1,
):

    if depth < 1 or depth % 2 == 0:
        raise ValueError("Amplification depth must be positive and odd")

    if not 0 <= baseline_error < 15 / 16:
        raise ValueError("Invalid baseline error")

    # Separate coherent control error from baseline noise
    coherent_error = (single_gate_error - baseline_error) / (
        1 - 16 * baseline_error / 15
    )

    if not 0 <= coherent_error <= 1:
        raise ValueError("Invalid coherent error")

    # Convert probability to an effective rotation angle
    angle = np.arcsin(np.sqrt(coherent_error))

    # Accumulate coherent rotations before twirling
    amplified_coherent_error = np.sin(depth * angle) ** 2

    # Accumulate independent stochastic errors
    amplified_baseline = (15 / 16) * (1 - (1 - 16 * baseline_error / 15) ** depth)

    # Combine the two error channels
    total_error = (
        amplified_baseline
        + (1 - 16 * amplified_baseline / 15) * amplified_coherent_error
    )

    return float(total_error)
