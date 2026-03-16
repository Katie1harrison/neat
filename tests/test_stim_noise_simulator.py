"""Integration tests for the StimNoiseSimulator."""

from qldpc import codes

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
        AtomDecoderConfig(shots=10),
    )
    simulator.update_simulator(schedule_info.full_schedule, locs)
    wer, ler, _, _ = simulator.decode(10)
    print(f"wer:{wer}, ler:{ler}")
    assert 0.0 <= wer <= 1.0
    assert 0.0 <= ler <= 1.0
