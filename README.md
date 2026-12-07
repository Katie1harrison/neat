# NEAT

`neat` provides tooling to generate, schedule, and validate stabilizer measurement circuits for low-density parity check (LDPC) quantum error-correcting codes.  The package wraps solver-based compilers, heuristic schedulers, and simulation utilities so you can explore multiple layout strategies from a single interface.

## Getting started

Create a virtual environment (optional) and install the project in editable
mode:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Running the tests

The suite only targets the geometry and atom-location helpers:

```bash
pytest
```

## Examples

Two small scripts in the `example/` directory demonstrate how to work with
the simplified API:

- `compile.py` expands and shrinks a bounding box to illustrate the
  `Bounds` helper.
- `decoder.py` constructs a toy `AtomLocations` instance and prints derived
  properties such as the number of stages and the resulting bounding box.

## Runtime calibration simulation

`example/calibration_probe.py --load-run <run-directory>` loads and verifies the
saved schedule and atom trajectories once. Each calibration takes six probe
batches. The probes use temporary controls, and the next ordinary batch uses the
accepted Adam correction and amplification depth 1. With `--advance-time`, each
batch samples the synthetic drift at its midpoint. The before and after update
errors use the same drift value when the correction becomes effective.

All latency options use seconds. `--shot-overhead` adds a preparation, reset,
and readout allowance once per ordinary or probe shot. It affects timing only.
`--probe-switch-latency` precedes each probe batch. `--processing-latency`
represents additional assumed classical feedback after probe computation, and
`--control-update-latency` represents the assumed delay to apply all corrected
controls. Set the classical feedback allowance to cover work outside any
measured computation included in the clock.

The script reports wall-clock measurements for detector cost and its standard
error, finite differences, gradient uncertainty, Adam, software control
assignment, Stim circuit construction, and matching decoder construction.
`--include-measured-compute-time` advances the modeled clock during probe cost
reduction, gradient and uncertainty calculation, and Adam. Sampling, decoding,
file I/O, circuit and decoder construction, and software assignment are outside
the modeled clock.

Modeled calibration duration sums acquisition, probe switching, classical
processing, and the final control update. Overall duty cycle divides that sum
by the total modeled duration. Recurring duty cycle excludes the initial
evaluation from the denominator. The feedback interval starts at the end of the
last probe acquisition and ends when the controls take effect. The first
crossing of the 50 ppm excess over baseline under zero controls is an offline
diagnostic for the synthetic drift model. Use `--save` to keep the results JSON
and detector files.
