# qec-atom

`qec-atom` provides tooling to generate, schedule, and validate stabilizer measurement circuits for low-density parity check (LDPC) quantum error-correcting codes.  The package wraps solver-based compilers, heuristic schedulers, and simulation utilities so you can explore multiple layout strategies from a single interface.

## Installation

The project targets Python 3.10 or newer.  We recommend creating a virtual environment before installing dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

The editable install exposes the `qec` package with all command-line and notebook examples in the repository.

## Key dependencies

The compiler leans on several scientific-computing and quantum-information packages:

- **[qldpc](https://pypi.org/project/qldpc/):** supplies CSS LDPC code definitions used as the main input to the compiler APIs.
- **[stim](https://github.com/quantumlib/Stim):** provides fast stabilizer circuit simulation for noise analysis in `StimNoiseSimulator`.
- **[qiskit](https://github.com/Qiskit/qiskit):** allows exported schedules to be rendered as `QuantumCircuit` objects for further compilation or visualization.
- **[ortools](https://developers.google.com/optimization):** powers the CP-SAT model used by the SMT-based visitation scheduler when searching for optimal circuit depth.
- **[networkx](https://networkx.org/) & [numpy](https://numpy.org/):** back graph-based coloring schedules and matrix manipulations for parity-check data.
- **[beliefmatching](https://github.com/quantumlib/beliefmatching) & [sympy](https://www.sympy.org/):** support optional decoding heuristics and algebraic utilities within the compiler.

Install extras listed in `pyproject.toml` if you plan to contribute or run the unit test suite.

## Package layout

The `src/qec` package is organized into a few high-level modules:

- **`auto_compiler.py`:** entry point exposing `AutoCompiler`, which orchestrates naive, graph-coloring, and SMT-based scheduling strategies for a given `CSSCode`.
- **`atom_compiler.py`:** extends visitation schedules with spatial layout variables so CP-SAT can reason about qubit placement inside hardware bounds.
- **`scheduler/`:** implements concrete scheduling approaches.  The `naive` and `coloring` modules build heuristic schedules, while `visitation` formulates CP-SAT models and `utils` converts schedules into portable representations (including Qiskit circuits).
- **`grid/`:** defines geometric primitives, predicates, and bounds used to place qubits and ancillae on two-dimensional lattices.
- **`decoder/`:** bundles noise simulation utilities (via Stim) together with configuration helpers for validating compiled schedules.
- **`registry.py`:** registry of available code layouts and predicates, enabling reproducible lookups by name when building compilers programmatically.

Example notebooks in the repository demonstrate end-to-end compilation flows, from loading LDPC codes through verifying generated circuits.
