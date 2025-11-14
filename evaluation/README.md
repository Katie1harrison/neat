# Enola Comparison Pipeline

This directory contains scripts used to compare the `neat` results against the Enola framework. The workflow below summarizes the steps we follow once the physical layout and schedule have been produced.

## 1. Generate layout and schedule artifacts

1. Produce `locations.json` and `schedule.json` using the `neat` scheduling flow. These files describe the physical qubit layout and the operation schedule that will be consumed by the Enola pipeline.
2. Copy both JSON files into the working directory you will use for the Enola comparison.

## 2. Prepare Enola-compatible QASM

1. Run the helper script `enola_prepare.py` to translate the QEC Atom artifacts into a QASM program that Enola can ingest.
2. The script emits a QASM file that
   - expands all two-qubit interactions into explicit CZ gates, and
   - removes any barrier instructions.

   These adjustments align the circuit description with Enola's expectations.

## 3. Patch Enola to expose the data list

1. In Enola's `data_to_codegen` module, modify the return statement to also include the serialized data list, matching the change illustrated below:

   ```python
   data_list.append(data)
   return program_list, time_ms, time_codegen, time_placement, data_list
   ```

2. After applying the patch, save the emitted data sequence to `enola_data_list.json`. This file is consumed by the downstream Stim-based simulation.

## 4. Run the Stim evaluation

1. Use `enola_stim.py` (found in this directory) to parse the QASM output from step 2 together with `enola_data_list.json`.
2. The script reconstructs the circuit, feeds it into Stim, and records the simulation statistics needed for the comparison study.

Following the procedure above ensures that Enola and Neat consume identical circuit descriptions and that the resulting metrics are directly comparable.
