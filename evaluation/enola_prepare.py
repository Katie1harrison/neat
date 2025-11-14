from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Any

import json
from loguru import logger

from codes import REGISTRY
from neat.auto_atom_compiler import AutoAtomCompiler
from neat.grid import AtomLocations
from neat.scheduler import CodeLayout, ScheduleInfo
import csv
from qiskit import qasm2, QuantumCircuit
from qiskit.transpiler.passes import RemoveBarriers
from qiskit.circuit.library.standard_gates import CZGate
logger.remove()

def rewrite_circuit(qc: QuantumCircuit) -> QuantumCircuit:
    # Remove all barriers
    qc2 = RemoveBarriers()(qc)

    # Replace CX instructions with CZ
    new_qc = QuantumCircuit(*qc2.qregs, *qc2.cregs)
    for instr, qargs, cargs in qc2.data:
        if instr.name == "cx":
            ctrl, targ = qargs
            new_qc.append(CZGate(), [ctrl, targ], [])
        else:
            new_qc.append(instr, qargs, cargs)

    return new_qc
for code_name, code_func in REGISTRY.items():
    schedule_path = Path(f"res/{code_name}/schedule.json")
    qasm_path = Path(f"res/{code_name}/{code_name}.qasm")
    
    if schedule_path.exists() and not qasm_path.exists():
        print(f"Processing {code_name}...")
        schedule = ScheduleInfo.from_json_file(schedule_path)
        qc = schedule.full_schedule.to_qc()
        qc = rewrite_circuit(qc)
        qasm2.dump(qc, qasm_path.as_posix())
    else:
        print(f"Skipping {code_name}, schedule.json not found or qasm already exists.")
