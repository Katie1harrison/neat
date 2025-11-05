"""
the class of 'StimNoiseSimulator' to build noise stim circuit and decoder it
"""

from typing import Optional, Tuple

from beliefmatching import detector_error_model_to_check_matrices
from galois import FieldArray
from ldpc.bplsd_decoder import BpLsdDecoder
from loguru import logger
from numpy import atleast_1d, where, sqrt
from stim import (  # pylint: disable=E0611
    Circuit,
    CircuitInstruction,
    CircuitRepeatBlock,
    target_rec,
)

from neat.decoder.config import DecoderConfig
from neat.scheduler import CodeLayout, Schedule


def _decode_batch(
    syndrome_slice,
    actual_slice,
    check_matrix,
    observables_matrix,
    priors,
):
    """Decode a batch of shots using a fresh ``BpLsdDecoder`` instance."""

    bplsd = BpLsdDecoder(
        check_matrix,
        channel_probs=priors,
        max_iter=20,
        lsd_order=14,
        bp_method="product_sum",
        lsd_method="lsd_cs",
        schedule="serial",
    )

    successful_decodes = 0
    successful_decodes_logical = 0

    for i in range(syndrome_slice.shape[0]):
        corr = bplsd.decode(syndrome_slice[i])
        parity = (observables_matrix @ corr) % 2
        if (parity == actual_slice[i]).all():
            successful_decodes += 1
        successful_decodes_logical += (parity == actual_slice[i]).sum()

    return successful_decodes, successful_decodes_logical


class StimSimulator:
    """A simulator to simulate stim noisy circuit and decoder"""

    def __init__(
        self,
        layout: CodeLayout,
        logical_ops: FieldArray,
        config: Optional[DecoderConfig] = None,
    ) -> None:
        """Initialize the simulator for a given code layout and logical operators."""

        # there are two different kind of return type
        # for qldpc.CSSCode.get_logical_ops()
        # one shape is (2,k,2*n) in older version (before 0.0.21)
        # one shape is (2*k,2*n) in newest version
        # here we only consider the first case and
        # add check func to handle the second case
        self.layout: CodeLayout = layout

        self.z_operators = self._extract_z_operators(logical_ops)
        self.config: DecoderConfig = config or DecoderConfig()

        self.circuit: Optional[Circuit] = None

        logger.debug(
            "Initialized StimNoiseSimulator with {} qubits", self.layout.num_qubits
        )

    def _extract_z_operators(self, operators: FieldArray) -> FieldArray:
        if len(operators.shape) == 2:
            double_k, double_n = operators.shape
            return operators.reshape(2, double_k // 2, double_n)[1]
        elif len(operators.shape) == 3:
            return operators[1]
        else:
            raise ValueError(f"a wrong operators with shape={len(operators.shape)}")

    def _initialize_circuit(self) -> None:
        self.circuit = Circuit()
        self.circuit.append("R", self.layout.all_qubits)
        self.circuit.append(
            "X_ERROR", self.layout.data_qubits, self.config.initial_error
        )
        self.circuit.append("TICK")

    def _build_stabilizer_measurement_circuit(
        self, schedule: Schedule, circuit: Circuit
    ) -> None:
        """Construct the stabilizer measurement portion of the circuit."""

        circuit.append("H", self.layout.x_ancillas)
        circuit.append("TICK")

        for layer in schedule:
            active_qubits = layer.qubits

            idle_qubits = set(self.layout.all_qubits)
            idle_qubits.difference_update(active_qubits)

            circuit.append("CX", active_qubits)
            circuit.append("DEPOLARIZE2", active_qubits, self.config.measure_error)

            if idle_qubits:
                circuit.append(
                    "DEPOLARIZE1", sorted(idle_qubits), self.config.measure_error
                )

            circuit.append("TICK")

        circuit.append("H", self.layout.x_ancillas)
        circuit.append("TICK")

        circuit.append("X_ERROR", self.layout.ancillas, self.config.measure_error)
        circuit.append("MR", self.layout.ancillas)

        circuit.append("X_ERROR", self.layout.ancillas, self.config.measure_error)

    def _add_z_detectors(self, circuit: Circuit) -> None:
        """Append only Z detectors to ``circuit``."""
        detector_shift = 0
        z_detector_flag = 0

        for ancilla in self.layout.ancillas[::-1]:
            detector_shift -= 1
            if ancilla in self.layout.z_ancillas:
                local_index = (
                    self.layout.num_x_ancilla - 1 - ancilla % self.layout.num_x_ancilla
                )
                circuit.append(
                    "DETECTOR",
                    [target_rec(detector_shift)],
                    [z_detector_flag, local_index, 0],
                )
                # Problem: check the z_detector_flag here

    def _add_zx_detectors(self, circuit: Circuit) -> None:
        """Append both Z and X detectors to ``circuit``."""
        detector_shift = 0
        for ancilla in self.layout.ancillas[::-1]:
            detector_shift -= 1
            if ancilla in self.layout.z_ancillas:
                z_detector_flag = 0
                local_index = (
                    self.layout.num_z_ancilla - 1 - ancilla % self.layout.num_z_ancilla
                )
                circuit.append(
                    "DETECTOR",
                    [
                        target_rec(detector_shift),
                        target_rec(detector_shift - self.layout.num_ancilla),
                    ],
                    [z_detector_flag, local_index, 0],
                )
            elif ancilla in self.layout.x_ancillas:
                x_detector_flag = 1
                local_index = (
                    self.layout.num_x_ancilla - 1 - ancilla % self.layout.num_x_ancilla
                )
                circuit.append(
                    "DETECTOR",
                    [
                        target_rec(detector_shift),
                        target_rec(detector_shift - self.layout.num_ancilla),
                    ],
                    [x_detector_flag, local_index, 0],
                )

    def _build_repeat_block(self, schedule: Schedule) -> Circuit:
        repeat_block = Circuit()
        repeat_block.append("TICK")
        self._build_stabilizer_measurement_circuit(
            schedule=schedule, circuit=repeat_block
        )
        repeat_block.append("SHIFT_COORDS", [], [0, 0, 1])

        self._add_zx_detectors(circuit=repeat_block)

        return repeat_block

    def _add_data_measurements(self, circuit: Circuit, schedule: Schedule):
        # measure all data qubits
        circuit.append("X_ERROR", self.layout.data_qubits, self.config.measure_error)
        circuit.append("M", self.layout.data_qubits)

        detector_shift_list = [
            (-self.layout.num_qubits + i) for i in range(self.layout.num_qubits)
        ]
        for i, qubit in enumerate(self.layout.all_qubits):
            if qubit in self.layout.z_ancillas:
                record_targets = [target_rec(detector_shift_list[i])]

                # one stabilizer check - many data qubits
                relate_data_qubits = schedule.related_qubits(qubit)
                for check_qubit in relate_data_qubits:
                    record_targets.append(
                        target_rec(
                            detector_shift_list[
                                self.layout.all_qubits.index(check_qubit)
                            ]
                        )
                    )
                local_index = (
                    self.layout.num_z_ancilla - 1 - qubit % self.layout.num_z_ancilla
                )
                z_detector_flag = 0
                circuit.append(
                    "DETECTOR", record_targets, [z_detector_flag, local_index, 1]
                )
        return detector_shift_list

    def _validate_schedule(self, schedule: Schedule) -> None:
        for layer in schedule:
            for gate in layer:
                if gate.control in self.layout.x_ancillas:
                    assert gate.target in self.layout.data_qubits
                elif gate.control in self.layout.data_qubits:
                    assert gate.target in self.layout.z_ancillas
                else:
                    raise ValueError(
                        f"wrong schedule, a gate {gate} not is x or z correct"
                    )

    def _build_circuit(self, schedule: Schedule) -> None:
        logger.debug("Building circuit with {} layers", len(schedule))

        self._initialize_circuit()
        self._build_stabilizer_measurement_circuit(
            schedule=schedule, circuit=self.circuit
        )

        self._add_z_detectors(self.circuit)

        repeat_block = self._build_repeat_block(schedule=schedule)

        self.circuit.append(CircuitRepeatBlock(self.config.repeat_time, repeat_block))

        detector_shift_list = self._add_data_measurements(
            circuit=self.circuit, schedule=schedule
        )

        for k, z_operator in enumerate(self.z_operators):
            record_targets = []
            logical_z_operator = atleast_1d(z_operator)
            data_qubits = [
                self.layout.data_qubits[j - self.layout.num_data]
                for j in where(logical_z_operator == 1)[0]
            ]
            for i, qubit in enumerate(self.layout.all_qubits):
                if qubit in data_qubits:
                    record_targets.append(target_rec(detector_shift_list[i]))
            self.circuit.append(
                CircuitInstruction("OBSERVABLE_INCLUDE", record_targets, [k])
            )

        logger.debug(
            "Finished building circuit",
        )

    def _decode(self) -> Tuple[float, float]:
        if not self.circuit:
            raise ValueError("circuit is not be constructed")

        logger.debug("Decoding {} shots", self.config.shots)

        if self.config.seed:
            sampler = self.circuit.compile_detector_sampler(seed=self.config.seed)
        else:
            sampler = self.circuit.compile_detector_sampler()

        syndrome_matrix, actual_observables = sampler.sample(
            shots=self.config.shots, separate_observables=True
        )

        model = self.circuit.detector_error_model()

        matrices = detector_error_model_to_check_matrices(
            model, allow_undecomposed_hyperedges=True
        )

        successful_decodes_word = 0
        successful_decodes_logical = 0
        K = matrices.observables_matrix.shape[0]
        num_workers = getattr(self.config, "num_workers", 1)
        chunk_size = (self.config.shots + num_workers - 1) // num_workers
        tasks = []
        for start in range(0, self.config.shots, chunk_size):
            end = min(start + chunk_size, self.config.shots)
            tasks.append(
                (
                    syndrome_matrix[start:end],
                    actual_observables[start:end],
                    matrices.check_matrix,
                    matrices.observables_matrix,
                    matrices.priors,
                )
            )

        if num_workers > 1:
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = [executor.submit(_decode_batch, *task) for task in tasks]
                for future in tqdm(
                    futures,
                    desc="Parallel decoding",
                    total=len(futures),
                    disable=self.config.tqdm,
                ):
                    succ, succ_logical = future.result()
                    successful_decodes_word += succ
                    successful_decodes_logical += succ_logical
        else:
            for task in tqdm(
                tasks, desc="Sequential decoding", disable=self.config.tqdm
            ):
                succ, succ_logical = _decode_batch(*task)
                successful_decodes_word += succ
                successful_decodes_logical += succ_logical

        wer = (self.config.shots - successful_decodes_word) / self.config.shots
        ler = ((self.config.shots) * K - successful_decodes_logical) / (
            (self.config.shots) * K
        )
        logger.info("Decoded circuit: WER {:.3f}, LER {:.3f}", wer, ler)
        wer_std = sqrt(wer * (1 - wer) / self.config.shots)
        ler_std = sqrt(ler * (1 - ler) / (self.config.shots * K))

        return wer, ler, wer_std, ler_std

    def simulate(self, schedule: Schedule):
        """simulate the noise stim circuit, and return decoder result"""
        logger.debug("Simulating schedule with {} layers", len(schedule))
        self._validate_schedule(schedule)
        self._build_circuit(schedule)

        return self._decode()
