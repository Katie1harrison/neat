from typing import Tuple

from beliefmatching import detector_error_model_to_check_matrices
from galois import FieldArray
from ldpc.bplsd_decoder import BpLsdDecoder
from numpy import atleast_1d, where
from stim import Circuit, CircuitInstruction, CircuitRepeatBlock, target_rec

from qec.decoder.utils import SimulatorConfig
from qec.scheduler import CodeLayout, Schedule


class NoiseSimulator:
    def __init__(
        self, layout: CodeLayout, logical_ops: FieldArray, cfg: SimulatorConfig = None
    ):
        # there are two different kind of return type for qldpc.CSSCode.get_logical_ops
        # one shape is (2,k,2*n) in oldder version
        # one shape is (2*k,2*n) in newest version
        # here we only consider the first case and
        # add check func to handle the second case
        self.layout: CodeLayout = layout

        self.z_operators = self.handle_operators(logical_ops)

        if not cfg:
            self.cfg: SimulatorConfig = SimulatorConfig()

        self.cir: Circuit = None

    def handle_operators(self, operators: FieldArray) -> FieldArray:
        if len(operators.shape) == 2:
            double_k, double_n = operators.shape
            return operators.reshape(2, double_k // 2, double_n)[1]
        elif len(operators.shape) == 3:
            return operators[1]
        else:
            raise ValueError(f"a wrong operators with shape={len(operators.shape)}")

    def _initial_circuit(self):
        self.cir = Circuit()
        self.cir.append("R", self.layout.all_qubits)
        self.cir.append("X_ERROR", self.layout.data_qubits, self.cfg.initial_error)
        self.cir.append("TICK")

    def _stabilizer_measurement_circuit(self, schedule: Schedule, cir: Circuit):
        """stabilizer measurement circuit construction"""

        cir.append("H", self.layout.x_ancillas)
        cir.append("TICK")

        for layer in schedule:
            worked_qubits = layer.qubits

            single_qubits = set(self.layout.all_qubits)
            single_qubits.difference_update(worked_qubits)

            cir.append("CX", worked_qubits)
            cir.append("DEPOLARIZE2", worked_qubits, self.cfg.measure_error)

            if single_qubits:
                cir.append("DEPOLARIZE1", sorted(single_qubits), self.cfg.measure_error)

            cir.append("TICK")

        cir.append("H", self.layout.x_ancillas)
        cir.append("TICK")

        cir.append("X_ERROR", self.layout.ancillas, self.cfg.measure_error)
        cir.append("MR", self.layout.ancillas)

        cir.append("X_ERROR", self.layout.ancillas, self.cfg.measure_error)

    def _detector_z(self, cir: Circuit):
        """only z detectors, no x detectors"""
        detector_shift = 0
        z_detector_flag = 0

        for ancilla in self.layout.ancillas[::-1]:
            detector_shift -= 1
            if ancilla in self.layout.z_ancillas:
                local_index = (
                    self.layout.num_x_ancilla - 1 - ancilla % self.layout.num_x_ancilla
                )
                cir.append(
                    "DETECTOR",
                    [target_rec(detector_shift)],
                    [z_detector_flag, local_index, 0],
                )
                # Problem: check the z_detector_flag here

    def detector_zx(self, cir: Circuit):
        """z and x detectors"""
        detector_shift = 0
        for ancilla in self.layout.ancillas[::-1]:
            detector_shift -= 1
            if ancilla in self.layout.z_ancillas:
                z_detector_flag = 0
                local_index = (
                    self.layout.num_z_ancilla - 1 - ancilla % self.layout.num_z_ancilla
                )
                cir.append(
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
                cir.append(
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
        self._stabilizer_measurement_circuit(schedule=schedule, cir=repeat_block)
        repeat_block.append("SHIFT_COORDS", [], [0, 0, 1])

        self.detector_zx(cir=repeat_block)

        return repeat_block

    def _data_measurement(self, cir: Circuit, schedule: Schedule):
        # measure all data qubits
        cir.append("X_ERROR", self.layout.data_qubits, self.cfg.measure_error)
        cir.append("M", self.layout.data_qubits)

        detector_shift_list = [
            (-self.layout.num_qubits + i) for i in range(self.layout.num_qubits)
        ]
        for i, qubit in enumerate(self.layout.all_qubits):
            if qubit in self.layout.z_ancillas:
                rec = []
                rec.append(target_rec(detector_shift_list[i]))

                # one stabilizer check - many data qubits
                relate_data_qubits = schedule.related_qubits(qubit)
                for check_qubit in relate_data_qubits:
                    rec.append(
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
                cir.append("DETECTOR", rec, [z_detector_flag, local_index, 1])
        return detector_shift_list

    def check_schedule(self, schedule: Schedule):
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

    def _build_cir(self, schedule: Schedule):
        self._initial_circuit()
        self._stabilizer_measurement_circuit(schedule=schedule, cir=self.cir)

        self._detector_z(self.cir)

        repeat_block = self._build_repeat_block(schedule=schedule)

        self.cir.append(CircuitRepeatBlock(self.cfg.repeat_time, repeat_block))

        detector_shift_list = self._data_measurement(cir=self.cir, schedule=schedule)

        for i, z_operator in enumerate(self.z_operators):
            rec = []
            logical_z_operator = atleast_1d(z_operator)
            data_qubits = [
                self.layout.data_qubits[j - self.layout.num_data]
                for j in where(logical_z_operator == 1)[0]
            ]
            for i, qubit in enumerate(self.layout.all_qubits):
                if qubit in data_qubits:
                    rec.append(target_rec(detector_shift_list[i]))
            self.cir.append(CircuitInstruction("OBSERVABLE_INCLUDE", rec, [i]))

    def _decoder(self) -> Tuple[float, float]:
        if not self.cir:
            raise ValueError("circuit is not be constructed")

        sampler = self.cir.compile_detector_sampler()

        syndrome_matrix, actual_observables = sampler.sample(
            shots=self.cfg.shots, separate_observables=True
        )

        model = self.cir.detector_error_model()

        matrices = detector_error_model_to_check_matrices(
            model, allow_undecomposed_hyperedges=True
        )

        bplsd = BpLsdDecoder(
            matrices.check_matrix,
            channel_probs=matrices.priors,
            max_iter=20,
            lsd_order=14,
            bp_method="product_sum",
            lsd_method="lsd_cs",
            schedule="serial",
        )

        successful_decodes = 0
        successful_decodes_logical = 0

        K = matrices.observables_matrix.shape[0]

        for i in range(self.cfg.shots):
            corr = bplsd.decode(syndrome_matrix[i])
            if (
                (matrices.observables_matrix @ corr) % 2 == actual_observables[i]
            ).all():
                successful_decodes += 1

            # new method to calculate the logical accuracy
            successful_decodes_logical += (
                (matrices.observables_matrix @ corr) % 2 == actual_observables[i]
            ).sum()

        WER = (self.cfg.shots - successful_decodes) / self.cfg.shots
        LER = ((self.cfg.shots) * K - successful_decodes_logical) / (
            (self.cfg.shots) * K
        )

        return WER, LER

    def simulate(self, schedule: Schedule):

        self.check_schedule(schedule)
        self._build_cir(schedule)

        return self._decoder()
