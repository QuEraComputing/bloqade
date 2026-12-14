from itertools import product

import stim
import pytest
from bloqade.stim import Circuit
from bloqade.qubit import stmts as qubit
from bloqade.squin.gate import stmts as gate

from bloqade import squin
from bloqade.gemini import physical
from bloqade.gemini.physical import qec
from bloqade.gemini.physical.qec import five_qubit as five


@squin.kernel
def classical_cnot():
    q = squin.qalloc(2)
    squin.x(q[0])
    squin.cx(q[0], q[1])
    return squin.broadcast.measure(q)


def test_cnot_without_ancillas():
    code = qec.FiveQubit(use_ancillas=False)
    kernel = qec.LowerToPhysical(code).emit(classical_cnot)
    task = physical.GeminiPhysicalSimulator().task(kernel)
    assert task.noiseless_tsim_circuit.stim_circuit.num_qubits == 10
    shots = task.run(shots=4, with_noise=False)
    assert shots.observables == [[True, True]] * 4
    assert shots.detectors == [[]] * 4


@pytest.mark.parametrize(
    "code, records", [(qec.FiveQubit(), 16), (qec.FiveQubit(use_ancillas=False), 0)]
)
def test_cnot_in_the_x_basis(code, records):
    @squin.kernel
    def phase_kickback():
        q = squin.qalloc(2)
        squin.x(q[1])
        squin.broadcast.h(q)
        squin.cx(q[0], q[1])
        squin.broadcast.h(q)
        return squin.broadcast.measure(q)

    kernel = qec.LowerToPhysical(code).emit(
        phase_kickback, readout=code.decoded_readout
    )
    rows = (
        physical.GeminiPhysicalSimulator().task(kernel).run(shots=4, with_noise=False)
    )
    for control, target in rows.return_values:
        assert list(control[:5]) == list(target) == [0, 0, 0, 0, 1]
        assert list(control[5:]) == [0] * records


def test_flag_disambiguates_two_cnot_faults():
    code = qec.FiveQubit()
    simulator = physical.GeminiPhysicalSimulator()

    def run_fault(check, target, pauli, readout=code.decoded_readout):
        kernel = qec.LowerToPhysical(code).emit(classical_cnot, readout=readout)
        measurement = next(
            op for op in kernel.callable_region.walk() if isinstance(op, qubit.Measure)
        )
        # The control's records alternate syndrome and flag bits.
        atoms = measurement.qubits.owner.values
        meters, targets = atoms[5:21:2], atoms[21:]
        cx = next(
            op
            for op in kernel.callable_region.walk()
            if isinstance(op, gate.CX)
            and op.controls.owner.values == (meters[check],)
            and op.targets.owner.values == (targets[target],)
        )
        pauli(cx.controls).insert_after(cx)
        pauli(cx.targets).insert_after(cx)
        return simulator.task(kernel).run(shots=1, with_noise=False)

    # A meter fault at check six spreads to further data atoms and its flag.
    hook, target = run_fault(5, 2, gate.X).return_values[0]
    other, other_target = run_fault(6, 4, gate.Y).return_values[0]
    assert list(hook[:4]) == list(other[:4])
    assert list(target[:4]) == list(other_target[:4])
    assert [i for i in range(5, 21) if hook[i] != other[i]] == [5 + 11]
    # Default readout exposes the same 16 CNOT records as detectors.
    assert run_fault(5, 2, gate.X, readout=None).detectors[0] == list(hook[5:])
    assert (target[4], other_target[4]) == (0, 1)
    assert (
        five.correct_cnot(hook, target)
        == five.correct_cnot(other, other_target)
        == (1, 1)
    )


def test_all_single_faults_recover_the_logical_pauli_frame():
    # Directly propagate Pauli errors on the elementary operands of the exported
    # Gemini CNOT. The decoder independently uses an encoded Bell-pair experiment.
    suffix = stim.Tableau(26)
    suffix.append(Circuit(five._encode_probes).to_tableau().inverse(), range(10))
    for gate_op in reversed(list(Circuit(five._cnot_probe))):
        gate_tableau = stim.Tableau.from_named_gate(gate_op.name)
        width = len(gate_tableau)
        targets = [t.value for t in gate_op.targets_copy()]
        for i in reversed(range(0, len(targets), width)):
            wires = targets[i : i + width]
            for error in product(range(4), repeat=width):
                if not any(error):
                    continue
                fault = stim.PauliString(26)
                for wire, pauli in zip(wires, error, strict=True):
                    fault[wire] = pauli
                result = suffix(fault)
                # Z measurements flip on X or Y. The decoded qubits are 4 and 9.
                flipped = [pauli in (1, 2) for pauli in result]
                frame = five.cnot_frame(flipped[10:], flipped[:4] + flipped[5:9])
                assert (frame[0], frame[1]) == (result[4], result[9])
            suffix.prepend(gate_tableau, wires)
