import stim
import pytest
from bloqade.types import Register

from bloqade import squin
from bloqade.gemini import physical
from bloqade.gemini.physical import qec


def _gate_faults(ideal: stim.Circuit) -> stim.Circuit:
    """Put one fault location on every native gate from the encoded boundary."""
    # Only the input data encoder and the logical input choice precede the
    # first interaction with the fresh ancillas. Both are ideal in this test.
    start = next(
        i
        for i, inst in enumerate(ideal)
        if any(t.is_qubit_target and t.value >= 7 for t in inst.targets_copy())
    )
    noisy = ideal[:start]
    noisy.append("DEPOLARIZE1", range(ideal.num_qubits), 0.001)
    for inst in ideal[start:]:
        gate = stim.gate_data(inst.name)
        targets = inst.targets_copy()
        if gate.is_unitary:
            width = 2 if gate.is_two_qubit_gate else 1
            for i in range(0, len(targets), width):
                operands = targets[i : i + width]
                noisy.append(inst.name, operands)
                noisy.append(f"DEPOLARIZE{width}", operands, 0.001)
        elif inst.name == "M":
            noisy.append("M", targets, 0.001)
        else:
            noisy.append(inst)
    return noisy


def _check_distance_three(noisy: stim.Circuit):
    # In a Clifford circuit two faults XOR their detector and logical flips.
    # A lookup table that decodes every single fault also proves no pair can
    # flip the observable undetected. Identity is the no-fault case.
    corrections = {(): False}
    for error in noisy.detector_error_model():
        if error.type == "error":
            targets = error.targets_copy()
            syndrome = tuple(t.val for t in targets if t.is_relative_detector_id())
            flip = any(t.is_logical_observable_id() for t in targets)
            assert corrections.setdefault(syndrome, flip) == flip
    # Find an explicit weight-three witness for the matching upper bound.
    witness = noisy.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=3,
        dont_explore_edges_with_degree_above=3,
        dont_explore_edges_increasing_symptom_degree=False,
    )
    assert len(witness) == 3


@pytest.mark.parametrize(
    "code, gate_checks",
    [(qec.FlaggedSteane7(), 14), (qec.FlaggedSteane7(use_ancillas=False), 0)],
)
@pytest.mark.parametrize("measure_y", [False, True], ids=["Z-to-Z", "X-to-Y"])
def test_s_action_and_distance(measure_y, code, gate_checks):
    @squin.kernel
    def phase():
        q = squin.qalloc(1)
        if measure_y:
            squin.h(q[0])
        else:
            squin.x(q[0])
        squin.s(q[0])
        return squin.broadcast.measure(q)

    @physical.kernel(verify=False)
    def prepare_y(data: Register):
        # S on every data atom is logical S†. Applying H next measures +Y_L.
        physical.broadcast.s(data)
        physical.broadcast.h(data)

    y_readout = qec.Readout(
        prepare=prepare_y, detectors=code.detectors, observable=code.observable
    )
    kernel = qec.LowerToPhysical(code).emit(
        phase, readout=y_readout if measure_y else None
    )
    task = physical.GeminiPhysicalSimulator().task(kernel)
    shots = task.run(shots=8, with_noise=False)
    assert shots.detectors == [[False] * (3 + gate_checks)] * 8
    assert shots.observables == [[not measure_y]] * 8

    ideal = task.noiseless_tsim_circuit.stim_circuit
    if not gate_checks:
        assert ideal.num_qubits == 7
        return

    _check_distance_three(_gate_faults(ideal))
    if measure_y:
        # Z after the phase on the parity accumulator spreads to logical Z.
        # Both cat X parities flag it. The output code checks all stay quiet.
        faulty = stim.Circuit()
        for inst in ideal:
            faulty.append(inst)
            if inst.name == "S" and inst.targets_copy() == [stim.GateTarget(0)]:
                faulty.append("Z_ERROR", 0, 1)
        shot = faulty.compile_detector_sampler().sample(1, append_observables=True)[0]
        assert shot.nonzero()[0].tolist() == [11, 13, 17]
