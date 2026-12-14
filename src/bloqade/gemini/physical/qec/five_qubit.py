"""Pieceable CNOT for the five-qubit perfect code.

Based on Ryan-Anderson et al. (https://arxiv.org/abs/2208.01863), Figs. 2, 3 and 12.
The intermediate check is a fixed sweep. Its eight syndrome and eight flag
qubits are measured at terminal readout. A decoder uses these sixteen
bits and the eight outgoing syndrome bits to recover from a single Pauli fault.
"""

from functools import cache
from collections.abc import Sequence

import stim
from bloqade.stim import Circuit
from bloqade.types import Qubit, Register
from kirin.dialects import ilist
from bloqade.lanes.bytecode.encoding import LocationAddress

from bloqade.gemini import physical

from .microarchitecture import Microarchitecture, terminal_measure


@physical.kernel(verify=False)
def _graph(q: Register):
    for i in range(5):
        physical.cz(q[i], q[(i + 1) % 5])


@physical.kernel(verify=False)
def _parity(q: Register):
    for i in range(4):
        physical.cx(q[i], q[4])


@physical.kernel(verify=False)
def _encode(q: Register):
    # Uniform even/odd parity strings with the five-cycle graph phases.
    # Input 4 carries the logical qubit, with Xbar=XXXXX, Zbar=ZZZZZ.
    physical.z(q[4])
    physical.broadcast.h(q[:4])
    _parity(q)
    _graph(q)


@physical.kernel(verify=False)
def _decode(q: Register):
    _graph(q)
    _parity(q)
    physical.broadcast.h(q[:4])
    physical.z(q[4])


@physical.kernel(verify=False)
def _check(q: Register, s: Qubit, f: Qubit, order, zs, ys):
    """Measure the signed check with CX in its local Pauli bases."""
    for i in zs:
        physical.h(q[i])
    for i in ys:
        physical.s_adj(q[i])
    physical.h(s)
    physical.cx(s, q[order[0]])
    physical.cx(s, f)
    for j in range(1, len(order) - 1):
        physical.cx(s, q[order[j]])
    physical.cx(s, f)
    physical.cx(s, q[order[-1]])
    physical.h(s)
    physical.x(s)  # All eight signed stabilizers have a minus sign.
    for i in ys:
        physical.s(q[i])
    for i in zs:
        physical.h(q[i])


@physical.kernel(verify=False)
def _first_piece(control: Register, target: Register):
    q = control + target
    ends = [q[0], q[4], q[5], q[9]]
    physical.broadcast.h(ends)
    physical.broadcast.s(ends)
    physical.broadcast.y([q[2], q[7]])
    active = [0, 2, 4]
    for i in range(3):
        physical.cx(control[active[i]], target[active[i]])
    for i in range(3):
        physical.cx(control[active[i]], target[active[(i + 2) % 3]])


@physical.kernel(verify=False)
def _second_piece(control: Register, target: Register):
    q = control + target
    ends = [q[0], q[4], q[5], q[9]]
    active = [0, 2, 4]
    for i in range(3):
        physical.cx(control[active[i]], target[active[(i + 1) % 3]])
    physical.broadcast.y([q[2], q[7]])
    physical.broadcast.s_adj(ends)
    physical.broadcast.h(ends)


@physical.kernel(verify=False)
def _cnot(control: Register, target: Register) -> Register:
    """Return eight pairs of syndrome and flag atoms in check order."""
    a = physical.qalloc(16)
    _first_piece(control, target)

    q = control + target
    # Fig. 2(b) gives the signed joint stabilizers after the first six CNOTs.
    # For check 1 interchange interactions 2 and 3 of Fig. 12 for a fixed
    # sweep. For check 4 use the Y on control site 4 specified in Fig. 2(b).
    _check(q, a[0], a[1], [0, 2, 1, 7, 4, 9], [1, 4], [0])
    _check(q, a[2], a[3], [0, 1, 2, 3], [0, 1, 2], [])
    _check(q, a[4], a[5], [1, 2, 3, 4], [2, 3, 4], [])
    _check(q, a[6], a[7], [0, 5, 2, 3, 4, 9], [0, 3], [4])
    _check(q, a[8], a[9], [5, 6, 7, 8], [], [8])
    _check(q, a[10], a[11], [0, 5, 6, 7, 8, 4], [0, 5, 6, 7, 4], [])
    _check(q, a[12], a[13], [0, 2, 6, 7, 8, 9], [0, 2, 7, 8, 9], [])
    _check(q, a[14], a[15], [6, 7, 8, 9], [], [6])

    _second_piece(control, target)
    return a


@physical.kernel(verify=False)
def _cnot_without_ancillas(control: Register, target: Register):
    _first_piece(control, target)
    _second_piece(control, target)


class FiveQubit(Microarchitecture):
    """Two canonical [[5,1,3]] blocks with a pieceable CNOT.

    By default each CNOT uses 16 fresh atoms. Set `use_ancillas=False`
    to skip the intermediate checks and keep all nine data CNOTs.
    Without the check records, `correct_cnot` cannot correct faults.

    Default readout reports the uncorrected five-bit Z parity of each block
    as an observable. With ancillas, it also reports each intermediate
    syndrome and flag bit as a detector.
    To correct a CNOT at a clean encoding/readout boundary,
    pass `readout=code.decoded_readout` to the lowerer and call
    `correct_cnot(control_row, target_row)` on each shot.
    Logical H decodes and re-encodes without fault protection.
    The inverse encoder supplies the outgoing syndrome by destructive readout.
    It and state preparation are ideal boundaries in the single-fault test.
    Inside those boundaries a fault can be a one- or two-qubit Pauli on the
    operands of one physical gate, a single input Pauli or a flipped record.
    """

    locations = tuple(
        tuple(LocationAddress(word_id=word, site_id=site) for site in range(5))
        for word in (0, 2)
    )
    initialize = _encode
    x = physical.broadcast.x
    z = physical.broadcast.z

    def __init__(self, *, use_ancillas: bool = True):
        if not use_ancillas:
            self.cx = _cnot_without_ancillas

    @physical.kernel(verify=False)
    def h(q: Register):
        _decode(q)
        physical.h(q[4])
        _encode(q)

    cx = _cnot

    @physical.kernel(verify=False)
    def cx_detectors(bits):
        def record(i: int):
            return physical.set_detector([bits[i]], [i])

        return ilist.map(record, ilist.range(len(bits)))

    @physical.kernel(verify=False)
    def observable(bits):
        return physical.set_observable(bits)

    @physical.kernel(verify=False)
    def decoded_readout(blocks):
        """Return four outgoing syndromes, logical Z, then records per block."""
        for i in range(len(blocks)):
            _decode(blocks[i][:5])
        return terminal_measure(blocks)


@physical.kernel(verify=False)
def _cnot_probe():
    q = physical.qalloc(10)
    _cnot(q[:5], q[5:])


@physical.kernel(verify=False)
def _encode_probes():
    q = physical.qalloc(10)
    _encode(q[:5])
    _encode(q[5:])


@cache
def _cnot_frames():
    """Enumerate single faults of the gadget using encoded Bell pairs as probes.

    The four final Bell parities separately identify an X and a Z frame bit
    on each arbitrary logical input. Each Stim error-model term is one fault
    signature. A collision with a different logical effect invalidates the
    schedule even if that fault has a very small probability.
    """
    circuit = stim.Circuit("H 26 27\nCX 26 4 27 9\nCX 26 27")
    encode = Circuit(_encode_probes)
    circuit += encode
    # Nonzero probabilities expose all Pauli faults. Their rates are unused.
    circuit.append("DEPOLARIZE1", range(26), 0.001)
    for gate in Circuit(_cnot_probe):
        width = 2 if stim.gate_data(gate.name).is_two_qubit_gate else 1
        targets = gate.targets_copy()
        for i in range(0, len(targets), width):
            wires = targets[i : i + width]
            circuit.append(gate.name, wires)
            circuit.append(f"DEPOLARIZE{width}", wires, 0.001)
    circuit += encode.inverse()
    circuit.append("M", range(10, 26), 0.001)
    circuit.append("M", [0, 1, 2, 3, 5, 6, 7, 8])
    circuit += stim.Circuit("CX 26 4 27 9\nH 26 27\nM 4 26 9 27")
    for i in range(24):
        circuit.append("DETECTOR", [stim.target_rec(i - 28)])
    for i in range(4):
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - 4)], i)

    frames = {0: 0}
    for term in circuit.detector_error_model():
        if term.type != "error":
            continue
        syndrome = frame = 0
        for target in term.targets_copy():
            if target.is_relative_detector_id():
                syndrome |= 1 << target.val
            elif target.is_logical_observable_id():
                frame |= 1 << target.val
        if frames.setdefault(syndrome, frame) != frame:
            raise RuntimeError("Indistinguishable single faults have different frames")
    return frames


def cnot_frame(records: Sequence[int], outgoing: Sequence[int]) -> stim.PauliString:
    """Recover the logical Pauli frame of one CNOT with at most one fault.

    Supply the sixteen alternating signed-check and flag bits in gate order
    and the first four bits of each block's ideal decoded readout, control
    first. The result acts on the decoded control and target, respectively.
    Beyond one fault a signature can be absent or alias a lower-weight fault.
    """
    if len(records) != 16 or len(outgoing) != 8:
        raise ValueError("Expected 16 CNOT record bits and 8 outgoing syndrome bits")
    key = 0
    for i, bit in enumerate((*records, *outgoing)):
        if bit not in (0, 1):
            raise ValueError("Expected binary measurement outcomes")
        key |= int(bit) << i
    try:
        frame = _cnot_frames()[key]
    except KeyError:
        raise ValueError("Syndrome is outside the single-fault model") from None
    return stim.PauliString("".join("IXZY"[(frame >> i) & 3] for i in (0, 2)))


def correct_cnot(control: Sequence[int], target: Sequence[int]) -> tuple[int, int]:
    """Correct a two-block decoded Z readout immediately following one CNOT."""
    if len(control) != 21 or len(target) != 5:
        raise ValueError("Expected the control and target rows from a single CNOT")
    frame = cnot_frame(control[5:], (*control[:4], *target[:4]))
    return int(control[4]) ^ (frame[0] in (1, 2)), int(target[4]) ^ (frame[1] in (1, 2))
