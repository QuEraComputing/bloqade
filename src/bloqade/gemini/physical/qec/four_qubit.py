from typing import ClassVar

from bloqade.types import Register
from kirin.dialects import ilist
from bloqade.lanes.bytecode.encoding import LocationAddress

from bloqade.gemini import physical

from .microarchitecture import Microarchitecture, terminal_measure


class FourQubit(Microarchitecture):
    """The [[4,1,2]] code with stabilizers XXXX, ZZII and IIZZ.

    We use the codewords of Leung et al. (https://arxiv.org/abs/quant-ph/9704002),
    with logical X = X0 X1 and Z = Z0 Z2. Each even word holds four data sites
    and four sites available as fresh flags. The gate uses five atoms per call.

    On an encoded input, any single Pauli fault at a gate location in ``s``
    either raises the flag, changes a stabilizer, or acts trivially. Full
    syndrome extraction also requires the XXXX check. Terminal Z readout
    gives the two ZZ checks, then one flag bit per S in execution order.
    """

    locations = tuple(
        tuple(LocationAddress(word, site) for site in range(4))
        for word in range(0, 20, 2)
    )
    ancilla_locations = tuple(
        LocationAddress(word, site) for word in range(0, 20, 2) for site in range(4, 8)
    )
    ancillas_per_gate: ClassVar[dict[str, int]] = {"s": 1}

    @physical.kernel(verify=False)
    def initialize(q: Register):
        # Logical zero is (|0000> + |1111>)/sqrt(2).
        physical.h(q[0])
        for i in range(1, 4):
            physical.cx(q[0], q[i])

    @physical.kernel(verify=False)
    def x(q: Register):
        physical.broadcast.x(q[:2])

    @physical.kernel(verify=False)
    def z(q: Register):
        physical.broadcast.z(q[::2])

    @physical.kernel(verify=False)
    def s(q: Register, flags: Register):
        """Apply S to the parity of q[0] and q[2] using S0 S2 CZ02.

        The CZ gadget follows Fig. 2(b) of Chao and Reichardt
        (https://arxiv.org/pdf/1705.05365#page=2). Reversing its last two
        entangling gates lets one fault produce an unflagged Z0 Z2. The H
        on exit converts the flag's X measurement to a terminal Z measurement.
        """
        f = flags[0]
        physical.h(f)
        physical.cx(f, q[2])
        physical.cz(q[0], q[2])
        physical.cz(f, q[0])
        physical.cx(f, q[2])
        physical.h(f)
        physical.broadcast.s(q[::2])

    @physical.kernel(verify=False)
    def detectors(bits):
        checks = [
            physical.set_detector(bits[:2], [0]),
            physical.set_detector(bits[2:4], [1]),
        ]
        for i in range(4, len(bits)):
            checks = checks + [physical.set_detector([bits[i]], [i - 2])]
        return checks

    @physical.kernel(verify=False)
    def observable(bits):
        return physical.set_observable([bits[0], bits[2]])

    @physical.kernel(verify=False)
    def read_y(blocks):
        """Read logical Y = Y0 X1 Z2 and the individual S flags on each block."""
        for i in range(len(blocks)):
            block = blocks[i]
            physical.s_adj(block[0])
            physical.broadcast.h(block[:2])
        bits = terminal_measure(blocks)

        def read(row):
            for i in range(4, len(row)):
                physical.set_detector([row[i]], [i - 4])
            return physical.set_observable(row[:3])

        return ilist.map(read, bits)
