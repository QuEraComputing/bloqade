from bloqade.types import Register
from bloqade.lanes.bytecode.encoding import LocationAddress

from bloqade.gemini import physical

from .microarchitecture import Readout, Microarchitecture


@physical.kernel(verify=False)
def _s_without_ancillas(q: Register):
    physical.cz(q[0], q[2])
    physical.broadcast.s(q[::2])


class FourQubit(Microarchitecture):
    """The [[4,1,2]] code with stabilizers XXXX, ZZII and IIZZ.

    We use the codewords of Leung et al. (https://arxiv.org/abs/quant-ph/9704002),
    with logical X = X0 X1 and Z = Z0 Z2. Set `use_ancillas=False` to apply
    S directly as S0 S2 CZ02 without fault detection by the flag.

    By default, each S gate allocates one fresh flag in addition to the four
    data atoms. The compiler chooses its location. Each call returns its
    flag for ``s_detectors`` at terminal measurement.

    On an encoded input, any single Pauli fault in the flagged S
    either raises the flag, changes a stabilizer, or acts trivially. Full
    syndrome extraction also requires the XXXX check. Terminal Z readout
    gives the two ZZ checks, then one flag bit per S in execution order.
    """

    locations = tuple(
        tuple(LocationAddress(word, site) for site in range(4))
        for word in range(0, 20, 2)
    )

    def __init__(self, *, use_ancillas: bool = True):
        if not use_ancillas:
            self.s = _s_without_ancillas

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
    def s(q: Register) -> Register:
        """Apply S to the parity of q[0] and q[2] using S0 S2 CZ02.

        The CZ gadget follows Fig. 2(b) of Chao and Reichardt
        (https://arxiv.org/pdf/1705.05365#page=2). Reversing its last two
        entangling gates lets one fault produce an unflagged Z0 Z2. The H
        on exit converts the flag's X measurement to a terminal Z measurement.
        """
        flags = physical.qalloc(1)
        f = flags[0]
        physical.h(f)
        physical.cx(f, q[2])
        physical.cz(q[0], q[2])
        physical.cz(f, q[0])
        physical.cx(f, q[2])
        physical.h(f)
        physical.broadcast.s(q[::2])
        return flags

    @physical.kernel(verify=False)
    def detectors(bits):
        return [
            physical.set_detector(bits[:2], [0]),
            physical.set_detector(bits[2:4], [1]),
        ]

    @physical.kernel(verify=False)
    def s_detectors(bits):
        return [physical.set_detector(bits, [])]

    @physical.kernel(verify=False)
    def observable(bits):
        return physical.set_observable([bits[0], bits[2]])

    @physical.kernel(verify=False)
    def prepare_y(q: Register):
        physical.s_adj(q[0])
        physical.broadcast.h(q[:2])

    @physical.kernel(verify=False)
    def observable_y(bits):
        return physical.set_observable(bits[:3])

    # Y0 X1 Z2 readout preserves the S flags but cannot check both ZZ pairs.
    read_y = Readout(prepare=prepare_y, observable=observable_y)
