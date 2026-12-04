from typing import Literal

from bloqade.types import Register, MeasurementResult
from kirin.dialects import ilist
from bloqade.lanes.bytecode.encoding import LocationAddress

from bloqade.gemini import physical

from .microarchitecture import Microarchitecture


@physical.kernel(verify=False)
def _repeat_rows(q: Register):
    """Fan out the first qubit of each three-qubit row to its two neighbors."""
    physical.broadcast.cx(q[::3], q[1::3])
    physical.broadcast.cx(q[::3], q[2::3])


@physical.kernel(verify=False)
def _collect_parity(q: Register):
    """XOR the three row leaders into the first qubit."""
    physical.cx(q[3], q[0])
    physical.cx(q[6], q[0])


class Shor9(Microarchitecture):
    """The [[9,1,3]] Shor code with three consecutive triples per block.

    Each triple repeats one bit. Flipping any two whole triples stabilizes
    the code. We choose logical Z = Z0 Z3 Z6 and logical X = X0 X1 X2,
    so a terminal Z measurement reads the logical bit as the row parity.
    Each block occupies two even Gemini words, with six atoms in the first
    and three in the second.
    """

    locations = tuple(
        tuple(
            LocationAddress(word_id=first + 2 * (i // 6), site_id=i % 6)
            for i in range(9)
        )
        for first in range(0, 20, 4)
    )

    @physical.kernel(verify=False)
    def initialize(q: Register):
        # Superpose all even-parity row leaders, then repeat each row.
        physical.broadcast.h(q[3::3])
        _collect_parity(q)
        _repeat_rows(q)

    @physical.kernel(verify=False)
    def x(q: Register):
        physical.broadcast.x(q[:3])

    @physical.kernel(verify=False)
    def z(q: Register):
        physical.broadcast.z(q[::3])

    @physical.kernel(verify=False)
    def h(q: Register):
        # Concentrate logical X and Z on q[0], apply H, then undo the CNOTs.
        _repeat_rows(q[:3])
        _collect_parity(q)
        physical.h(q[0])
        _collect_parity(q)
        _repeat_rows(q[:3])

    cx = physical.broadcast.cx

    @physical.kernel(verify=False)
    def cz(control: Register, target: Register):
        # The phase is -1 when both blocks have odd row parity.
        for c in range(0, 9, 3):
            for t in range(0, 9, 3):
                physical.cz(control[c], target[t])

    @physical.kernel(verify=False)
    def detectors(bits: ilist.IList[MeasurementResult, Literal[9]]):
        def check(i: int):
            return physical.set_detector([bits[i], bits[i + 1]], [i // 3, i % 3])

        return ilist.map(check, ilist.IList([0, 1, 3, 4, 6, 7]))

    @physical.kernel(verify=False)
    def observable(bits: ilist.IList[MeasurementResult, Literal[9]]):
        return physical.set_observable(bits[::3])
