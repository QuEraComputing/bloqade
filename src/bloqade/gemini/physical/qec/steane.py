from typing import Literal

from bloqade.types import Qubit
from kirin.dialects import ilist
from bloqade.lanes.arch.gemini.logical import steane7_initialize

from bloqade.gemini import new_at, physical
from bloqade.gemini.logical.stdlib import set_detector, set_observable

from .microarchitecture import Microarchitecture


class Steane7(Microarchitecture):
    """One [[7,1,3]] Steane block per even word in Gemini's physical gate zone.

    Blocks 0 through 9 occupy sites 0 through 6 of words 0, 2, ..., 18.
    Each block starts in the encoded zero state.
    """

    capacity = 10
    x = physical.broadcast.x
    z = physical.broadcast.z
    h = physical.broadcast.h
    cz = physical.broadcast.cz
    detectors = set_detector
    observable = set_observable

    @physical.kernel(verify=False, aggressive_unroll=True)
    def allocate(block: int) -> ilist.IList[Qubit, Literal[7]]:
        def alloc_site(site: int) -> Qubit:
            return new_at(0, 2 * block, site)

        atoms = ilist.map(alloc_site, ilist.range(7))
        steane7_initialize(0.0, 0.0, 0.0, atoms)
        return atoms
