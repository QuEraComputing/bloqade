from typing import Literal

from bloqade.types import Qubit
from kirin.dialects import ilist
from bloqade.lanes.bytecode.encoding import LocationAddress
from bloqade.lanes.arch.gemini.logical import steane7_initialize

from bloqade.gemini import physical
from bloqade.gemini.steane_defaults import set_detector, set_observable

from .helpers import cx_from_cz_h
from .microarchitecture import Microarchitecture


class Steane7(Microarchitecture):
    """One [[7,1,3]] Steane block per even word in Gemini's physical gate zone."""

    locations = tuple(
        tuple(LocationAddress(word_id=word, site_id=site) for site in range(7))
        for word in range(0, 20, 2)
    )
    x = physical.broadcast.x
    z = physical.broadcast.z
    h = physical.broadcast.h
    cz = physical.broadcast.cz
    cx = cx_from_cz_h(cz, h)
    detectors = set_detector
    observable = set_observable

    @physical.kernel(verify=False)
    def initialize(qubits: ilist.IList[Qubit, Literal[7]]):
        steane7_initialize(0.0, 0.0, 0.0, qubits)
