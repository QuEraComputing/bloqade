from typing import Literal

from bloqade.types import Qubit, Register
from kirin.dialects import ilist
from bloqade.lanes.bytecode.encoding import LocationAddress
from bloqade.lanes.arch.gemini.logical import steane7_initialize

from bloqade.gemini import physical
from bloqade.gemini.logical.stdlib import set_detector, set_observable

from .microarchitecture import Locations, Microarchitecture


class Steane7(Microarchitecture):
    """One [[7,1,3]] Steane block per even word in Gemini's physical gate zone."""

    locations = tuple(
        tuple(LocationAddress(word_id=word, site_id=site) for site in range(7))
        for word in range(0, 20, 2)
    )
    detectors = set_detector
    observable = set_observable

    @physical.kernel(verify=False)
    def initialize(qubits: ilist.IList[Qubit, Literal[7]], locations: Locations):
        steane7_initialize(0.0, 0.0, 0.0, qubits)

    @physical.kernel(verify=False)
    def x(qubits: Register, locations: Locations):
        physical.broadcast.x(qubits)

    @physical.kernel(verify=False)
    def z(qubits: Register, locations: Locations):
        physical.broadcast.z(qubits)

    @physical.kernel(verify=False)
    def h(qubits: Register, locations: Locations):
        physical.broadcast.h(qubits)

    @physical.kernel(verify=False)
    def cz(
        control: Register,
        target: Register,
        control_locations: Locations,
        target_locations: Locations,
    ):
        physical.broadcast.cz(control, target)
