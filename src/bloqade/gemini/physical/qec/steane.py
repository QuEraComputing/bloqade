from typing import Literal

from kirin import ir
from bloqade.types import Qubit, Register
from kirin.dialects import ilist
from bloqade.lanes.bytecode.encoding import LocationAddress
from bloqade.lanes.arch.gemini.logical.upstream import (
    steane7_initialize,
    steane7_initialize_broadcast,
)

from bloqade.gemini import physical
from bloqade.gemini.steane_defaults import set_detector, set_observable

from .microarchitecture import Microarchitecture


@physical.kernel(verify=False)
def _initialize(qubits: ilist.IList[Qubit, Literal[7]]):
    steane7_initialize(0.0, 0.0, 0.0, qubits)


@physical.kernel(verify=False)
def _cy(control: Register, target: Register):
    physical.broadcast.sqrt_x_adj(target)
    physical.broadcast.cz(control, target)
    physical.broadcast.sqrt_x(target)


class Steane7(Microarchitecture):
    """One [[7,1,3]] Steane block per even word in Gemini's physical gate zone.

    Logical X and Z act on all seven atoms, so logical Y is minus the
    product of the seven physical Y operators. This reverses the direction
    of transversal S and sqrt(X), including the sqrt(X) gates in CY.
    """

    # Fill one word bus at a time. Eight of the nine encoder pairs
    # differ in a single site bit, so one site bus connects each pair.
    locations = tuple(
        tuple(
            LocationAddress(word_id=word, site_id=site)
            for site in (2, 6, 4, 0, 1, 5, 3)
        )
        for word in (*range(0, 20, 4), *range(2, 20, 4))
    )
    x = physical.broadcast.x
    y = physical.broadcast.y
    z = physical.broadcast.z
    h = physical.broadcast.h
    s = physical.broadcast.s_adj
    s_adj = physical.broadcast.s
    sqrt_x = physical.broadcast.sqrt_x_adj
    sqrt_x_adj = physical.broadcast.sqrt_x
    sqrt_y = physical.broadcast.sqrt_y
    sqrt_y_adj = physical.broadcast.sqrt_y_adj
    cx = physical.broadcast.cx
    cy = _cy
    cz = physical.broadcast.cz
    swap = physical.broadcast.swap
    detectors = set_detector
    observable = set_observable

    @property
    def initialize(self) -> ir.Method:
        return _initialize

    @property
    def initialize_broadcast(self) -> ir.Method | None:
        """Use the parallel encoder unless a subclass replaces initialization."""
        return steane7_initialize_broadcast if self.initialize is _initialize else None


class GeminiSteane7(Steane7):
    """Use Gemini's native Steane preparation at the start of the MOVE program."""

    native_initialization = True
    # Gemini expands logical site 0 to physical sites 0 through 6 in code order.
    locations = tuple(tuple(sorted(row)) for row in Steane7.locations)
