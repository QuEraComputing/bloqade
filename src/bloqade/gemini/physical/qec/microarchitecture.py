"""Physical kernels for a Gemini code with one logical qubit per block."""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, final
from functools import cached_property
from collections.abc import Sequence

from kirin import ir
from bloqade.types import Register
from kirin.dialects import ilist
from bloqade.lanes.bytecode.encoding import LocationAddress

from bloqade.gemini import new_at, physical

Locations = ilist.IList[LocationAddress, Any]


@physical.kernel(verify=False)
def terminal_measure(blocks: ilist.IList[Register, Any]):
    """Measure all blocks together and return one list of bits per block.

    Supply every allocated block once, in the desired readout order. Each
    block has the same positive width.
    """
    qubits = blocks[0]
    for i in range(1, len(blocks)):
        qubits = qubits + blocks[i]
    bits = physical.broadcast.measure(qubits)
    width = len(blocks[0])

    def block_bits(i: int):
        return bits[i * width : (i + 1) * width]

    return ilist.map(block_bits, ilist.range(len(blocks)))


class Microarchitecture(ABC):
    """Define a single-logical-qubit code with physical Gemini kernels.

    Declare ``locations[block][i]`` as the initial Gemini ``LocationAddress``
    of atom ``i`` in logical block ``block``. Each row has the same positive
    width. All sites are distinct. Logical allocations consume rows in order.

    Implement the following operations as physical kernels, typically with
    ``@physical.kernel(verify=False)`` so they can be inlined into a complete
    circuit. Each qubit register is an ``IList[Qubit, N]``. Its companion
    location row is an ``IList[LocationAddress, N]`` in the same atom order.
    Use ``bloqade.types.Register`` and ``qec.Locations`` as kernel type hints.
    These addresses describe the initial placement throughout the circuit.

    * ``initialize(qubits, locations) -> None`` prepares logical zero using
      the atoms the base allocator has pinned at ``locations``.
    * A single-block gate such as ``h(qubits, locations) -> None`` acts on
      one register. Use the SQuIN gate name, including the ``_adj`` suffix.
    * A two-block gate takes ``(first, second, first_locations, second_locations)``
      and returns ``None``. For controlled gates the control register is first.
    * ``detectors(bits)`` takes one block's Z measurements in atom order and
      returns a list of detector parities. ``observable(bits)`` takes the same
      ``IList[MeasurementResult, N]`` and returns one logical Z observable.
    """

    locations: ClassVar[Sequence[Sequence[LocationAddress]]] = ()
    x: ir.Method | None = None
    h: ir.Method | None = None
    z: ir.Method | None = None
    cz: ir.Method | None = None
    detectors: ir.Method | None = None
    observable: ir.Method | None = None
    terminal_measure = terminal_measure

    @property
    @abstractmethod
    def initialize(self) -> ir.Method:
        """Physical kernel that prepares logical zero in one allocated block."""

    @final
    @cached_property
    def allocate(self) -> ir.Method:
        """Return the base kernel ``allocate(location_row) -> Register``.

        The input is one ordered row of initial sites. The output contains
        the corresponding physical qubits after ``initialize``.
        """
        initialize = self.initialize

        @physical.kernel(verify=False)
        def allocate(locations: Locations) -> Register:
            def pin(site: LocationAddress):
                return new_at(site.zone_id, site.word_id, site.site_id)

            qubits = ilist.map(pin, locations)
            initialize(qubits, locations)
            return qubits

        return allocate

    @cached_property
    def cx(self) -> ir.Method | None:
        """Build a controlled X from the code's H and CZ, when available."""
        h, cz = self.h, self.cz
        if h is None or cz is None:
            return None

        @physical.kernel(verify=False)
        def cx(
            control: Register,
            target: Register,
            control_locations: Locations,
            target_locations: Locations,
        ):
            h(target, target_locations)
            cz(control, target, control_locations, target_locations)
            h(target, target_locations)

        return cx

    @cached_property
    def default_post_processing(self) -> ir.Method:
        """Return a readout kernel taking an IList of registers in measurement order.

        Its result is a pair of flat lists of detectors and logical observables.
        """
        detectors, observable = self.detectors, self.observable
        if detectors is None or observable is None:
            raise NotImplementedError(
                f"{type(self).__name__} must define detectors and observable "
                "for default post-processing"
            )

        @physical.kernel(verify=False)
        def post_process(blocks: ilist.IList[Register, Any]):
            bits = terminal_measure(blocks)
            dets = detectors(bits[0])
            obs = ilist.IList([observable(bits[0])])
            for i in range(1, len(blocks)):
                dets = dets + detectors(bits[i])
                obs = obs + [observable(bits[i])]
            return dets, obs

        return post_process
