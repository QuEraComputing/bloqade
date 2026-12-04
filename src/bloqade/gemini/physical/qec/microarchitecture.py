"""Physical kernels for a Gemini code with one logical qubit per block."""

from abc import ABC, abstractmethod
from typing import Any, ClassVar
from functools import cached_property
from collections.abc import Mapping, Sequence

from kirin import ir
from bloqade.types import Register
from kirin.dialects import ilist
from bloqade.lanes.bytecode.encoding import LocationAddress

from bloqade.gemini import physical


@physical.kernel(verify=False)
def terminal_measure(blocks: ilist.IList[Register, Any]):
    """Measure all blocks together and return one list of bits per block.

    Supply every allocated block once, in the desired readout order. A block
    can include a different number of ancilla records after its data.
    """
    qubits = blocks[0]
    for i in range(1, len(blocks)):
        qubits = qubits + blocks[i]
    bits = physical.broadcast.measure(qubits)
    end = len(blocks[0])
    rows = ilist.IList([bits[:end]])
    for i in range(1, len(blocks)):
        start = end
        end = start + len(blocks[i])
        rows = rows + [bits[start:end]]
    return rows


class Microarchitecture(ABC):
    """Define a single-logical-qubit code with physical Gemini kernels.

    Declare ``locations[block][i]`` as the initial Gemini ``LocationAddress``
    of atom ``i`` in logical block ``block``. Each row has the same positive
    width. All sites are distinct. Logical allocations consume rows in order.

    Implement the following operations as physical kernels, typically with
    ``@physical.kernel(verify=False)`` so they can be inlined into a complete
    circuit. Each register (``bloqade.types.Register``) contains one block's
    physical qubits in code order. Register element ``i`` is the atom initially
    pinned at ``locations[block][i]``.

    * ``initialize(qubits) -> None`` prepares logical zero in one register.
    * A single-block gate such as ``h(qubits) -> None`` acts on one register.
      Use the SQuIN gate name, including the ``_adj`` suffix.
    * A two-block gate takes ``(first, second)`` and returns ``None``.
      For controlled gates the control register is first.
    * A gate named in ``ancillas_per_gate`` takes an additional final register
      of that many fresh zero-state atoms. Each scalar invocation consumes
      successive sites in ``ancilla_locations``. Set the ancilla readout bases
      in the gate. At readout their bits follow the first operand's data, in
      invocation order. Other operands keep their own records.
    * ``detectors(bits)`` takes one block's Z measurements in atom order and
      returns a list of detector parities. ``observable(bits)`` takes the same
      ``IList[MeasurementResult, N]`` and returns one logical Z observable.
    """

    locations: ClassVar[Sequence[Sequence[LocationAddress]]] = ()
    ancilla_locations: ClassVar[Sequence[LocationAddress]] = ()
    ancillas_per_gate: ClassVar[Mapping[str, int]] = {}
    x: ir.Method | None = None
    h: ir.Method | None = None
    z: ir.Method | None = None
    cx: ir.Method | None = None
    cz: ir.Method | None = None
    detectors: ir.Method | None = None
    observable: ir.Method | None = None
    terminal_measure = terminal_measure

    @property
    @abstractmethod
    def initialize(self) -> ir.Method:
        """Physical kernel that prepares logical zero in one allocated block."""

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
