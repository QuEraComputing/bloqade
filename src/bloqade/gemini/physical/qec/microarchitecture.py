"""Physical kernels for a Gemini code with one logical qubit per block."""

from abc import ABC, abstractmethod
from typing import Any, ClassVar
from dataclasses import dataclass
from collections.abc import Sequence

from kirin import ir
from bloqade.types import Register
from kirin.dialects import ilist
from bloqade.lanes.bytecode.encoding import LocationAddress

from bloqade.gemini import physical


@physical.kernel(verify=False)
def terminal_measure(blocks: ilist.IList[Register, Any]):
    """Measure all blocks together and return one list of bits per block.

    Supply every allocated block once, in the desired readout order. A block
    can include a different number of ancillas after its data.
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


@dataclass(frozen=True, kw_only=True)
class Readout:
    """Choose data measurements while retaining each gate's ancilla detectors.

    Before terminal measurement, ``prepare(data)`` can rotate each data block
    into its measurement basis. After measurement, ``observable(bits)`` and
    optional ``detectors(bits)`` receive only that block's data bits.
    """

    observable: ir.Method
    detectors: ir.Method | None = None
    prepare: ir.Method | None = None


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
    * A gate takes one or two data registers, with the control first for
      controlled gates. Use the SQuIN gate name, including the ``_adj`` suffix.
    * A gate returns ``None`` or a register of fresh ancillas allocated with
      ``physical.qalloc``. The compiler places the ancillas. Rotate them into the
      desired measurement basis before returning them. A composite gate must
      also return any ancillas allocated by its subgates.
    * For a gate returning ancillas, define ``<gate>_detectors(bits)``, e.g.
      ``s_detectors`` or ``s_adj_detectors``. It receives only the measurements
      of one invocation's returned register and returns a list of detectors.
      The lowerer associates each invocation with its first operand.
    * ``observable(bits)`` returns one logical Z observable. Optional
      ``detectors(bits)`` returns a list of data checks. Both receive only
      one block's data measurements in code order.
    """

    locations: ClassVar[Sequence[Sequence[LocationAddress]]] = ()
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

    @property
    def default_post_processing(self) -> Readout:
        """Read logical Z and include data and gate detectors."""
        if self.observable is None:
            raise NotImplementedError(
                f"{type(self).__name__} must define observable for default readout"
            )
        return Readout(detectors=self.detectors, observable=self.observable)
