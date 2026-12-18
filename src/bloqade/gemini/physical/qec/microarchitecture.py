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


def _location_rows(
    locations: Sequence[Sequence[LocationAddress]],
) -> tuple[tuple[LocationAddress, ...], ...]:
    rows = tuple(tuple(row) for row in locations)
    widths = {len(row) for row in rows}
    if len(widths) != 1 or 0 in widths:
        raise ValueError(
            "Declare at least one block, with the same positive width in every row"
        )
    sites = [site for row in rows for site in row]
    if any(not isinstance(site, LocationAddress) for site in sites):
        raise TypeError("Each physical site must be a LocationAddress")
    if len(sites) != len(set(sites)):
        raise ValueError("Block locations must be distinct across the whole layout")
    return rows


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
    """Customize data measurement while retaining gate detectors.

    Pass an instance as `readout=` to `LowerToPhysical.emit`. The lowerer
    applies `prepare` to each data register, measures all data and ancillas
    together, and passes each block's data bits to `detectors` and
    `observable`. Each gate's detector kernel receives the ancilla bits
    from one invocation of that gate.

    Attributes:
        observable: Physical kernel returning one logical observable from
            a block's data measurements.
        detectors: Physical kernel returning data detector parities. Omit
            to skip data checks. To retain the code's usual checks, pass
            `detectors=code.detectors` explicitly.
        prepare: Physical kernel acting on one data register immediately
            before measurement. Omit to measure the data in the Z basis.

    For example, Steane7 supports transversal logical H. To measure logical
    X, apply H before using the usual Z checks and observable.

    ```python
    from bloqade.gemini.physical import qec

    code = qec.Steane7()
    read_x = qec.Readout(
        prepare=code.h,
        detectors=code.detectors,
        observable=code.observable,
    )
    kernel = qec.LowerToPhysical(code).emit(circuit, readout=read_x)
    ```

    For joint measurements across blocks or checks spanning multiple gate
    invocations, pass a custom physical kernel as `readout=`.
    """

    observable: ir.Method
    detectors: ir.Method | None = None
    prepare: ir.Method | None = None


class Microarchitecture(ABC):
    """Define a single-logical-qubit code for the Gemini physical interface.

    Data layout
    -----------

    Declare `locations[block][i]` as the initial Gemini `LocationAddress`
    of data qubit `i` in logical block `block`. Each row has the same
    positive width. All sites are distinct. Logical allocations consume
    rows in order.

    Implement the operations below as physical kernels, typically with
    `@physical.kernel(verify=False)` so they can be inlined into a complete
    circuit. Each data register (`bloqade.types.Register`) contains one
    block's data qubits in code order.

    Initialization and gates
    ------------------------

    * `initialize(q)` prepares logical zero in one data register.
    * If defined, `initialize_broadcast(theta, phi, lam, blocks)` replaces
      the individual calls to `initialize`. It encodes all data registers
      together in allocation order. Each angle list contains one U3 angle
      in radians per register. Qubits without a preparation get zero angles.
    * Set `native_initialization` to defer the broadcast to a native MOVE
      initializer when compiling for Gemini. Standalone physical SQuIN
      kernels still use the reference encoder.
    * A gate takes one or two data registers, with the control first for
      controlled gates. Use the SQuIN gate name, including the `_adj` suffix.
    * Kernels that apply only SQuIN gates to whole registers can run
      once on concatenated blocks. Kernels that index a block, allocate
      ancillas or call other kernels run separately for each operand pair.
    * A gate can allocate fresh ancillas with `physical.qalloc`. The compiler
      chooses their locations. Rotate them into their measurement bases and
      return the register, including any ancillas allocated by subgates.
      Gates without ancillas return `None`.
    * For automatic readout, each gate returning ancillas needs a companion
      kernel named `<gate>_detectors(bits)`, such as `s_detectors` or
      `s_adj_detectors`. It receives the measurements of one invocation's
      returned register and returns a list of detector parities.

    The lowerer tracks each invocation separately, including each scalar
    call in a broadcast. Subsequent gates receive only the data registers.
    All qubits are measured together at terminal readout.

    Default readout
    ---------------

    `LowerToPhysical(code).emit(circuit)` uses `code.default_post_processing`
    for logical Z measurement. Define the following kernels on the code.

    * `observable(bits)` returns one logical Z observable.
    * The optional `detectors(bits)` kernel returns a list of data checks.

    Both kernels receive only one block's data measurements in code order.
    The resulting physical kernel returns two flat lists as
    `(detectors, observables)`. Blocks appear in the logical circuit's
    measurement order. Within each block, data checks precede gate checks
    in invocation order. A two-block gate contributes its checks to its
    first operand.

    Alternative readouts
    --------------------

    Pass `readout=` to `LowerToPhysical.emit` to replace the default readout.
    Two forms are supported.

    A `Readout` instance specifies how to measure each data block. Supply
    `observable` and optionally `prepare` for a basis rotation and `detectors`
    for data checks. Omitting `detectors` skips data checks. The lowerer
    still performs terminal measurement and invokes the gate detector
    kernels in the same order as for default readout.

    A physical kernel `readout(blocks)` takes full control of measurement
    and post-processing. It receives one register per logical block in
    measurement order. Each register starts with the data, followed in
    invocation order by the ancillas of gates whose first operand was
    that block.

    The kernel must measure all allocated qubits in one terminal broadcast.
    It defines its own detectors, observables and return value. The lowerer
    skips automatic gate detector generation. Pass `readout=qec.terminal_measure`
    to obtain raw measurement bits grouped by logical block.

    A subclass may expose alternative readouts as named attributes such as
    `read_x` or `read_y`. These names are optional conventions. The lowerer
    uses them only when explicitly passed as `readout=`.
    """

    native_initialization: ClassVar[bool] = False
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
    def initialize_broadcast(self) -> ir.Method | None:
        """Optional physical kernel that prepares all blocks together."""
        return None

    @property
    def default_post_processing(self) -> Readout:
        """Read logical Z and include data and gate detectors."""
        if self.observable is None:
            raise NotImplementedError(
                f"{type(self).__name__} must define observable for default readout"
            )
        return Readout(detectors=self.detectors, observable=self.observable)
