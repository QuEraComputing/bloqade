"""Physical kernels for a Gemini code with one logical qubit per block."""

from abc import ABC, abstractmethod
from typing import Any
from functools import cached_property

from kirin import ir
from bloqade.types import Register
from kirin.dialects import ilist

from bloqade.gemini import physical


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

    Assign kernels decorated with ``@physical.kernel(verify=False)`` to the
    supported operations. ``allocate(index)`` pins the atoms of one block at
    their initial sites, prepares encoded zero, and returns an ordered qubit
    register. Name each gate kernel after its SQuIN gate (e.g. ``s_adj``).
    Single-qubit gates take one such register. Controlled gates
    take two, control first. Set ``capacity`` if the layout limits the number
    of blocks that can be allocated.

    For annotated readout, ``detectors(bits)`` returns a list of detector
    parities and ``observable(bits)`` returns the logical Z observable. Both
    receive the physical measurement bits of one block in register order.
    """

    capacity: int | None = None
    x: ir.Method | None = None
    h: ir.Method | None = None
    z: ir.Method | None = None
    cz: ir.Method | None = None
    detectors: ir.Method | None = None
    observable: ir.Method | None = None
    terminal_measure = terminal_measure

    @property
    @abstractmethod
    def allocate(self) -> ir.Method:
        """Kernel from a logical block index to its prepared physical register."""

    @cached_property
    def cx(self) -> ir.Method | None:
        """Build a controlled X from the code's H and CZ, when available."""
        h, cz = self.h, self.cz
        if h is None or cz is None:
            return None

        @physical.kernel(verify=False)
        def cx(control: Register, target: Register):
            h(target)
            cz(control, target)
            h(target)

        return cx

    @cached_property
    def default_post_processing(self) -> ir.Method:
        """Measure all blocks and return flat detector and observable lists."""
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
