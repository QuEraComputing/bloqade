from typing import Any
from dataclasses import dataclass

from kirin import ir, types, rewrite
from bloqade.qubit import stmts as qubit
from bloqade.types import Register
from kirin.dialects import py, func, ilist
from bloqade.analysis import address
from kirin.validation import ValidationSuite
from kirin.rewrite.abc import RewriteRule, RewriteResult
from bloqade.squin.gate import stmts as gate
from bloqade.rewrite.passes import AggressiveUnroll
from bloqade.lanes.dialects.arch import LocationAddressType
from bloqade.lanes.bytecode.encoding import LocationAddress
from bloqade.lanes.validation.recursion import check_call_graph
from bloqade.lanes.validation.flat_block import FlatBlockValidation
from bloqade.lanes.validation.kernel_args import KernelArgumentValidation
from bloqade.lanes.validation.terminal_measure import (
    PhysicalTerminalMeasurementValidation,
)
from bloqade.analysis.validation.simple_nocloning import FlatKernelNoCloningValidation

from bloqade.gemini import new_at, physical

from .microarchitecture import Microarchitecture

_Locations = ilist.IList[LocationAddress, Any]


def _register(value: ir.SSAValue) -> tuple[ir.SSAValue, ...]:
    if not isinstance(value.owner, ilist.New):
        raise TypeError("Expected a statically known register of logical qubits")
    qubits = value.owner.values
    # The no-cloning validator omits sqrt gates and terminal measurements.
    if len(set(qubits)) != len(qubits):
        raise ValueError("A logical register must contain distinct qubits")
    return qubits


@physical.kernel(verify=False)
def _pin_block(sites: _Locations) -> Register:
    def pin(site: LocationAddress):
        return new_at(site.zone_id, site.word_id, site.site_id)

    return ilist.map(pin, sites)


def _location_rows(code: Microarchitecture) -> tuple[_Locations, ...]:
    rows = tuple(
        ilist.IList(tuple(row), elem=LocationAddressType) for row in code.locations
    )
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


@dataclass
class _RewriteLogicalQubit(RewriteRule):
    """Pin and initialize one block at the logical qubit's address."""

    addresses: dict[ir.SSAValue, address.Address]
    layout: tuple[_Locations, ...]
    initialize: ir.Method

    def rewrite_Statement(self, node: ir.Statement) -> RewriteResult:
        if not isinstance(node, qubit.New):
            return RewriteResult()
        index = self.addresses.get(node.result)
        if not isinstance(index, address.AddressQubit):
            return RewriteResult()
        row = py.Constant(self.layout[index.data])
        row.insert_before(node)
        block = func.Invoke((row.result,), callee=_pin_block)
        node.replace_by(block)
        func.Invoke((block.result,), callee=self.initialize).insert_after(block)
        return RewriteResult(has_done_something=True)


@dataclass
class _RewriteLogicalGate(RewriteRule):
    """Invoke the code's gadget for each set of broadcast operands."""

    code: Microarchitecture

    def rewrite_Statement(self, node: ir.Statement) -> RewriteResult:
        if not isinstance(
            node, (gate.SingleQubitGate, gate.ControlledGate, gate.TwoQubitGate)
        ):
            return RewriteResult()
        name = node.name
        if isinstance(node, gate.SingleQubitNonHermitianGate) and node.adjoint:
            name += "_adj"
        gadget = getattr(self.code, name, None)
        if gadget is None:
            raise ValueError(f"{type(self.code).__name__} does not implement {name}")
        for operands in zip(*map(_register, node.args), strict=True):
            func.Invoke(operands, callee=gadget).insert_before(node)
        node.delete()
        return RewriteResult(has_done_something=True)


@dataclass
class _RewriteTerminalMeasure(RewriteRule):
    """Replace the returned measurement with the code's readout."""

    readout: ir.Method

    def rewrite_Statement(self, node: ir.Statement) -> RewriteResult:
        if isinstance(node, func.Function):
            # Type inference will narrow the result to the new readout type.
            node.signature = func.Signature(node.signature.inputs, types.Any)
            return RewriteResult(has_done_something=True)
        if not isinstance(node, qubit.Measure):
            return RewriteResult()
        ret = node.next_stmt
        if not isinstance(ret, func.Return) or ret.value is not node.result:
            return RewriteResult()
        if not _register(node.qubits):
            raise ValueError("Measure at least one logical qubit")
        node.replace_by(func.Invoke((node.qubits,), callee=self.readout))
        return RewriteResult(has_done_something=True)


class _RejectUnsupportedOperation(RewriteRule):
    """Reject source operations the preceding rules left in the block."""

    def rewrite_Statement(self, node: ir.Statement) -> RewriteResult:
        if node.parent_block is not None and not isinstance(
            node, (ilist.New, py.Constant, func.Return)
        ):
            raise ValueError(f"Unsupported logical operation {node.name}")
        return RewriteResult()


@dataclass
class LowerToPhysical:
    """Substitute a code block for each logical qubit in a SQuIN kernel."""

    code: Microarchitecture

    def emit(self, kernel: ir.Method, *, readout: ir.Method | None = None) -> ir.Method:
        """Return a new, inlined Gemini physical kernel.

        The source is a parameterless, straight-line SQuIN circuit ending in
        `return squin.broadcast.measure(register)` over all allocated qubits.
        Scalar and broadcast gates with one or two qubit operands and no
        angles use the code's gate kernels.
        The default result is the code's (detectors, observables). Pass
        `readout=qec.terminal_measure` for raw bits grouped by logical qubit.
        A custom `readout(blocks)` takes an ordered IList of physical qubit
        registers and returns the desired measured values or parities.
        All readout modes follow the source measurement order.
        """
        layout = _location_rows(self.code)
        mt = kernel.similar()
        check_call_graph(mt)
        AggressiveUnroll(mt.dialects).fixpoint(mt)
        ValidationSuite(
            [
                KernelArgumentValidation,
                FlatBlockValidation,
                FlatKernelNoCloningValidation,
                PhysicalTerminalMeasurementValidation,
            ]
        ).validate(mt).raise_if_invalid()

        analysis = address.AddressAnalysis(mt.dialects)
        frame, _ = analysis.run(mt)
        if analysis.qubit_count > len(layout):
            raise ValueError(f"Code layout has room for {len(layout)} blocks")

        mt.dialects = physical.kernel
        rewrite.Walk(
            rewrite.Chain(
                _RewriteLogicalQubit(frame.entries, layout, self.code.initialize),
                _RewriteLogicalGate(self.code),
                _RewriteTerminalMeasure(readout or self.code.default_post_processing),
                _RejectUnsupportedOperation(),
            )
        ).rewrite(mt.code)
        physical.kernel.run_pass(mt, aggressive_unroll=True)
        return mt
