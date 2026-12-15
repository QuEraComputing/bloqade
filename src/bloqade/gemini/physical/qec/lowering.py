from math import tau
from typing import Any
from dataclasses import dataclass

from kirin import ir, types, rewrite
from bloqade.qubit import stmts as qubit
from bloqade.types import Register
from kirin.dialects import py, func, ilist
from kirin.validation import ValidationSuite
from kirin.rewrite.abc import RewriteRule, RewriteResult
from bloqade.squin.gate import stmts as gate
from bloqade.lanes.utils import constant_float
from bloqade.rewrite.passes import AggressiveUnroll
from bloqade.lanes.dialects.arch import LocationAddressType
from bloqade.lanes.bytecode.encoding import LocationAddress
from bloqade.lanes.validation.recursion import check_call_graph
from bloqade.lanes.validation.flat_block import FlatBlockValidation
from bloqade.lanes.validation.kernel_args import KernelArgumentValidation
from bloqade.squin.rewrite.non_clifford_to_U3 import RewriteNonCliffordToU3
from bloqade.lanes.validation.terminal_measure import (
    PhysicalTerminalMeasurementValidation,
)
from bloqade.analysis.validation.simple_nocloning import FlatKernelNoCloningValidation

from bloqade.gemini import new_at, physical

from .microarchitecture import Readout, Microarchitecture, terminal_measure

_Locations = ilist.IList[LocationAddress, Any]
# Each block owns the ancillas returned by its gates, in invocation order.
_Records = dict[ir.SSAValue, list[tuple[str, ir.SSAValue]]]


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


def _turns(angle: ir.SSAValue) -> float:
    turns = constant_float(angle)
    if turns is None:
        raise ValueError("Initial rotation angles must be constant")
    return turns


def _preparations(block: ir.Block, allocations: list[qubit.New]):
    """Consume first-gate rotations, defaulting unrotated inputs to zero."""
    angles = {}
    used = set()
    for stmt in list(block.stmts):
        if isinstance(stmt, gate.U3):
            state = (_turns(stmt.theta), _turns(stmt.phi), _turns(stmt.lam))
            for q in _register(stmt.qubits):
                if q in used:
                    raise ValueError(
                        "A state preparation must be the first gate on its qubit"
                    )
                angles[q] = state
                used.add(q)
            stmt.delete()
        elif isinstance(
            stmt, (gate.SingleQubitGate, gate.ControlledGate, gate.TwoQubitGate)
        ):
            for operand in stmt.args:
                used.update(_register(operand))
    return [angles.get(node.result, (0.0, 0.0, 0.0)) for node in allocations]


@dataclass(frozen=True)
class DeferredInitialization:
    """One U3 triple in turns per pinned block, in allocation order."""

    angles: list[tuple[float, float, float]]
    blocks: tuple[tuple[LocationAddress, ...], ...]


@dataclass
class _RewriteLogicalQubits(RewriteRule):
    """Pin all data blocks before the first gate, even for interleaved allocations."""

    code: Microarchitecture
    layout: tuple[_Locations, ...]
    defer_initialization: bool
    initialization: DeferredInitialization | None = None

    def rewrite_Block(self, node: ir.Block) -> RewriteResult:
        allocations = [s for s in node.stmts if isinstance(s, qubit.New)]
        if not allocations:
            return RewriteResult()
        if len(allocations) > len(self.layout):
            raise ValueError(f"Code layout has room for {len(self.layout)} blocks")

        def emit(stmt: ir.Statement) -> ir.SSAValue:
            stmt.insert_before(allocations[0])
            return stmt.results[0]

        rows = []
        blocks = self.layout[: len(allocations)]
        for sites in blocks:
            row = emit(py.Constant(sites))
            rows.append(emit(func.Invoke((row,), callee=_pin_block)))
        if self.code.initialize_broadcast is None:
            for row in rows:
                emit(func.Invoke((row,), callee=self.code.initialize))
        else:
            angles = _preparations(node, allocations)
            if self.defer_initialization:
                self.initialization = DeferredInitialization(
                    angles, tuple(map(tuple, blocks))
                )
            else:
                args = []
                for values in zip(*angles):
                    radians = ilist.IList(
                        tuple(tau * v for v in values), elem=types.Float
                    )
                    args.append(emit(py.Constant(radians)))
                args.append(emit(ilist.New(rows)))
                emit(func.Invoke(tuple(args), callee=self.code.initialize_broadcast))
        for allocation, row in zip(allocations, rows, strict=True):
            allocation.result.replace_by(row)
            allocation.delete()
        return RewriteResult(has_done_something=True)


def _join(node: ir.Statement, registers: tuple[ir.SSAValue, ...]) -> ir.SSAValue:
    """Concatenate physical registers in order before the given operation."""
    row = registers[0]
    for register in registers[1:]:
        joined = py.Add(row, register)
        joined.insert_before(node)
        row = joined.result
    return row


def _gate_name(node: gate.Gate) -> str:
    if isinstance(node, gate.SingleQubitNonHermitianGate) and node.adjoint:
        return node.name + "_adj"
    return node.name


def _is_transversal(gadget: ir.Method) -> bool:
    """Only fuse gates that operate directly on whole input registers.

    Indexing, allocation or a call to another kernel requires a separate
    invocation for each block.
    """
    return all(
        isinstance(stmt, (gate.Gate, func.ConstantNone, func.Return))
        for stmt in gadget.callable_region.walk()
    )


@dataclass
class _RewriteLogicalGate(RewriteRule):
    """Keep transversal broadcasts together and invoke other gadgets per block."""

    code: Microarchitecture
    records: _Records

    def rewrite_Statement(self, node: ir.Statement) -> RewriteResult:
        if not isinstance(
            node, (gate.SingleQubitGate, gate.ControlledGate, gate.TwoQubitGate)
        ):
            return RewriteResult()
        name = _gate_name(node)
        gadget = getattr(self.code, name, None)
        if gadget is None:
            raise ValueError(f"{type(self.code).__name__} does not implement {name}")
        registers = tuple(map(_register, node.args))
        calls = list(zip(*registers, strict=True))
        has_ancillas = gadget.return_type.is_subseteq(types.hint2type(Register))
        if len(calls) > 1 and not has_ancillas and _is_transversal(gadget):
            calls = [tuple(_join(node, blocks) for blocks in registers)]
        for operands in calls:
            call = func.Invoke(operands, callee=gadget)
            call.insert_before(node)
            if has_ancillas:
                self.records.setdefault(operands[0], []).append((name, call.result))
        node.delete()
        return RewriteResult(has_done_something=True)


@dataclass
class _RewriteTerminalMeasure(RewriteRule):
    """Replace the returned measurement with the code's readout."""

    code: Microarchitecture
    readout: Readout | ir.Method
    records: _Records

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
        ordered = _register(node.qubits)
        if not ordered:
            raise ValueError("Measure at least one logical qubit")
        if isinstance(self.readout, Readout):
            self._automatic(node, ordered, self.readout)
        else:
            # Custom kernels receive one register per block, data first.
            rows = []
            for block in ordered:
                records = self.records.get(block, ())
                rows.append(_join(node, (block, *(reg for _, reg in records))))
            blocks = ilist.New(rows)
            blocks.insert_before(node)
            node.replace_by(func.Invoke((blocks.result,), callee=self.readout))
        return RewriteResult(has_done_something=True)

    def _automatic(
        self, node: qubit.Measure, ordered: tuple[ir.SSAValue, ...], readout: Readout
    ) -> None:
        """Measure once, keeping a row for each data block and gate invocation."""

        def emit(stmt: ir.Statement) -> ir.SSAValue:
            stmt.insert_before(node)
            return stmt.results[0]

        groups = []
        for block in ordered:
            if readout.prepare is not None:
                emit(func.Invoke((block,), callee=readout.prepare))
            groups.append((block, readout.detectors, readout.observable))
            for name, ancillas in self.records.get(block, ()):
                gate_detectors = getattr(self.code, f"{name}_detectors", None)
                if gate_detectors is None:
                    raise ValueError(
                        f"{type(self.code).__name__}.{name} returns ancillas "
                        f"but has no {name}_detectors kernel"
                    )
                groups.append((ancillas, gate_detectors, None))

        registers = emit(ilist.New([reg for reg, _, _ in groups]))
        bits = emit(func.Invoke((registers,), callee=terminal_measure))
        dets = emit(ilist.New([]))
        obs = []
        for i, (_, detectors, observable) in enumerate(groups):
            row = emit(py.GetItem(bits, emit(py.Constant(i))))
            if detectors is not None:
                checks = emit(func.Invoke((row,), callee=detectors))
                dets = emit(py.Add(dets, checks))
            if observable is not None:
                obs.append(emit(func.Invoke((row,), callee=observable)))
        observables = emit(ilist.New(obs))
        node.replace_by(py.tuple.New((dets, observables)))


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

    def emit(
        self, kernel: ir.Method, *, readout: Readout | ir.Method | None = None
    ) -> ir.Method:
        """Return a new, inlined Gemini physical kernel.

        The source is a parameterless, straight-line SQuIN circuit ending in
        `return squin.broadcast.measure(register)` over all allocated qubits.
        Scalar and broadcast gates with one or two qubit operands and no
        angles use the code's gate kernels. Codes with `initialize_broadcast`
        also accept constant U3, Rx, Ry, Rz or T preparations as the first
        gate on each affected qubit. An explicit `t` or `t_adj` kernel
        takes precedence over preparation.
        The default and `Readout` modes return (detectors, observables) in
        source measurement order. Each block's data checks precede its gate
        checks in invocation order, including each scalar call in a broadcast.

        A custom kernel `readout(blocks)` takes over measurement and detector
        generation. Each register contains data followed by the ancillas of
        calls on that first operand, in call order. Pass `qec.terminal_measure`
        for raw bits in this order.
        """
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

        self._expand(mt, readout=readout or self.code.default_post_processing)
        return mt

    def _expand(
        self,
        mt: ir.Method,
        *,
        readout: Readout | ir.Method | None,
        for_move: bool = False,
    ) -> DeferredInitialization | None:
        """Expand a validated flat circuit in place and return any native preparation.

        A frontend that already supplies grouped physical readout and
        classical post-processing passes `readout=None`.
        """
        if self.code.initialize_broadcast is not None:
            rewrite.Walk(
                RewriteNonCliffordToU3(),
                skip=lambda op: isinstance(op, gate.T)
                and getattr(self.code, _gate_name(op), None) is not None,
            ).rewrite(mt.code)

        mt.dialects = physical.kernel
        records: _Records = {}
        qubits = _RewriteLogicalQubits(
            self.code,
            _location_rows(self.code),
            defer_initialization=for_move and self.code.native_initialization,
        )
        rules: list[RewriteRule] = [
            qubits,
            _RewriteLogicalGate(self.code, records),
        ]
        if readout is not None:
            rules.append(_RewriteTerminalMeasure(self.code, readout, records))
            rules.append(_RejectUnsupportedOperation())
        rewrite.Walk(rewrite.Chain(rules)).rewrite(mt.code)
        assert physical.kernel.run_pass is not None
        physical.kernel.run_pass(mt, aggressive_unroll=True)
        return qubits.initialization
