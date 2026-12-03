from dataclasses import dataclass

from kirin import ir, types
from bloqade.qubit import stmts as qubit
from kirin.dialects import py, func, ilist
from bloqade.squin.gate import stmts as gate
from bloqade.rewrite.passes import AggressiveUnroll
from bloqade.lanes.validation.recursion import check_call_graph

from bloqade.gemini import physical

from .microarchitecture import Microarchitecture


def _register(value: ir.SSAValue) -> tuple[ir.SSAValue, ...]:
    if not isinstance(value.owner, ilist.New):
        raise TypeError("Expected a statically known register of logical qubits")
    return value.owner.values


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
        Both results follow the source measurement order.
        """
        if kernel.args:
            raise ValueError("Expected a logical kernel without arguments")
        mt = kernel.similar()
        check_call_graph(mt)
        AggressiveUnroll(mt.dialects).fixpoint(mt)
        blocks = mt.callable_region.blocks
        if len(blocks) != 1 or any(stmt.regions for stmt in blocks[0].stmts):
            raise ValueError("Expected a straight-line logical kernel")
        ret = blocks[0].last_stmt
        measurement = ret.value.owner if isinstance(ret, func.Return) else None
        if (
            not isinstance(measurement, qubit.Measure)
            or measurement.next_stmt is not ret
        ):
            raise ValueError("Return a terminal broadcast measurement of all qubits")

        mt.dialects = physical.kernel
        allocated: set[ir.SSAValue] = set()
        for stmt in list(blocks[0].stmts):
            if isinstance(stmt, qubit.New):
                if (
                    self.code.capacity is not None
                    and len(allocated) >= self.code.capacity
                ):
                    raise ValueError(
                        f"Code layout has room for {self.code.capacity} blocks"
                    )
                index = py.Constant(len(allocated))
                index.insert_before(stmt)
                block = func.Invoke((index.result,), callee=self.code.allocate)
                stmt.replace_by(block)
                allocated.add(block.result)
            elif isinstance(
                stmt, (gate.SingleQubitGate, gate.ControlledGate, gate.TwoQubitGate)
            ):
                name = stmt.name
                if isinstance(stmt, gate.SingleQubitNonHermitianGate) and stmt.adjoint:
                    name += "_adj"
                gadget = getattr(self.code, name, None)
                if gadget is None:
                    raise ValueError(
                        f"{type(self.code).__name__} does not implement {name}"
                    )
                registers = [_register(arg) for arg in stmt.args]
                qubits = [q for register in registers for q in register]
                if len(set(qubits)) != len(qubits):
                    raise ValueError(
                        "A broadcast gate must use distinct logical qubits"
                    )
                for operands in zip(*registers, strict=True):
                    func.Invoke(operands, callee=gadget).insert_before(stmt)
                stmt.delete()
            elif stmt is measurement:
                ordered = _register(measurement.qubits)
                if (
                    not allocated
                    or len(ordered) != len(allocated)
                    or set(ordered) != allocated
                ):
                    raise ValueError(
                        "Measure every allocated logical qubit exactly once"
                    )
                gadget = (
                    readout
                    if readout is not None
                    else self.code.default_post_processing
                )
                stmt.replace_by(func.Invoke((measurement.qubits,), callee=gadget))
            elif not isinstance(stmt, (ilist.New, py.Constant, func.Return)):
                raise ValueError(f"Unsupported logical operation {stmt.name}")

        # The encoded readout has a different return type from the source.
        mt.code.get_present_trait(ir.HasSignature).set_signature(
            mt.code, func.Signature((), types.Any)
        )
        physical.kernel.run_pass(mt, aggressive_unroll=True)
        return mt
