"""Compile Clifford-angle rotations in a logical kernel as Clifford gates."""

import math
from collections.abc import Mapping

from kirin import ir
from bloqade.squin import gate
from bloqade.squin.rewrite import SquinU3ToClifford
from bloqade.analysis.address import Address, AddressReg
from bloqade.lanes.dialects.steane713.extensions.stmts import StarR, StarRz


class _ExactRotationToClifford(SquinU3ToClifford):
    """Rewrite a rotation only if its angles are multiples of π/2.

    The base rule also rounds angles up to 1.6e-5 rad below a multiple of π/2.
    This one allows for floating-point error only.
    """

    def resolve_angle(self, angle: float) -> int | None:
        quarter_turns = angle / (math.pi / 2)
        nearest = round(quarter_turns)
        if math.isclose(quarter_turns, nearest, rel_tol=0, abs_tol=1e-9):
            return nearest % 4
        return None


def rewrite_body_rotations(
    method: ir.Method, addresses: Mapping[ir.SSAValue, Address]
) -> None:
    """Replace Clifford-angle rotations after a qubit's first gate.

    ``rx``, ``ry``, ``rz`` and ``u3`` become the equivalent named gates, up to
    global phase. These rotations are left unchanged:

    * The first gate on all of its qubits. It prepares their initial state,
      which is cheaper than a gate on the encoded qubits.
    * A rotation at any other angle, or one that lists a qubit twice.
      Validation rejects both, but would accept a named gate that lists a
      qubit twice.

    Args:
        method (ir.Method): Inlined logical kernel, modified in place.
        addresses (Mapping[ir.SSAValue, Address]): Address analysis of ``method``.
    """
    rule = _ExactRotationToClifford()
    used: set[int] = set()
    for stmt in list(method.callable_region.walk()):
        if not isinstance(stmt, (gate.stmts.Gate, StarR, StarRz)):
            continue

        registers = (addresses.get(arg) for arg in stmt.args)
        qubits = [
            qubit
            for register in registers
            if isinstance(register, AddressReg)
            for qubit in register.data
        ]
        if used.intersection(qubits) and len(set(qubits)) == len(qubits):
            rule.rewrite(stmt)
        used.update(qubits)
