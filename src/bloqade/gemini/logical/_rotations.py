"""Compile Clifford-angle rotations in a logical kernel as Clifford gates."""

import math
from collections.abc import Mapping

from kirin import ir
from bloqade.squin import gate
from bloqade.squin.rewrite import SquinU3ToClifford
from bloqade.analysis.address import Address, AddressReg
from bloqade.lanes.dialects.steane713.stmts import TerminalLogicalMeasurement
from bloqade.lanes.dialects.steane713.extensions.stmts import StarR, StarRz


class _ExactRotationToClifford(SquinU3ToClifford):
    """Rewrite a rotation only if its angles are multiples of π/2.

    The base rule also rounds angles up to 1.6e-5 rad below a multiple of π/2.
    Allow at most 1e-12 radians of roundoff. Larger floating-point spacing
    makes it unsafe to infer a Clifford angle, even if division by π/2
    gives an integer.
    """

    _TOLERANCE = 1e-12

    def _has_precision(self, radians: float) -> bool:
        return math.isfinite(radians) and math.ulp(radians) <= self._TOLERANCE

    def get_constant(self, node: ir.SSAValue) -> float | None:
        # Check the original turns before U3 combines potentially cancelling phases.
        turns = super().get_constant(node)
        if turns is None or not self._has_precision(turns * math.tau):
            return None
        return turns

    def resolve_angle(self, angle: float) -> int | None:
        if not self._has_precision(angle):
            return None
        nearest = round(angle / (math.pi / 2))
        if abs(angle - nearest * (math.pi / 2)) <= self._TOLERANCE:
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
    * Gates after terminal measurement. Validation must see even an identity.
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
        if isinstance(stmt, TerminalLogicalMeasurement):
            break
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
