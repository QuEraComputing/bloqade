"""Helpers for composing encoded gates from a code's physical kernels."""

from kirin import ir
from bloqade.types import Register

from bloqade.gemini import physical


def cx_from_cz_h(cz: ir.Method, h: ir.Method) -> ir.Method:
    """Build CX(control, target) by applying H to the target before and after CZ."""

    @physical.kernel(verify=False)
    def cx(control: Register, target: Register):
        h(target)
        cz(control, target)
        h(target)

    return cx
