from kirin.dialects import ilist

from bloqade import types
from bloqade.gemini.logical.group import kernel
from bloqade.gemini.logical.extensions import broadcast


@kernel(aggressive_unroll=True, verify=False)
def star_rz(
    theta: float,
    qubit: types.Qubit,
) -> None:
    """Apply a bare Steane STAR rotation with target angle theta in radians.

    This operation can move the state outside the code space. Supply the
    checks and postselection required by the experiment. A final syndrome
    check alone may be insufficient for successive rotations.
    """
    broadcast.star_rz(theta, ilist.IList([qubit]))
