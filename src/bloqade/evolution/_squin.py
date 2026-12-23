"""Translate a static list of Pauli rotations into a reusable SQUIN step."""

from kirin import ir
from bloqade.types import Qubit, Register
from kirin.dialects import py, func

from bloqade import squin


@squin.kernel
def rzz(angle: float, a: Qubit, b: Qubit) -> None:
    """Apply exp(-i angle Z_a Z_b / 2) for two distinct qubits, in radians."""
    squin.cx(a, b)
    squin.rz(angle, b)
    squin.cx(a, b)


def _build_step(n: int, rotations: tuple[tuple[float, str], ...]) -> ir.Method:
    # Build just one step. Static gate choices and indices remain visible to
    # compiler passes without generating Python source or unrolling time.
    @squin.kernel
    def step(q: Register):
        return None

    block = step.callable_region.blocks[0]
    ret = block.last_stmt
    assert isinstance(ret, func.Return)

    def emit(stmt: ir.Statement) -> ir.SSAValue:
        stmt.insert_before(ret)
        return stmt.results[0]

    def apply(gate: ir.Method, *args: ir.SSAValue) -> None:
        func.Invoke(inputs=args, callee=gate).insert_before(ret)

    reg = block.args[1]  # argument zero is the method itself
    qubits = [emit(py.GetItem(reg, emit(py.Constant(i)))) for i in range(n)]
    for angle, word in rotations:
        support = [(p, q) for p, q in zip(word, qubits, strict=True) if p != "I"]
        theta = emit(py.Constant(angle))
        if len(support) == 1:
            axis, target = support[0]
            apply({"X": squin.rx, "Y": squin.ry, "Z": squin.rz}[axis], theta, target)
            continue
        if len(support) == 2 and all(p == "Z" for p, _ in support):
            apply(rzz, theta, support[0][1], support[1][1])
            continue

        # Change each local Pauli to Z, accumulate parity on the last
        # qubit, rotate, then undo both the parity and basis changes.
        for axis, q in support:
            if axis == "Y":
                apply(squin.s_adj, q)
            if axis != "Z":
                apply(squin.h, q)
        target = support[-1][1]
        for _, q in support[:-1]:
            apply(squin.cx, q, target)
        apply(squin.rz, theta, target)
        for _, q in reversed(support[:-1]):
            apply(squin.cx, q, target)
        for axis, q in support:
            if axis != "Z":
                apply(squin.h, q)
            if axis == "Y":
                apply(squin.s, q)
    step.verify()
    return step


def build_kernel(
    n: int, rotations: tuple[tuple[float, str], ...], steps: int, measure: bool
) -> ir.Method:
    step = _build_step(n, rotations)

    @squin.kernel
    def evolve():
        q = squin.qalloc(n)
        for _ in range(steps):
            step(q)
        return q

    if not measure:
        return evolve

    @squin.kernel
    def sample():
        return squin.broadcast.measure(evolve())

    return sample
