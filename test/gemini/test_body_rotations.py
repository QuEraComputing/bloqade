"""Clifford-angle rotations after a qubit's first gate in a logical kernel."""

import math

import numpy as np
import pytest
from bloqade.squin import gate
from kirin.dialects import ilist
from kirin.ir.exception import ValidationErrorGroup

from bloqade.gemini import GeminiLogicalSimulator, logical

HALF_PI = math.pi / 2


def _gates(kernel):
    return [
        (stmt.name, getattr(stmt, "adjoint", False))
        for stmt in kernel.callable_region.walk()
        if isinstance(stmt, gate.stmts.Gate)
    ]


def test_rotations_become_named_gates():
    @logical.kernel
    def rotations():
        q = logical.qalloc(1)
        logical.h(q[0])
        logical.rx(HALF_PI, q[0])
        logical.rx(-HALF_PI, q[0])
        logical.rx(math.pi, q[0])
        logical.rx(11 * HALF_PI, q[0])
        logical.ry(0.0, q[0])
        logical.ry(HALF_PI, q[0])
        logical.ry(3 * HALF_PI, q[0])
        logical.ry(math.pi, q[0])
        logical.rz(HALF_PI, q[0])
        logical.rz(-HALF_PI, q[0])
        logical.rz(math.pi, q[0])
        logical.rz(2 * math.pi, q[0])
        logical.u3(HALF_PI, 0.0, math.pi, q[0])
        return logical.terminal_measure(q)

    @logical.kernel
    def named():
        q = logical.qalloc(1)
        logical.h(q[0])
        logical.sqrt_x(q[0])
        logical.sqrt_x_adj(q[0])
        logical.x(q[0])
        logical.sqrt_x_adj(q[0])
        logical.sqrt_y(q[0])
        logical.sqrt_y_adj(q[0])
        logical.y(q[0])
        logical.s(q[0])
        logical.s_adj(q[0])
        logical.z(q[0])
        logical.h(q[0])
        return logical.terminal_measure(q)

    assert _gates(rotations) == _gates(named)


def test_rotation_direction():
    @logical.kernel
    def main():
        q = logical.qalloc(6)
        logical.broadcast.h(q)  # every qubit points along +X
        logical.ry(HALF_PI, q[0])  # +X to -Z, reads 1
        logical.ry(-HALF_PI, q[1])  # +X to +Z, reads 0
        logical.broadcast.s(q[2:4])  # +X to +Y
        logical.rx(HALF_PI, q[2])  # +Y to +Z, reads 0
        logical.rx(-HALF_PI, q[3])  # +Y to -Z, reads 1
        logical.rz(HALF_PI, q[4])  # +X to +Y
        logical.rz(-HALF_PI, q[5])  # +X to -Y
        logical.broadcast.sqrt_x(q[4:6])  # +Y to +Z and -Y to -Z, read 0 and 1
        return logical.terminal_measure(q)

    result = GeminiLogicalSimulator().task(main).run(shots=10, with_noise=False)
    parity = np.array(result.return_values).sum(axis=-1) % 2
    assert (parity == [1, 0, 0, 1, 0, 1]).all()


def test_only_the_first_gate_prepares_the_state():
    @logical.kernel
    def main():
        q = logical.qalloc(2)
        logical.ry(HALF_PI, q[0])
        logical.broadcast.ry(HALF_PI, q)  # q[0] already has a gate
        return logical.terminal_measure(q)

    assert _gates(main) == [("ry", False), ("sqrt_y", False)]


@pytest.mark.parametrize(
    "angle",
    [
        HALF_PI / 2,
        HALF_PI - 1e-6,
        HALF_PI + 1e-6,
        HALF_PI - 1e-10,
        HALF_PI + 1e-10,
        1e20,
        -1e20,
        math.inf,
        math.nan,
    ],
)
def test_other_angles_are_rejected(angle: float):
    with pytest.raises(ValidationErrorGroup) as error:

        @logical.kernel
        def main():
            q = logical.qalloc(1)
            logical.h(q[0])
            logical.ry(angle, q[0])
            return logical.terminal_measure(q)

    assert "Non-clifford gate ry" in str(error.value.errors[0])


def test_u3_does_not_cancel_imprecise_phases():
    # These phases differ in magnitude by 0.125 radians but round to opposite turns.
    phi = 1_000_000_000_000_000.1
    lam = -1_000_000_000_000_000.2
    with pytest.raises(ValidationErrorGroup, match="Non-clifford gate u3"):

        @logical.kernel
        def main():
            q = logical.qalloc(1)
            logical.h(q[0])
            logical.u3(0.0, phi, lam, q[0])
            return logical.terminal_measure(q)


@pytest.mark.parametrize("angle", [0.0, math.tau, -math.tau, HALF_PI])
def test_rotation_after_terminal_measurement_is_rejected(angle: float):
    with pytest.raises(ValidationErrorGroup, match="after the terminal measurement"):

        @logical.kernel
        def main():
            q = logical.qalloc(1)
            logical.h(q[0])
            bits = logical.terminal_measure(q)
            logical.ry(angle, q[0])
            return bits


def test_repeated_qubit_is_rejected():
    with pytest.raises(ValidationErrorGroup) as error:

        @logical.kernel
        def main():
            q = logical.qalloc(1)
            logical.h(q[0])
            logical.broadcast.ry(HALF_PI, ilist.IList([q[0], q[0]]))
            return logical.terminal_measure(q)

    assert any("more than once" in str(e) for e in error.value.errors)
