import math

import numpy as np
import pytest
import bloqade.squin as squin
from scipy.linalg import expm
from bloqade.pyqrack import StackMemorySimulator

from bloqade import evolution


def simulate(kernel):
    vector = np.asarray(StackMemorySimulator().state_vector(kernel))
    np.testing.assert_allclose(np.linalg.norm(vector), 1, atol=1e-5)
    return vector / np.linalg.norm(vector)


def assert_same_state(actual, expected):
    # Align just one common phase. Probabilities alone miss ordering errors.
    phase = np.vdot(expected, actual)
    np.testing.assert_allclose(actual, expected * phase / abs(phase), atol=1e-5)


def test_ising_sweep_against_dense_reference():
    h = evolution.ising_chain(4, J=1.0, h=0.5)
    times = np.linspace(0, 2, 21)
    reference = evolution.exact(h, initial="0000", times=times)
    indices = np.arange(16)
    z = 1 - 2 * ((indices[:, None] >> np.arange(4)) & 1)
    hz = np.diag((z[:, :-1] * z[:, 1:]).sum(axis=1))
    hx = 0.5 * sum(np.eye(16)[indices ^ (1 << i)] for i in range(4))
    initial = np.eye(16)[:, 0]
    expected = np.stack([expm(-1j * t * (hz + hx)) @ initial for t in times])
    np.testing.assert_allclose(reference.states, expected, atol=1e-12)
    np.testing.assert_allclose(
        reference.probabilities(), abs(expected) ** 2, atol=1e-12
    )
    np.testing.assert_allclose(
        reference.expectation("ZIIZ"),
        abs(expected) ** 2 @ (z[:, 0] * z[:, 3]),
        atol=1e-12,
    )

    plan = evolution.trotter(h, dt=0.1, steps=20)
    assert plan.rotations[0] == (0.2, "ZZII")
    step = expm(-0.1j * hx) @ expm(-0.1j * hz)
    assert_same_state(
        simulate(plan.to_squin()), np.linalg.matrix_power(step, 20) @ initial
    )


@pytest.mark.parametrize("order", [1, 2])
def test_noncommuting_order(order):
    h = evolution.PauliSum([(0.75, "X"), (0.25, "Z")])
    plan = evolution.trotter(h, dt=0.5, steps=3, order=order)
    x = np.array([[0, 1], [1, 0]])
    z = np.diag([1, -1])
    ux = expm(-0.375j * x / order)
    uz = expm(-0.125j * z)
    step = uz @ ux if order == 1 else ux @ uz @ ux
    assert_same_state(simulate(plan.to_squin()), np.linalg.matrix_power(step, 3)[:, 0])


def test_basis_order_and_irregular_grid():
    h = evolution.PauliSum([(1.0, "YI")])
    run = evolution.exact(h, initial="01", times=[math.pi / 2, 0, math.pi / 4, 0])
    np.testing.assert_allclose(run.states[0], [0, 0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(run.states[1], [0, 0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(run.expectation("XI"), [0, 0, 1, 0], atol=1e-12)
    with pytest.raises(ValueError):
        run.expectation("X")


@pytest.mark.parametrize("word", ["XI", "IY", "ZY", "XIZY", "YZY", "ZZ", "II"])
def test_single_pauli_agrees_with_exact(word):
    h = evolution.PauliSum([(-0.7, word)])
    kernel = evolution.trotter(h, dt=0.125, steps=4, order=2).to_squin()
    initial = np.eye(2 ** len(word))[0]
    target = evolution.exact(h, initial=initial, times=[0.5])
    assert_same_state(simulate(kernel), target.states[0])


def test_rzz_preserves_relative_phase():
    @squin.kernel
    def kernel():
        q = squin.qalloc(2)
        squin.h(q[0])
        evolution.rzz(0.5, q[0], q[1])
        return q

    expected = np.array([np.exp(-0.25j), np.exp(0.25j), 0, 0]) / np.sqrt(2)
    assert_same_state(simulate(kernel), expected)


def test_measured_and_zero_step_programs():
    h = evolution.PauliSum([(math.pi / 2, "XI")])
    sim = StackMemorySimulator()
    for n, bits in [(0, [0, 0]), (1, [1, 0]), (2, [0, 0])]:
        plan = evolution.trotter(h, dt=1.0, steps=n)
        assert list(sim.run(plan.to_squin(measure=True))) == bits


@pytest.mark.parametrize(
    "terms",
    [
        [],
        [(1, "")],
        [(1, "Y"), (1, "XX")],
        [(1, "M")],
        [(complex(1, 1), "X")],
        [(np.inf, "X")],
    ],
)
def test_bad_terms(terms):
    with pytest.raises(ValueError):
        evolution.PauliSum(terms)


@pytest.mark.parametrize(
    "initial,times",
    [
        ("0", [0]),
        ("20", [0]),
        ([1, 0, 1, 0], [0]),
        ("00", []),
        ("00", [np.nan]),
        ("00", [[0]]),
    ],
)
def test_bad_input(initial, times):
    with pytest.raises(ValueError):
        evolution.exact(
            evolution.ising_chain(2, 1.0, 0.5), initial=initial, times=times
        )


@pytest.mark.parametrize(
    "dt,steps,order", [(np.nan, 2, 1), (0.1, -1, 1), (0.1, 1, 3), (0.1, True, 1)]
)
def test_bad_plan(dt, steps, order):
    with pytest.raises(ValueError):
        evolution.trotter(
            evolution.ising_chain(2, 1.0, 0.5), dt=dt, steps=steps, order=order
        )


def test_trotter_converges_at_fixed_time():
    h = evolution.PauliSum([(0.6, "X"), (0.9, "Z")])
    target = evolution.exact(h, initial="0", times=[1.0]).states[0]
    for order in (1, 2):
        errors = []
        for n in (4, 8):
            plan = evolution.trotter(h, dt=1 / n, steps=n, order=order)
            psi = simulate(plan.to_squin())
            errors.append(np.linalg.norm(psi - target * np.vdot(target, psi)))
        assert errors[0] / errors[1] == pytest.approx(2**order, rel=0.05)


@pytest.mark.parametrize("start", [-5.0, 5.0])
def test_short_uniform_grid_away_from_zero(start):
    h = evolution.PauliSum([(1.0, "X")])
    times = np.linspace(start, start + 0.01, 3)
    run = evolution.exact(h, initial="0", times=times)
    expected = np.column_stack((np.cos(times), -1j * np.sin(times)))
    np.testing.assert_allclose(run.states, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        run.expectation("Z"), np.cos(2 * times), atol=1e-12, rtol=0
    )
