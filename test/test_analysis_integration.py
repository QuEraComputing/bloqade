from collections import Counter

import pytest

from bloqade import squin
from bloqade.gemini import GeminiPhysicalSimulator
from bloqade.pyqrack import StackMemorySimulator
from bloqade.results import Analysis


@squin.kernel
def flip_first():
    q = squin.qalloc(2)
    squin.x(q[0])
    return q


@squin.kernel
def measure_first_flipped():
    q = squin.qalloc(2)
    squin.x(q[0])
    return squin.broadcast.measure(q)


def test_pyqrack_shots_and_state_share_qubit_order():
    sim = StackMemorySimulator(min_qubits=2)
    probabilities = sim.task(measure_first_flipped).batch_run(shots=4)
    assert probabilities == {(1, 0): 1.0}

    # PyQrack puts q0 in the low bit of the state index and first in the tuple.
    task = sim.task(flip_first)
    state = Analysis(state_vector=task.state_vector())
    sampled = Analysis(probabilities=probabilities)
    # reduced_density_matrix puts its first argument in the high bit.
    q = task.qubits()
    density = Analysis(density_matrix=sim.reduced_density_matrix([q[1], q[0]]))
    for data in (sampled, state, density):
        assert data.probabilities() == pytest.approx({"10": 1.0})
        assert data.expectation("ZI") == pytest.approx(-1)
        assert data.expectation("IZ") == pytest.approx(1)


@squin.kernel
def return_one_of_two_measurements():
    q = squin.qalloc(2)
    squin.x(q[0])
    bits = squin.broadcast.measure(q)
    return bits[1]


def test_gemini_uses_raw_measurements_even_when_kernel_returns_one_bit():
    task = GeminiPhysicalSimulator().task(return_one_of_two_measurements)
    result = task.run(shots=4, with_noise=False)
    assert result.return_values == [False] * 4
    expected = Counter(
        "".join(str(int(bit)) for bit in row) for row in result.measurements
    )
    assert Analysis(result).counts() == expected == {"10": 4}
