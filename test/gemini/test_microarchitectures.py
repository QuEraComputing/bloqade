from collections import Counter

import pytest

from bloqade import squin
from bloqade.gemini import physical
from bloqade.simulation import PPVMSimulatorBackend
from bloqade.gemini.physical import qec


@squin.kernel
def logical_zero():
    return squin.broadcast.measure(squin.qalloc(1))


@squin.kernel
def phase_flip():
    q = squin.qalloc(1)
    squin.h(q[0])
    squin.z(q[0])
    squin.h(q[0])
    return squin.broadcast.measure(q)


@squin.kernel
def controlled_phase():
    q = squin.qalloc(2)
    squin.x(q[0])
    squin.h(q[1])
    squin.cz(q[0], q[1])
    squin.h(q[1])
    squin.x(q[0])
    return squin.broadcast.measure(q[::-1])


@squin.kernel
def bell_pair():
    q = squin.qalloc(2)
    squin.h(q[0])
    squin.cx(q[0], q[1])
    return squin.broadcast.measure(q)


def verify_logical_kernels(microarch):
    """Compare joint Z readouts for the kernels this code supports."""
    assert microarch.locations, "The code must declare at least one block"
    shots = 2048
    sampler = PPVMSimulatorBackend(seed=42)
    simulator = physical.GeminiPhysicalSimulator(backend=sampler)
    for kernel, blocks, gates in (
        (logical_zero, 1, ()),
        (phase_flip, 1, (microarch.h, microarch.z)),
        (controlled_phase, 2, (microarch.x, microarch.h, microarch.cz)),
        (bell_pair, 2, (microarch.h, microarch.cx)),
    ):
        if blocks > len(microarch.locations) or None in gates:
            continue
        logical = sampler.sample(kernel, shots=shots).measurements
        assert logical is not None
        compiled = qec.LowerToPhysical(microarch).emit(kernel)
        encoded = simulator.task(compiled).run(shots=shots, with_noise=False)

        assert not any(map(any, encoded.detectors)), kernel.sym_name

        # Compare complete bit strings so the check also sees Bell correlations.
        expected = Counter(map(tuple, logical))
        actual = Counter(map(tuple, encoded.observables))
        # Eight percentage points is over five standard deviations at 2048 shots.
        assert actual == pytest.approx(expected, abs=0.08 * shots), kernel.sym_name


@pytest.mark.parametrize(
    "microarch",
    [
        qec.Steane7(),
        qec.Shor9(),
        qec.FourQubit(),
        pytest.param(qec.FourQubit(use_ancillas=False), id="FourQubit-no-ancillas"),
        qec.FiveQubit(),
        pytest.param(qec.FiveQubit(use_ancillas=False), id="FiveQubit-no-ancillas"),
        qec.FlaggedSteane7(),
        pytest.param(
            qec.FlaggedSteane7(use_ancillas=False), id="FlaggedSteane7-no-ancillas"
        ),
    ],
    ids=lambda code: type(code).__name__,
)
def test_microarchitecture(microarch):
    verify_logical_kernels(microarch)
