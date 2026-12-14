import math

import pytest
from bloqade.lanes.dialects import move

from bloqade import squin
from bloqade.gemini import physical
from bloqade.simulation import PPVMSimulatorBackend
from bloqade.gemini.physical import qec


def test_steane_encodes_all_inputs_in_three_cz_layers():
    @squin.kernel
    def circuit():
        a = squin.qalloc(2)
        squin.u3(math.pi / 2, math.pi / 2, 0.0, a[0])
        squin.sqrt_x(a[0])  # |+i> to |0>
        b = squin.qalloc(3)
        squin.rx(math.pi, a[1])
        squin.broadcast.ry(math.pi / 2, b[:2])
        squin.broadcast.h(b[:2])
        return squin.broadcast.measure(b + a)

    compiled = qec.LowerToPhysical(qec.Steane7()).emit(circuit)
    task = physical.GeminiPhysicalSimulator().task(compiled)
    moves = task.physical_move_kernel.callable_region.walk()
    assert sum(isinstance(op, move.CZ) for op in moves) == 3
    result = task.run(shots=8, with_noise=False)
    assert result.observables == [[False, False, False, False, True]] * 8
    assert not any(map(any, result.detectors))


def test_steane_arbitrary_input_in_x_basis():
    @squin.kernel
    def circuit():
        q = squin.qalloc(1)
        squin.u3(1.2, -0.7, 0.3, q[0])
        squin.h(q[0])
        return squin.broadcast.measure(q)

    backend = PPVMSimulatorBackend(seed=42)
    shots = 2048
    expected = backend.sample(circuit, shots=shots).measurements
    assert expected is not None
    kernel = qec.LowerToPhysical(qec.Steane7()).emit(circuit)
    task = physical.GeminiPhysicalSimulator(backend=backend).task(kernel)
    result = task.run(shots=shots, with_noise=False)
    assert not any(map(any, result.detectors))
    assert sum(row[0] for row in result.observables) == pytest.approx(
        sum(row[0] for row in expected), abs=0.06 * shots
    )


def test_preparation_cannot_follow_an_encoded_gate():
    @squin.kernel
    def circuit():
        q = squin.qalloc(2)
        squin.cx(q[0], q[1])
        squin.ry(0.2, q[1])
        return squin.broadcast.measure(q)

    with pytest.raises(ValueError, match="first gate"):
        qec.LowerToPhysical(qec.Steane7()).emit(circuit)


def test_custom_encoder_replaces_steane_preparation():
    class AllOnes(qec.Steane7):
        initialize = physical.broadcast.x

    @squin.kernel
    def circuit():
        return squin.broadcast.measure(squin.qalloc(1))

    compiled = qec.LowerToPhysical(AllOnes()).emit(
        circuit, readout=qec.terminal_measure
    )
    task = physical.GeminiPhysicalSimulator().task(compiled)
    (row,) = task.run(shots=1, with_noise=False).return_values[0]
    assert list(row) == [True] * 7


def test_encoded_t_takes_precedence_over_preparation():
    class SteaneWithT(qec.Steane7):
        @physical.kernel(verify=False)
        def t(q):
            # Apply the phase to the logical Z parity, then uncompute it.
            physical.cx(q[1], q[0])
            physical.cx(q[5], q[0])
            physical.t(q[0])
            physical.cx(q[5], q[0])
            physical.cx(q[1], q[0])

    @squin.kernel
    def circuit():
        q = squin.qalloc(1)
        squin.h(q[0])
        squin.t(q[0])
        squin.t(q[0])
        squin.s_adj(q[0])
        squin.h(q[0])
        return squin.broadcast.measure(q)

    compiled = qec.LowerToPhysical(SteaneWithT()).emit(circuit)
    task = physical.GeminiPhysicalSimulator().task(compiled)
    result = task.run(shots=8, with_noise=False)
    assert result.observables == [[False]] * 8
    assert not any(map(any, result.detectors))
