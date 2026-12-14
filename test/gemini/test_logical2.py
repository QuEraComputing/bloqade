"""Run the same Steane sources with logical and the physical QEC frontend."""

import math

import pytest
from kirin.ir.exception import ValidationErrorGroup

from bloqade import squin
from bloqade.gemini import logical, logical2, physical
from bloqade.gemini.logical.kernels import (
    build_msd_kernels,
    build_bell_state_kernels,
    compose_tomography_kernels,
)


def test_mixed_preparations_and_readout_order():
    @logical.kernel
    def circuit():
        q = logical.qalloc(4)
        logical.u3(math.pi / 2, math.pi / 2, 0.0, q[0])
        logical.sqrt_x(q[0])
        logical.rx(math.pi, q[1])
        logical.broadcast.ry(math.pi, q[2:])
        return logical.default_post_processing(q[::-1])

    source = circuit.similar()
    task = logical2.GeminiLogicalSimulator().task(circuit)
    assert circuit.is_structurally_equal(source)
    assert task.source_squin_kernel.dialects is physical.kernel
    reference = logical.GeminiLogicalSimulator().task(circuit)
    expected = reference.run(shots=4, with_noise=False)
    actual = task.run(shots=4, with_noise=False)
    assert actual.observables == expected.observables == [[True, True, True, False]] * 4
    assert actual.detectors == expected.detectors == [[False] * 12] * 4


def test_bell_with_custom_readout():
    @logical2.kernel
    def circuit():
        q = logical2.qalloc(2)
        logical2.h(q[0])
        logical2.cx(q[0], q[1])
        bits = logical2.terminal_measure(q)
        a = bits[0]
        b = bits[1]
        squin.set_detector([a[0], a[1], a[2], a[3]], [0, 0])
        zz = squin.set_observable([a[0], a[1], a[5], b[0], b[1], b[5]])
        return a, zz

    task = logical2.GeminiLogicalSimulator().task(circuit)
    result = task.run(shots=16, with_noise=False)
    assert result.detectors == result.observables == [[False]] * 16
    for (a, zz), row in zip(result.return_values, result.measurements, strict=True):
        assert list(a) == list(row[:7])
        assert not zz
    assert task.detector_error_model.num_detectors == 1


def test_ten_qubit_fanout_preserves_four_cx_layers():
    fanout = build_bell_state_kernels(log=False).logical_circuit

    @logical.kernel
    def circuit():
        q = logical.qalloc(10)
        logical.h(q[0])
        fanout(q)
        return logical.default_post_processing(q)

    task = logical2.GeminiLogicalSimulator().task(circuit)
    assert task.cz_pulse_count == 3 + 4  # encoder and fan-out
    result = task.run(shots=32, with_noise=False)
    assert not any(map(any, result.detectors))
    assert all(len(set(row)) == 1 for row in result.observables)


def test_distillation_encodes_five_magic_states_in_parallel():
    msd = build_msd_kernels(math.acos(1 / math.sqrt(3)), math.pi / 4, 0.0, log=False)
    circuit = compose_tomography_kernels(msd)["Y"]
    task = logical2.GeminiLogicalSimulator().task(circuit)
    assert task.cz_pulse_count == 3 + 3  # encoder and distillation
    result = task.run(shots=16, with_noise=False)
    assert result.detectors == [[False] * 15] * 16


def test_unsupported_logical_features():
    @logical.kernel
    def pinned():
        q = logical.qalloc_at(logical.ilist.IList([1]))
        return logical.terminal_measure(q)

    @logical.kernel
    def star():
        q = logical.qalloc(1)
        logical.star_rz(math.pi / 16, q[0])
        return logical.terminal_measure(q)

    with pytest.raises(NotImplementedError, match="pinned"):
        logical2.lower(pinned)
    with pytest.raises(NotImplementedError, match="STAR"):
        logical2.lower(star)


def test_simulator_validates_before_expanding_gates():
    @logical2.kernel(verify=False)
    def circuit():
        q = logical2.qalloc(1)
        logical2.h(q[0])
        logical2.t(q[0])
        return logical2.terminal_measure(q)

    with pytest.raises(ValidationErrorGroup, match="first gate"):
        logical2.GeminiLogicalSimulator().task(circuit)
