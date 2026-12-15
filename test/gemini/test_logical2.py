"""Run the same Steane sources with logical and the physical QEC frontend."""

import math

import pytest
from kirin.dialects import func
from kirin.ir.exception import ValidationErrorGroup
from bloqade.lanes.utils import constant_float
from bloqade.lanes.dialects import move
from bloqade.lanes.bytecode.encoding import LocationAddress
from bloqade.lanes.arch.gemini.logical import steane7_transversal_map

from bloqade import squin
from bloqade.gemini import logical, logical2, physical
from bloqade.gemini.physical import qec
from bloqade.gemini.logical.kernels import (
    build_msd_kernels,
    build_bell_state_kernels,
    compose_tomography_kernels,
)


def test_zero_initialization_without_gates():
    @logical2.kernel
    def circuit():
        return logical2.default_post_processing(logical2.qalloc(1))

    routed = logical2.GeminiLogicalSimulator().task(circuit)
    native = logical2.GeminiLogicalSimulator(code=qec.GeminiSteane7()).task(circuit)
    assert routed.cz_pulse_count == 3
    assert native.cz_pulse_count == 0
    for task in (routed, native):
        result = task.run(shots=4, with_noise=False)
        assert result.observables == [[False]] * 4
        assert result.detectors == [[False] * 3] * 4

    def calls(kernel):
        return [
            op.callee
            for op in kernel.callable_region.walk()
            if isinstance(op, func.Invoke)
        ]

    clean, noisy = native.noise_model.get_logical_initialize()
    assert calls(native.noiseless_physical_squin_kernel) == [clean]
    assert calls(native.physical_squin_kernel) == [noisy]


@pytest.mark.parametrize("code", [qec.Steane7(), qec.GeminiSteane7()])
def test_mixed_preparations_and_readout_order(code):
    @logical.kernel
    def circuit():
        q = logical.qalloc(4)
        logical.u3(math.pi / 2, math.pi / 2, 0.0, q[0])
        logical.sqrt_x(q[0])
        logical.rx(math.pi, q[1])
        logical.broadcast.ry(math.pi, q[2:])
        return logical.default_post_processing(q[::-1])

    source = circuit.similar()
    task = logical2.GeminiLogicalSimulator(code=code).task(circuit)
    assert circuit.is_structurally_equal(source)
    assert task.source_squin_kernel.dialects is physical.kernel
    reference = logical.GeminiLogicalSimulator().task(circuit)
    expected = reference.run(shots=4, with_noise=False)
    actual = task.run(shots=4, with_noise=False)
    assert actual.observables == expected.observables == [[True, True, True, False]] * 4
    assert actual.detectors == expected.detectors == [[False] * 12] * 4


@pytest.mark.parametrize("code", [qec.Steane7(), qec.GeminiSteane7()])
def test_bell_with_custom_readout(code):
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

    task = logical2.GeminiLogicalSimulator(code=code).task(circuit)
    result = task.run(shots=16, with_noise=False)
    assert result.detectors == result.observables == [[False]] * 16
    for (a, zz), row in zip(result.return_values, result.measurements, strict=True):
        assert list(a) == list(row[:7])
        assert not zz
    assert task.detector_error_model.num_detectors == 1


def test_native_initialization_follows_fill_in_allocation_order():
    @logical2.kernel
    def circuit():
        q = logical2.qalloc(2)
        logical2.u3(math.pi / 2, -math.pi / 4, math.pi / 8, q[1])
        logical2.cx(q[1], q[0])
        return logical2.default_post_processing(q[::-1])

    code = qec.GeminiSteane7()
    simulation = logical2.GeminiLogicalSimulator(code=code).task(circuit)
    hardware = logical2.lower_to_move(circuit, code=code)

    def initialization(program):
        fill, init, *body = [
            op
            for op in program.callable_region.walk()
            if isinstance(op, move.StatefulStatement)
        ]
        assert isinstance(fill, move.Fill)
        assert fill.location_addresses == (*code.locations[0], *code.locations[1])
        assert isinstance(init, (move.PhysicalInitialize, move.LogicalInitialize))
        assert init.current_state is fill.result
        assert body[0].current_state is init.result
        assert not any(
            isinstance(op, (move.PhysicalInitialize, move.LogicalInitialize))
            for op in body
        )
        assert list(map(constant_float, init.thetas)) == [0.0, 0.25]
        assert list(map(constant_float, init.phis)) == [0.0, -0.125]
        assert list(map(constant_float, init.lams)) == [0.0, 0.0625]

        # The single CX moves atoms out and back.
        assert sum(isinstance(op, move.CZ) for op in body) == 1
        moves = [set(op.lanes) for op in body if isinstance(op, move.Move)]
        assert moves
        assert moves == [
            {lane.reverse() for lane in layer} for layer in reversed(moves)
        ]
        return init

    simulated = initialization(simulation.physical_move_kernel)
    assert isinstance(simulated, move.PhysicalInitialize)
    native = initialization(hardware)
    assert isinstance(native, move.LogicalInitialize)
    assert native.location_addresses == (LocationAddress(0, 0), LocationAddress(4, 0))
    for address, block in zip(
        native.location_addresses, simulated.location_addresses, strict=True
    ):
        sites = steane7_transversal_map(address)
        assert sites is not None
        assert tuple(sites) == block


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
