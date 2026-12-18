import json

import pytest
from kirin import ir
from bloqade.types import Register
from bloqade.squin.gate import stmts as gate
from kirin.ir.exception import ValidationErrorGroup
from bloqade.lanes.dialects import move
from bloqade.lanes.bytecode.encoding import LocationAddress

from bloqade import squin
from bloqade.gemini import physical
from bloqade.gemini.physical import qec


@pytest.mark.parametrize("roundtrip", [False, True], ids=["original", "json"])
def test_steane_gates_and_readout_order(roundtrip):
    @squin.kernel
    def circuit():
        q = squin.qalloc(2)
        squin.h(q[0])
        squin.z(q[0])
        squin.h(q[0])
        squin.cx(q[0], q[1])
        squin.x(q[0])
        return squin.broadcast.measure(q[::-1])

    source = circuit.similar()
    code = qec.Steane7()
    if roundtrip:
        code = qec.loads(qec.dumps(code))
    compiled = qec.LowerToPhysical(code).emit(circuit)
    assert circuit.is_structurally_equal(source)
    assert compiled.dialects is physical.kernel
    assert (
        compiled.return_type == compiled.callable_region.blocks[0].last_stmt.value.type
    )
    result = (
        physical.GeminiPhysicalSimulator().task(compiled).run(shots=4, with_noise=False)
    )
    assert result.detectors == [[False] * 6] * 4
    assert result.observables == [[True, False]] * 4


def test_steane_preserves_broadcasts_and_pair_order():
    @squin.kernel
    def circuit():
        q = squin.qalloc(4)
        squin.broadcast.y(q[1:3])
        squin.broadcast.cx(q[:2], q[3:1:-1])
        return squin.broadcast.measure(q)

    compiled = qec.LowerToPhysical(qec.Steane7()).emit(circuit)
    y, cx = [
        op
        for op in compiled.callable_region.walk()
        if isinstance(op, (gate.Y, gate.CX))
    ]
    assert len(y.qubits.owner.values) == 14
    assert len(cx.controls.owner.values) == len(cx.targets.owner.values) == 14

    task = physical.GeminiPhysicalSimulator().task(compiled)
    result = task.run(shots=4, with_noise=False)
    assert result.detectors == [[False] * 12] * 4
    assert result.observables == [[False, True, False, False]] * 4


class MarkerCode(qec.Microarchitecture):
    """Block index 0 carries the logical bit. Index 1 holds a fixed one."""

    locations = (
        (LocationAddress(0, 0), LocationAddress(0, 1)),
        (LocationAddress(2, 1), LocationAddress(2, 0)),
    )

    @physical.kernel(verify=False)
    def initialize(q: Register):
        physical.x(q[1])

    @physical.kernel(verify=False)
    def observable(bits):
        return physical.set_observable([bits[0]])

    @physical.kernel(verify=False)
    def x(q: Register):
        physical.x(q[0])

    @physical.kernel(verify=False)
    def h(q: Register):
        physical.h(q[0])

    @physical.kernel(verify=False)
    def cz(control: Register, target: Register):
        physical.cz(control[0], target[0])


def test_custom_block_layout_and_raw_readout():
    @squin.kernel
    def circuit():
        first = squin.qalloc(1)
        second = squin.qalloc(1)
        squin.h(second[0])
        squin.s_adj(second[0])
        squin.s_adj(second[0])
        squin.h(second[0])
        squin.cx(first[0], second[0])
        squin.cx(second[0], first[0])
        squin.broadcast.x(second)
        return squin.broadcast.measure(second + first)

    class MarkerCodeWithCX(MarkerCode):
        observable = None

        @property
        def s_adj(self):
            return physical.broadcast.s_adj

    original = MarkerCodeWithCX()
    original.cx = qec.helpers.cx_from_cz_h(original.cz, original.h)
    code = qec.loads(qec.dumps(original))
    assert code.detectors is None and code.observable is None
    compiled = qec.LowerToPhysical(code).emit(circuit, readout=qec.terminal_measure)
    task = physical.GeminiPhysicalSimulator().task(compiled)
    fill = next(
        s
        for s in task.physical_move_kernel.callable_region.walk()
        if isinstance(s, move.Fill)
    )
    assert (
        tuple(fill.location_addresses) == original.locations[0] + original.locations[1]
    )
    # The second logical bit is zero, the first is one, and both markers are one.
    for shot in task.run(shots=4, with_noise=False).return_values:
        assert [list(block) for block in shot] == [[False, True], [True, True]]


class RecordingCX(MarkerCode):
    """Copy the control into a fresh atom each time CX runs."""

    @physical.kernel(verify=False)
    def cx(control: Register, target: Register) -> Register:
        record = physical.qalloc(1)
        physical.cx(control[0], record[0])
        physical.cx(control[0], target[0])
        return record


def test_flags_follow_their_first_operand_to_readout():
    @squin.kernel
    def circuit():
        q = squin.qalloc(2)
        squin.cx(q[0], q[1])
        squin.x(q[0])
        squin.cx(q[0], q[1])
        return squin.broadcast.measure(q[::-1])

    code = RecordingCX()
    lower = qec.LowerToPhysical(code)
    with pytest.raises(ValueError, match="cx_detectors"):
        lower.emit(circuit)

    kernel = lower.emit(circuit, readout=qec.terminal_measure)
    task = physical.GeminiPhysicalSimulator().task(kernel)
    for second, first in task.run(shots=4, with_noise=False).return_values:
        assert list(first) == [True, True, False, True]
        assert list(second) == [True, True]


def test_detector_selection_follows_each_logical_gate():
    class RecordingGates(MarkerCode):
        # Both gates return a copy of the same [data, marker] pair.
        @physical.kernel(verify=False)
        def s(q: Register) -> Register:
            record = physical.qalloc(2)
            physical.broadcast.cx(q, record)
            return record

        z = s

        @physical.kernel(verify=False)
        def s_detectors(bits):
            return [physical.set_detector(bits[:1], [])]

        @physical.kernel(verify=False)
        def z_detectors(bits):
            return [physical.set_detector(bits, [])]

    @squin.kernel
    def circuit():
        q = squin.qalloc(2)
        squin.s(q[0])
        squin.broadcast.z(q)
        squin.x(q[0])
        squin.s(q[0])
        return squin.broadcast.measure(q[::-1])

    kernel = qec.LowerToPhysical(RecordingGates()).emit(circuit)
    result = (
        physical.GeminiPhysicalSimulator().task(kernel).run(shots=4, with_noise=False)
    )
    # q1 has one Z parity. On q0 we read the data, the parity, then the flipped data.
    assert result.detectors == [[True, False, True, True]] * 4
    assert result.observables == [[False, True]] * 4


def test_json_preserves_addresses_and_kirin_methods():
    class ZonedSteane(qec.Steane7):
        def __init__(self, zone):
            self.locations = tuple(
                tuple(site.replace(zone_id=zone) for site in row)
                for row in self.locations
            )

    original = ZonedSteane(2)
    restored = qec.loads(qec.dumps(original))
    assert type(restored).__name__ == "ZonedSteane"
    assert restored.locations == original.locations
    for name in ("initialize", "initialize_broadcast", "cz", "detectors"):
        kernel = getattr(original, name)
        decoded = getattr(restored, name)
        assert decoded.dialects is kernel.dialects
        assert decoded.is_structurally_equal(kernel)


def test_json_rejects_native_initialization():
    class NativeCode(MarkerCode):
        native_initialization = True

    for code in (qec.GeminiSteane7(), NativeCode()):
        with pytest.raises(ValueError, match="native_initialization"):
            qec.dumps(code)


def test_json_restores_additional_dialect_group():
    dialects = physical.kernel.add(ir.Dialect("custom_qec"))
    prepare = MarkerCode.initialize

    class CustomCode(MarkerCode):
        @dialects(verify=False, inline=False)
        def initialize(q: Register):
            prepare(q)

    original = CustomCode()
    payload = qec.dumps(original)
    with pytest.raises(ValueError, match="custom_qec"):
        qec.loads(payload)
    restored = qec.loads(payload, dialects=dialects)
    assert restored.initialize.dialects is dialects
    assert restored.initialize.is_structurally_equal(original.initialize)


def test_json_preserves_custom_default_readout():
    class FlippedReadout(MarkerCode):
        default_post_processing = qec.Readout(
            prepare=MarkerCode.x, observable=MarkerCode.observable
        )

    @squin.kernel
    def circuit():
        return squin.broadcast.measure(squin.qalloc(1))

    code = qec.loads(qec.dumps(FlippedReadout()))
    compiled = qec.LowerToPhysical(code).emit(circuit)
    result = (
        physical.GeminiPhysicalSimulator().task(compiled).run(shots=1, with_noise=False)
    )
    assert result.observables == [[True]]


def test_json_format_and_version():
    document = json.loads(qec.dumps(MarkerCode()))
    assert document["format"] == "bloqade.gemini.physical.qec.Microarchitecture"
    assert document["version"] == "1"
    assert isinstance(document["kernels"]["initialize"], dict)
    for field in ("format", "version"):
        with pytest.raises(ValueError):
            qec.loads(json.dumps({**document, field: "unknown"}))


def test_cx_requires_opt_in_even_with_cz_and_h():
    @squin.kernel
    def circuit():
        q = squin.qalloc(2)
        squin.cx(q[0], q[1])
        return squin.broadcast.measure(q)

    with pytest.raises(ValueError, match="MarkerCode does not implement cx"):
        qec.LowerToPhysical(MarkerCode()).emit(circuit, readout=qec.terminal_measure)


def test_incomplete_readout():
    @squin.kernel
    def circuit():
        q = squin.qalloc(2)
        return squin.broadcast.measure(q[:1])

    with pytest.raises(ValidationErrorGroup, match="all qubits must be measured"):
        qec.LowerToPhysical(qec.Steane7()).emit(circuit)


def test_duplicate_readout():
    @squin.kernel
    def circuit():
        q = squin.qalloc(1)
        return squin.broadcast.measure(q + q)

    with pytest.raises(ValueError, match="distinct qubits"):
        qec.LowerToPhysical(qec.Steane7()).emit(circuit)


def test_measurement_must_be_returned():
    @squin.kernel
    def circuit():
        q = squin.qalloc(1)
        squin.broadcast.measure(q)
        return q

    with pytest.raises(ValueError, match="Unsupported logical operation measure"):
        qec.LowerToPhysical(qec.Steane7()).emit(circuit)


def test_layout_capacity():
    @squin.kernel
    def circuit():
        q = squin.qalloc(11)
        return squin.broadcast.measure(q)

    with pytest.raises(ValueError, match="room for 10 blocks"):
        qec.LowerToPhysical(qec.Steane7()).emit(circuit)


@pytest.mark.parametrize(
    "layout",
    [
        (),
        ((),),
        (MarkerCode.locations[0], MarkerCode.locations[1][:1]),
        (MarkerCode.locations[0], MarkerCode.locations[0]),
    ],
    ids=["empty-layout", "empty-block", "unequal-block-width", "shared-sites"],
)
def test_invalid_block_layout(layout):
    @squin.kernel
    def circuit():
        return squin.broadcast.measure(squin.qalloc(1))

    class InvalidLayout(MarkerCode):
        locations = layout

    with pytest.raises(ValueError):
        qec.LowerToPhysical(InvalidLayout()).emit(circuit, readout=qec.terminal_measure)
