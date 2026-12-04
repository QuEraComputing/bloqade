import pytest
from bloqade.types import Register
from bloqade.lanes.dialects import move
from bloqade.lanes.bytecode.encoding import LocationAddress

from bloqade import squin
from bloqade.gemini import physical
from bloqade.gemini.physical import qec


def test_steane_gates_and_readout_order():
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
    compiled = qec.LowerToPhysical(qec.Steane7()).emit(circuit)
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
        squin.broadcast.x(second)
        squin.cx(first[0], second[0])
        squin.cx(second[0], first[0])
        squin.broadcast.x(second)
        return squin.broadcast.measure(second + first)

    class MarkerCodeWithCX(MarkerCode):
        cx = qec.helpers.cx_from_cz_h(MarkerCode.cz, MarkerCode.h)

    code = MarkerCodeWithCX()
    compiled = qec.LowerToPhysical(code).emit(circuit, readout=qec.terminal_measure)
    task = physical.GeminiPhysicalSimulator().task(compiled)
    fill = next(
        s
        for s in task.physical_move_kernel.callable_region.walk()
        if isinstance(s, move.Fill)
    )
    assert tuple(fill.location_addresses) == code.locations[0] + code.locations[1]
    # The second logical bit is zero, the first is one, and both markers are one.
    for shot in task.run(shots=4, with_noise=False).return_values:
        assert [list(block) for block in shot] == [[False, True], [True, True]]


class RecordingCX(MarkerCode):
    """Copy the control into a fresh atom each time CX runs."""

    ancilla_locations = tuple(LocationAddress(4, i) for i in range(3))
    ancillas_per_gate = {"cx": 1}

    @physical.kernel(verify=False)
    def cx(control: Register, target: Register, record: Register):
        physical.cx(control[0], record[0])
        physical.cx(control[0], target[0])


def test_ancillas_follow_their_first_operand_to_readout():
    @squin.kernel
    def circuit():
        q = squin.qalloc(2)
        squin.cx(q[0], q[1])
        squin.x(q[0])
        squin.cx(q[0], q[1])
        return squin.broadcast.measure(q[::-1])

    code = RecordingCX()
    kernel = qec.LowerToPhysical(code).emit(circuit, readout=qec.terminal_measure)
    task = physical.GeminiPhysicalSimulator().task(kernel)
    for second, first in task.run(shots=4, with_noise=False).return_values:
        assert list(first) == [True, True, False, True]
        assert list(second) == [True, True]

    class ShortLayout(RecordingCX):
        ancilla_locations = RecordingCX.ancilla_locations[:1]

    with pytest.raises(ValueError, match="Insufficient fresh ancilla locations for cx"):
        qec.LowerToPhysical(ShortLayout()).emit(circuit, readout=qec.terminal_measure)


def test_cx_requires_opt_in_even_with_cz_and_h():
    @squin.kernel
    def circuit():
        q = squin.qalloc(2)
        squin.cx(q[0], q[1])
        return squin.broadcast.measure(q)

    with pytest.raises(ValueError, match="MarkerCode does not implement cx"):
        qec.LowerToPhysical(MarkerCode()).emit(circuit)


def test_incomplete_readout():
    @squin.kernel
    def circuit():
        q = squin.qalloc(2)
        return squin.broadcast.measure(q[:1])

    with pytest.raises(ValueError, match="Measure every allocated logical qubit"):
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
