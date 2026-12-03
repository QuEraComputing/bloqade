import pytest
from kirin.dialects import ilist
from bloqade.lanes.dialects import move
from bloqade.lanes.bytecode.encoding import LocationAddress

from bloqade import squin
from bloqade.gemini import new_at, physical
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


class BitFlipCode(qec.Microarchitecture):
    """Three-atom bit-flip code, with raw Z readout."""

    @physical.kernel(verify=False)
    def allocate(index: int):
        word = 2 * index
        return ilist.IList([new_at(0, word, 0), new_at(0, word, 1), new_at(0, word, 2)])

    y = physical.broadcast.y


def test_custom_block_layout_and_raw_readout():
    @squin.kernel
    def flip():
        first = squin.qalloc(1)
        second = squin.qalloc(1)
        squin.broadcast.y(second)
        return squin.broadcast.measure(second + first)

    compiled = qec.LowerToPhysical(BitFlipCode()).emit(
        flip, readout=qec.terminal_measure
    )
    task = physical.GeminiPhysicalSimulator().task(compiled)
    fill = next(
        s
        for s in task.physical_move_kernel.callable_region.walk()
        if isinstance(s, move.Fill)
    )
    assert list(fill.location_addresses) == [
        LocationAddress(zone_id=0, word_id=word, site_id=i)
        for word in (0, 2)
        for i in range(3)
    ]
    for shot in task.run(shots=4, with_noise=False).return_values:
        assert [list(block) for block in shot] == [[True] * 3, [False] * 3]


def test_missing_code_gate():
    @squin.kernel
    def circuit():
        q = squin.qalloc(1)
        squin.h(q[0])
        return squin.broadcast.measure(q)

    with pytest.raises(ValueError, match="BitFlipCode does not implement h"):
        qec.LowerToPhysical(BitFlipCode()).emit(circuit)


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
