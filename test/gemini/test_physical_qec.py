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


class SiteZeroCode(qec.Microarchitecture):
    """Site 0 stores the logical bit. Site 1 holds a marker initialized to one.

    Each row lists sites 0 and 1, so the position of site 0 in the register
    equals the site ID of the first entry.
    """

    locations = (
        (LocationAddress(0, 0), LocationAddress(0, 1)),
        (LocationAddress(2, 1), LocationAddress(2, 0)),
    )

    @physical.kernel(verify=False)
    def initialize(q: Register, sites: qec.Locations):
        physical.x(q[1 - sites[0].site_id])

    @physical.kernel(verify=False)
    def x(q: Register, sites: qec.Locations):
        physical.x(q[sites[0].site_id])

    @physical.kernel(verify=False)
    def h(q: Register, sites: qec.Locations):
        physical.h(q[sites[0].site_id])

    @physical.kernel(verify=False)
    def cz(
        control: Register,
        target: Register,
        control_sites: qec.Locations,
        target_sites: qec.Locations,
    ):
        physical.cz(control[control_sites[0].site_id], target[target_sites[0].site_id])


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

    code = SiteZeroCode()
    compiled = qec.LowerToPhysical(code).emit(circuit, readout=qec.terminal_measure)
    task = physical.GeminiPhysicalSimulator().task(compiled)
    fill = next(
        s
        for s in task.physical_move_kernel.callable_region.walk()
        if isinstance(s, move.Fill)
    )
    assert tuple(fill.location_addresses) == code.locations[0] + code.locations[1]
    # The second block reads marker, zero. The first reads one, marker.
    for shot in task.run(shots=4, with_noise=False).return_values:
        assert [list(block) for block in shot] == [[True, False], [True, True]]


def test_missing_code_gate():
    @squin.kernel
    def circuit():
        q = squin.qalloc(1)
        squin.z(q[0])
        return squin.broadcast.measure(q)

    with pytest.raises(ValueError, match="SiteZeroCode does not implement z"):
        qec.LowerToPhysical(SiteZeroCode()).emit(circuit)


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
        (SiteZeroCode.locations[0], SiteZeroCode.locations[1][:1]),
        (SiteZeroCode.locations[0], SiteZeroCode.locations[0]),
    ],
    ids=["empty-layout", "empty-block", "unequal-block-width", "shared-sites"],
)
def test_invalid_block_layout(layout):
    @squin.kernel
    def circuit():
        return squin.broadcast.measure(squin.qalloc(1))

    class InvalidLayout(SiteZeroCode):
        locations = layout

    with pytest.raises(ValueError):
        qec.LowerToPhysical(InvalidLayout()).emit(circuit, readout=qec.terminal_measure)
