"""Physical circuit diagrams and Gemini atom paths for isolated gadgets."""

from kirin import ir
from bloqade.types import Register
from bloqade.squin.gate import stmts as gate
from bloqade.lanes.utils import constant_float
from bloqade.lanes.dialects import move
from bloqade.lanes.transform import PhysicalPipeline
from bloqade.analysis.address import AddressReg, AddressAnalysis
from bloqade.lanes.analysis.atom import AtomState, AtomInterpreter

from bloqade import squin
from bloqade.gemini import physical
from bloqade.gemini.physical import qec


@squin.kernel
def _initialize():
    return squin.broadcast.measure(squin.qalloc(1))


@squin.kernel
def _one_block():
    q = squin.qalloc(1)
    squin.x(q[0])
    return squin.broadcast.measure(q)


@squin.kernel
def _two_blocks():
    q = squin.qalloc(2)
    squin.cx(q[0], q[1])
    return squin.broadcast.measure(q)


@physical.kernel(verify=False)
def _skip_encoding(q: Register):
    return


def _circuits(code: qec.Microarchitecture):
    yield "Initialize", 1, qec.LowerToPhysical(code).emit(
        _initialize, readout=qec.terminal_measure
    )

    class Probe(qec.Microarchitecture):
        """Use X and CX as slots for one- and two-block gadgets without encoding."""

        locations = code.locations

        @property
        def initialize(self) -> ir.Method:
            return _skip_encoding

    probe = Probe()
    lower = qec.LowerToPhysical(probe)
    if len(code.locations) >= 2:
        for name in ("cx", "cz"):
            probe.cx = getattr(code, name, None)
            if probe.cx is not None:
                yield name.upper(), 2, lower.emit(
                    _two_blocks, readout=qec.terminal_measure
                )
    for name in ("s", "h", "x", "z"):
        probe.x = getattr(code, name, None)
        if probe.x is not None:
            yield name.upper(), 1, lower.emit(_one_block, readout=qec.terminal_measure)


def _gates(body: ir.Method):
    """Split SQuIN broadcasts into individual gates in wire order."""
    frame, _ = AddressAnalysis(body.dialects).run(body)
    for op in body.callable_region.walk():
        if not isinstance(op, gate.Gate):
            continue
        name = type(op).__name__.replace("Sqrt", "√")
        if isinstance(op, gate.SingleQubitNonHermitianGate) and op.adjoint:
            name += "†"
        registers = []
        parameters = []
        for arg in op.args:
            value = frame.get(arg)
            if isinstance(value, AddressReg):
                registers.append(value.data)
            elif (angle := constant_float(arg)) is not None:
                parameters.append(angle)
            else:
                raise ValueError(f"Cannot resolve an operand of {op.name}")
        for qubits in zip(*registers, strict=True):
            yield {"name": name, "qubits": qubits, "parameters": parameters}


def _frames(pipeline: PhysicalPipeline, body: ir.Method):
    arch = pipeline.arch_spec
    program = pipeline.emit(body, no_raise=False)
    frame, _ = AtomInterpreter(program.dialects, arch_spec=arch).run(program)
    for op in program.callable_region.walk():
        if not isinstance(op, move.StatefulStatement):
            continue
        state = frame.get(op.result)
        if not isinstance(state, AtomState):
            raise ValueError(f"Cannot resolve atom positions for {op.name}")
        data = state.data
        locations = data.qubit_to_locations
        positions = [arch.get_position(locations[i]) for i in range(len(locations))]
        step = {"name": type(op).__name__, "positions": positions}
        if isinstance(op, move.Move):
            step["paths"] = {
                str(i): arch.get_path(lane) for i, lane in data.prev_lanes.items()
            }
            active = data.prev_lanes
        elif isinstance(op, move.CZ):
            controls, targets, _ = data.get_qubit_pairing(op.zone_address, arch)
            active = controls + targets
        elif isinstance(op, (move.LocalR, move.LocalRz)):
            active = [
                i for i, site in locations.items() if site in op.location_addresses
            ]
        else:
            active = locations
        yield {**step, "active": sorted(active)}


def describe(code: qec.Microarchitecture) -> dict:
    """Return layout and gadget data for the browser, in micrometers.

    Each gadget starts on the first one or two blocks. The circuit wires,
    frame positions and active atoms use allocation order, data then ancillas.
    A Move frame maps each moving atom index to the lane waypoints from the
    preceding frame to that frame, including both endpoints.
    """
    pipeline = PhysicalPipeline()
    blocks = [
        [pipeline.arch_spec.get_position(site) for site in row]
        for row in code.locations
    ]
    gadgets = []
    for name, count, body in _circuits(code):
        gates = list(_gates(body))
        frames = list(_frames(pipeline, body))
        width = len(blocks[0]) * count
        labels = [f"q{i}" for i in range(width)]
        labels.extend(f"a{i}" for i in range(len(frames[0]["positions"]) - width))
        gadgets.append(
            {"name": name, "labels": labels, "gates": gates, "frames": frames}
        )
    return {"blocks": blocks, "gadgets": gadgets}
