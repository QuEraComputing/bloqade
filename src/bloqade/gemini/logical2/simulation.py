"""Run the logical frontend on the physical simulator."""

from math import tau
from typing import TypeVar
from dataclasses import field, dataclass

from kirin import ir, rewrite
from bloqade.qubit import stmts as qubit
from kirin.dialects import py, func
from bloqade.squin.gate import stmts as gate
from bloqade.lanes.utils import constant_float
from bloqade.lanes.noise_model import generate_simple_noise_model
from bloqade.lanes.dialects.arch import NewAt
from bloqade.lanes.arch.gemini.logical import steane7_initialize
from bloqade.lanes.dialects.steane713.stmts import TerminalLogicalMeasurement
from bloqade.lanes.rewrite.move2squin.noise import NoiseModelABC
from bloqade.squin.rewrite.non_clifford_to_U3 import RewriteNonCliffordToU3
from bloqade.lanes.heuristics.physical.movement import make_physical_placement_strategy
from bloqade.lanes.dialects.steane713.extensions.stmts import StarR, StarRz

from bloqade.gemini import logical, physical
from bloqade.simulation import PPVMSimulatorBackend, AbstractSimulatorBackend
from bloqade.gemini.physical import qec
from bloqade.gemini.physical.simulation import PhysicalSimulatorTask
from bloqade.gemini.physical.qec.lowering import _register

T = TypeVar("T")


def _turns(angle: ir.SSAValue) -> float:
    value = constant_float(angle)
    if value is None:
        raise ValueError("Initial rotation angles must be constant")
    return value


def lower(kernel: ir.Method[[], T]) -> ir.Method[[], T]:
    """Expand a logical kernel into a physical kernel, retaining its readout."""
    mt = kernel.similar()
    assert logical.kernel.run_pass is not None
    logical.kernel.run_pass(mt)
    # Logical validation ensures each rotation is the first gate on its input.
    rewrite.Walk(RewriteNonCliffordToU3()).rewrite(mt.code)
    code = qec.Steane7()
    inputs = {}
    for stmt in list(mt.callable_region.walk()):
        if isinstance(stmt, qubit.New):
            inputs[stmt.result] = (0.0, 0.0, 0.0)
        elif isinstance(stmt, gate.U3):
            angles = (_turns(stmt.theta), _turns(stmt.phi), _turns(stmt.lam))
            for q in _register(stmt.qubits):
                inputs[q] = angles
            stmt.delete()
        elif isinstance(stmt, NewAt):
            raise NotImplementedError(
                "logical2 does not support pinned logical allocations"
            )
        elif isinstance(stmt, (StarR, StarRz)):
            raise NotImplementedError("logical2 does not support STAR rotations")
        elif isinstance(stmt, TerminalLogicalMeasurement):
            stmt.replace_by(func.Invoke((stmt.qubits,), callee=qec.terminal_measure))

    # The QEC rewrite replaces each logical operand with its pinned register.
    for q, angles in inputs.items():
        if not any(angles):
            func.Invoke((q,), callee=code.initialize).insert_after(q.owner)
            continue
        args = []
        for angle in angles:
            radians = py.Constant(tau * angle)
            radians.insert_before(q.owner)
            args.append(radians.result)
        func.Invoke((*args, q), callee=steane7_initialize).insert_after(q.owner)
    return qec.LowerToPhysical(code)._expand(mt)


@dataclass
class GeminiLogicalSimulator:
    """Run a logical circuit with explicit physical encoding, routing and noise.

    Keep the source broadcasts intact with sequential scheduling. Cascade
    routing moves groups of atoms together across the physical buses.
    """

    noise_model: NoiseModelABC = field(default_factory=generate_simple_noise_model)
    backend: AbstractSimulatorBackend = field(default_factory=PPVMSimulatorBackend)

    def task(self, logical_kernel: ir.Method[[], T]) -> PhysicalSimulatorTask[T]:
        """Compile the supplied logical kernel into a physical simulation task."""
        simulator = physical.GeminiPhysicalSimulator(
            noise_model=self.noise_model,
            backend=self.backend,
            placement_strategy=make_physical_placement_strategy(strategy="cascade"),
        )
        return simulator.task(lower(logical_kernel))
