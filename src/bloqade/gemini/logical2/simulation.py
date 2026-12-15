"""Run the logical frontend on the physical simulator."""

from typing import TypeVar
from dataclasses import field, dataclass

from kirin import ir
from kirin.dialects import func
from bloqade.lanes.noise_model import generate_simple_noise_model
from bloqade.lanes.dialects.arch import NewAt
from bloqade.lanes.dialects.steane713.stmts import TerminalLogicalMeasurement
from bloqade.lanes.rewrite.move2squin.noise import NoiseModelABC
from bloqade.lanes.heuristics.physical.movement import make_physical_placement_strategy
from bloqade.lanes.dialects.steane713.extensions.stmts import StarR, StarRz

from bloqade.gemini import logical, physical
from bloqade.simulation import PPVMSimulatorBackend, AbstractSimulatorBackend
from bloqade.gemini.physical import qec
from bloqade.gemini.physical.simulation import PhysicalSimulatorTask

T = TypeVar("T")


def lower(kernel: ir.Method[[], T]) -> ir.Method[[], T]:
    """Expand a logical kernel into a physical kernel, retaining its readout."""
    mt = kernel.similar()
    assert logical.kernel.run_pass is not None
    logical.kernel.run_pass(mt)
    for stmt in list(mt.callable_region.walk()):
        if isinstance(stmt, NewAt):
            raise NotImplementedError(
                "logical2 does not support pinned logical allocations"
            )
        if isinstance(stmt, (StarR, StarRz)):
            raise NotImplementedError("logical2 does not support STAR rotations")
        if isinstance(stmt, TerminalLogicalMeasurement):
            stmt.replace_by(func.Invoke((stmt.qubits,), callee=qec.terminal_measure))
    qec.LowerToPhysical(qec.Steane7())._expand(mt, readout=None)
    return mt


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
