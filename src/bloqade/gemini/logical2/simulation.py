"""Run the logical frontend on the physical simulator."""

from typing import TypeVar
from functools import cached_property
from dataclasses import field, dataclass

from kirin import ir
from kirin.dialects import py, func
from bloqade.lanes.dialects import move
from bloqade.lanes.transform import (
    NoiseModelABC,
    PhysicalPipeline,
    MoveToSquinLogical,
    LogicalNoiseModelABC,
)
from bloqade.lanes.noise_model import generate_logical_noise_model
from bloqade.lanes.dialects.arch import NewAt
from bloqade.lanes.dialects.steane713.stmts import TerminalLogicalMeasurement
from bloqade.lanes.heuristics.physical.movement import make_physical_placement_strategy
from bloqade.lanes.dialects.steane713.extensions.stmts import StarR, StarRz

from bloqade.gemini import logical
from bloqade.simulation import PPVMSimulatorBackend, AbstractSimulatorBackend
from bloqade.gemini.physical import qec
from bloqade.gemini.post_processing import build_post_processing
from bloqade.gemini.physical.simulation import PhysicalSimulatorTask
from bloqade.gemini.physical.qec.lowering import DeferredInitialization

T = TypeVar("T")


def _expand(kernel: ir.Method[[], T], code: qec.Steane7, *, for_move: bool):
    """Expand logical gates and retain grouped physical readout."""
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
    initialization = qec.LowerToPhysical(code)._expand(
        mt, readout=None, for_move=for_move
    )
    return mt, initialization


def lower(
    kernel: ir.Method[[], T], *, code: qec.Steane7 | None = None
) -> ir.Method[[], T]:
    """Return standalone physical SQuIN, including the reference encoder."""
    mt, _ = _expand(kernel, code or qec.Steane7(), for_move=False)
    return mt


def _insert_initialization_after_fill(
    kernel: ir.Method, preparation: DeferredInitialization, *, simulation: bool
) -> None:
    (fill,) = (op for op in kernel.callable_region.walk() if isinstance(op, move.Fill))

    def constant(turns: float) -> ir.SSAValue:
        value = py.Constant(turns)
        value.insert_before(fill)
        return value.result

    thetas, phis, lams = (
        tuple(map(constant, values)) for values in zip(*preparation.angles)
    )
    # Capture all state consumers, including Store, before adding the initializer.
    uses = tuple(fill.result.uses)
    if simulation:
        init = move.PhysicalInitialize(
            fill.result, thetas, phis, lams, location_addresses=preparation.blocks
        )
    else:
        # Each Gemini block starts at site 0 of its own word, its logical address.
        init = move.LogicalInitialize(
            fill.result,
            thetas,
            phis,
            lams,
            location_addresses=tuple(block[0] for block in preparation.blocks),
        )
    init.insert_after(fill)
    for use in uses:
        use.stmt.args[use.index] = init.result


def _compile(kernel: ir.Method[[], T], code: qec.Steane7, *, simulation: bool):
    body, initialization = _expand(kernel, code, for_move=True)
    pipeline = PhysicalPipeline(
        placement_strategy=make_physical_placement_strategy(strategy="cascade"),
    )
    moves = pipeline.emit(body, no_raise=False)
    if initialization is not None:
        _insert_initialization_after_fill(moves, initialization, simulation=simulation)
    return body, pipeline.arch_spec, moves


def lower_to_move(
    kernel: ir.Method[[], T], *, code: qec.Steane7 | None = None
) -> ir.Method[[], T]:
    """Compile to hardware MOVE. GeminiSteane7 leaves one logical initialization."""
    _, _, moves = _compile(kernel, code or qec.Steane7(), simulation=False)
    return moves


@dataclass(frozen=True)
class _NativeTask(PhysicalSimulatorTask[T]):
    """Expand the native preparation once, with the requested noise channels."""

    noise_model: LogicalNoiseModelABC

    @cached_property
    def physical_squin_kernel(self) -> ir.Method[[], T]:
        return MoveToSquinLogical(
            self.physical_arch_spec, self.noise_model, add_noise=True
        ).emit(self.physical_move_kernel)

    @cached_property
    def noiseless_physical_squin_kernel(self) -> ir.Method[[], T]:
        return MoveToSquinLogical(
            self.physical_arch_spec, self.noise_model, add_noise=False
        ).emit(self.physical_move_kernel)


@dataclass
class GeminiLogicalSimulator:
    """Route the Steane encoder by default. Pass `code=qec.GeminiSteane7()`
    to use Gemini's native initialization with a logical noise model.
    """

    noise_model: NoiseModelABC = field(default_factory=generate_logical_noise_model)
    backend: AbstractSimulatorBackend = field(default_factory=PPVMSimulatorBackend)
    code: qec.Steane7 = field(default_factory=qec.Steane7)

    def task(self, logical_kernel: ir.Method[[], T]) -> PhysicalSimulatorTask[T]:
        """Compile the supplied logical kernel into a physical simulation task."""
        body, arch, moves = _compile(logical_kernel, self.code, simulation=True)
        post = build_post_processing(body)
        if self.code.native_initialization:
            if not isinstance(self.noise_model, LogicalNoiseModelABC):
                raise TypeError("Native initialization requires a logical noise model")
            return _NativeTask(body, self.noise_model, arch, moves, post, self.backend)
        return PhysicalSimulatorTask(
            body, self.noise_model, arch, moves, post, self.backend
        )
