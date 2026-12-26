from __future__ import annotations

import warnings
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    TypeVar,
)
from functools import cached_property
from dataclasses import field, dataclass

from kirin import ir
from bloqade.lanes.transform import MoveToSquinLogical
from bloqade.lanes.noise_model import generate_logical_noise_model
from bloqade.lanes.dialects.steane713.extensions.stmts import StarRz

from bloqade.simulation.backends import (
    PPVMSimulatorBackend,
    TsimSimulatorBackend,
    AbstractSimulatorBackend,
)
from bloqade.gemini._task_runtime import (
    Result as Result,
    DetectorResult as DetectorResult,
    _SimulatorTaskBase,
)

if TYPE_CHECKING:
    from bloqade.lanes.analysis import atom
    from bloqade.lanes.arch.spec import ArchSpec
    from bloqade.lanes.rewrite.move2squin.noise import LogicalNoiseModelABC

RetType = TypeVar("RetType")


def _default_noise_model() -> LogicalNoiseModelABC:

    return generate_logical_noise_model()


@dataclass(frozen=True)
class GeminiLogicalSimulatorTask(_SimulatorTaskBase[RetType], Generic[RetType]):
    """A compiled simulation task for the Gemini logical simulator.

    Created by :meth:`GeminiLogicalSimulator.task`. The squin-to-move compilation
    and post-processing extraction are performed eagerly at construction time.
    Simulation artifacts (physical squin kernel, stim circuits, samplers, detector
    error model) are computed lazily on first access since they depend on the
    noise model.
    """

    logical_squin_kernel: ir.Method[[], RetType]
    """The input logical squin kernel to be executed on the Gemini architecture."""
    noise_model: LogicalNoiseModelABC
    """The noise model to be inserted into the physical squin kernel."""
    physical_arch_spec: ArchSpec = field(repr=False)
    """The physical architecture specification."""
    physical_move_kernel: ir.Method[[], RetType] = field(repr=False)
    """The physical move kernel that executes the logical squin kernel on the physical architecture."""
    _post_processing: atom.PostProcessing[RetType] = field(repr=False)
    """The post-processing object for extracting detectors, observables, and return values."""
    _simulator_backend: AbstractSimulatorBackend = field(
        default_factory=TsimSimulatorBackend
    )

    @cached_property
    def logical_arch_spec(self) -> ArchSpec:
        """The architecture used to compile the logical move kernel."""
        from bloqade.lanes.arch.gemini.logical import get_arch_spec

        return get_arch_spec()

    @cached_property
    def logical_move_kernel(self) -> ir.Method[[], RetType]:
        """The move program before transversal expansion to physical atoms."""
        from bloqade.lanes.transform import LogicalPipeline

        return LogicalPipeline(arch_spec=self.logical_arch_spec).emit(
            self.logical_squin_kernel
        )

    def visualize_logical(
        self,
        animated: bool = False,
        interactive: bool = True,
        arch_vis: bool = False,
        to_mp4: str | None = None,
    ) -> None:
        """Visualize the logical move program using the built-in debugger.

        The logical move program is compiled lazily on first use and cached.
        Unlike :meth:`visualize`, this view uses the logical architecture and
        shows logical qubits before transversal expansion to physical atoms.

        Args:
            animated: Use the animated Matplotlib debugger.
            interactive: Enable interactive debugger controls.
            arch_vis: Use the interactive Plotly architecture debugger.
            to_mp4: MP4 output path. When set, export instead of displaying
                the debugger. Existing files are not overwritten.
        """
        self._visualize_move_kernel(
            self.logical_move_kernel,
            self.logical_arch_spec,
            animated=animated,
            interactive=interactive,
            arch_vis=arch_vis,
            to_mp4=to_mp4,
        )

    @cached_property
    def physical_squin_kernel(self) -> ir.Method[[], RetType]:
        """The physical squin kernel with noise channels."""

        return MoveToSquinLogical(
            arch_spec=self.physical_arch_spec,
            noise_model=self.noise_model,
            add_noise=True,
        ).emit(self.physical_move_kernel)

    @cached_property
    def noiseless_physical_squin_kernel(self) -> ir.Method[[], RetType]:
        """The physical squin kernel without noise channels."""

        return MoveToSquinLogical(
            arch_spec=self.physical_arch_spec,
            noise_model=self.noise_model,
            add_noise=False,
        ).emit(self.physical_move_kernel)

    @property
    def _loss_replace_vals(self) -> tuple[Any, Any]:
        """Replaces `loss` values (None) with `loss_replace` (True)."""
        return (True, None)

    @property
    def _initialize_kernel(self) -> ir.Method | None:
        # The debuggers move the controls of each CZ. The noisy kernel names
        # the movers first in every CZ; the clean one only pairs the qubits.
        _, noisy = self.noise_model.get_logical_initialize()
        return noisy


@dataclass
class GeminiLogicalSimulator:
    """This is the primary entry point for compiling and simulating logical quantum
    circuits on the Gemini architecture. Use :meth:`task` to compile a kernel into
    a reusable :class:`GeminiLogicalSimulatorTask`.

    CUDA-Q users must convert kernels and add any desired detector/observable
    annotations externally.
    """

    noise_model: LogicalNoiseModelABC = field(default_factory=_default_noise_model)
    """The noise model used for simulation. Defaults to :func:`generate_logical_noise_model`."""
    backend: AbstractSimulatorBackend = field(default_factory=PPVMSimulatorBackend)
    """Sampling backend for created tasks; defaults to PPVM."""

    def task(
        self,
        logical_kernel: ir.Method[[], RetType],
    ) -> GeminiLogicalSimulatorTask[RetType]:
        """Create a simulation task for the given kernel.

        Eagerly compiles the kernel through squin-to-move and extracts post-processing.
        Kernels are expected to be SQuIN kernels (for example, CUDA-Q kernels are expected
        to be first converted to SQuIN).

        CUDA-Q conversion and any desired detector/observable annotations must be
        completed externally.

        Args:
            logical_kernel (ir.Method[[], RetType]): The logical
                squin kernel to compile and run.

        Returns:
            GeminiLogicalSimulatorTask[RetType]: The compiled simulation task.
        """
        if not isinstance(logical_kernel, ir.Method):
            raise TypeError("GeminiLogicalSimulator.task() requires a Squin ir.Method")

        from bloqade.gemini.compile import compile_task

        (
            logical_squin_kernel,
            physical_arch_spec,
            physical_move_kernel,
            post_processing,
        ) = compile_task(logical_kernel)
        if any(
            isinstance(stmt, StarRz)
            for stmt in logical_squin_kernel.callable_region.walk()
        ):
            warnings.warn(
                "star_rz applies physical rotations that can take the state out of "
                "the Steane code space. The simulator does not insert recovery or "
                "postselect shots. Use the checks required by your protocol. "
                "Terminal checks alone may miss errors between rotations.",
                UserWarning,
                stacklevel=2,
            )

        return GeminiLogicalSimulatorTask(
            logical_squin_kernel,
            self.noise_model,
            physical_arch_spec,
            physical_move_kernel,
            post_processing,
            self.backend,
        )
