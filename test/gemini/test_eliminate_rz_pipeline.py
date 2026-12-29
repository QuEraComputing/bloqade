"""Check MOVE phase elimination in the logical and physical pipelines."""

import math

import numpy as np
import pytest
from kirin.rewrite.abc import RewriteResult
from bloqade.lanes.utils import constant_float
from bloqade.lanes.passes import ASAPPlacePass
from bloqade.lanes.dialects import move
from bloqade.lanes.transform import LogicalPipeline, PhysicalPipeline
from bloqade.lanes.arch.gemini.logical import get_arch_spec as get_logical_spec
from bloqade.lanes.arch.gemini.physical import get_arch_spec as get_physical_spec
from bloqade.lanes.rewrite.eliminate_local_rz import EliminateLocalRz
from bloqade.lanes.rewrite.remove_postprocessing import RemovePostProcessing

from bloqade import qubit, squin
from bloqade.gemini import (
    GeminiLogicalSimulator,
    logical as gemini_logical,
    physical as gemini_physical,
)
from bloqade.gemini.logical import default_post_processing


def _compile(kernel, **kwargs):
    return LogicalPipeline(
        get_logical_spec(), transversal_rewrite=True, simulation=False, **kwargs
    ).emit(kernel)


def _count(method, kind) -> int:
    return sum(1 for stmt in method.callable_region.walk() if isinstance(stmt, kind))


def test_teleportation_kernel_emits_no_local_rz():
    @gemini_logical.kernel(aggressive_unroll=True)
    def kernel():
        reg = qubit.qalloc(2)
        squin.h(reg[1])
        squin.s(reg[1])
        squin.cx(reg[0], reg[1])
        gemini_logical.terminal_measure(reg)

    assert _count(_compile(kernel), move.LocalRz) == 0


def test_local_r_count_is_unchanged():
    """Rz removal must not drop or duplicate rotation pulses."""

    @gemini_logical.kernel(aggressive_unroll=True)
    def kernel():
        reg = qubit.qalloc(2)
        squin.h(reg[1])
        squin.s(reg[1])
        squin.cx(reg[0], reg[1])
        gemini_logical.terminal_measure(reg)

    assert _count(_compile(kernel), move.LocalR) == 3


def test_unmeasured_fragment_keeps_residual_rz():
    """A later operation can still observe the phase on an unfinished state."""

    @gemini_logical.kernel(aggressive_unroll=True)
    def kernel():
        reg = qubit.qalloc(2)
        squin.h(reg[1])
        squin.s(reg[1])
        squin.cx(reg[0], reg[1])
        default_post_processing(reg)

    stripped = kernel.similar()
    RemovePostProcessing(kernel.dialects, delete_terminal_measure=True)(stripped)

    assert _count(_compile(stripped), move.LocalRz) == 1


def test_equal_frames_still_fuse_after_lowering_to_place():
    """Equal phases let both atoms share a single rotation after placement."""

    @gemini_logical.kernel(aggressive_unroll=True)
    def kernel():
        reg = qubit.qalloc(2)
        squin.s(reg[0])
        squin.s(reg[1])
        squin.sqrt_x(reg[0])
        squin.sqrt_x(reg[1])
        gemini_logical.terminal_measure(reg)

    result = _compile(kernel, place_opt_type=ASAPPlacePass)
    assert _count(result, move.LocalR) + _count(result, move.GlobalR) == 1


def test_terminal_star_rz_is_absorbed_at_z_readout():
    theta = math.pi / 16

    @gemini_logical.kernel(aggressive_unroll=True, verify=False)
    def kernel():
        reg = qubit.qalloc(1)
        gemini_logical.extensions.star_rz(theta, reg[0])
        gemini_logical.terminal_measure(reg)

    out = _compile(kernel)
    assert _count(out, (move.StarRz, move.LocalRz, move.GlobalRz)) == 0


def test_physical_pipeline_absorbs_rz_into_rotation():
    @gemini_physical.kernel(aggressive_unroll=True)
    def kernel():
        reg = qubit.qalloc(1)
        squin.s(reg[0])
        squin.sqrt_x(reg[0])
        squin.measure(reg[0])

    out = PhysicalPipeline(get_physical_spec()).emit(kernel, no_raise=False)
    assert _count(out, (move.LocalRz, move.GlobalRz)) == 0
    (rotation,) = (
        stmt
        for stmt in out.callable_region.walk()
        if isinstance(stmt, (move.LocalR, move.GlobalR))
    )
    # S adds a quarter turn to the frame, shifting the X axis by -1/4.
    assert constant_float(rotation.axis_angle) == pytest.approx(0.75)


# Exercise phase tracking after inlining, unrolling and register indexing.


@squin.kernel
def _phase_then_rotate(q: qubit.Qubit):
    squin.s(q)
    squin.sqrt_x(q)


@gemini_logical.kernel(aggressive_unroll=True)
def _straight_line():
    """The minimal order-sensitive shape: rotate, phase, rotate."""
    q = qubit.qalloc(1)
    squin.sqrt_x(q[0])
    squin.s(q[0])
    squin.sqrt_x(q[0])
    default_post_processing(q)


@gemini_logical.kernel(aggressive_unroll=True)
def _frames_diverge_across_qubits():
    """Two wires carrying different pending phases at the same moment."""
    q = qubit.qalloc(2)
    squin.s(q[0])
    squin.sqrt_x(q[0])
    squin.sqrt_x(q[1])
    squin.s(q[1])
    squin.sqrt_x(q[1])
    default_post_processing(q)


@gemini_logical.kernel(aggressive_unroll=True)
def _through_a_subroutine():
    """Half the sequence arrives by inlining a call rather than written inline."""
    q = qubit.qalloc(1)
    squin.sqrt_x(q[0])
    _phase_then_rotate(q[0])
    default_post_processing(q)


@gemini_logical.kernel(aggressive_unroll=True)
def _through_a_loop():
    """The block is produced by unrolling, and indexes the register per turn."""
    q = qubit.qalloc(2)
    for i in range(2):
        squin.sqrt_x(q[i])
        squin.s(q[i])
        squin.sqrt_x(q[i])
    default_post_processing(q)


@gemini_logical.kernel(aggressive_unroll=True)
def _entangled():
    """The motivating kernel: h/s/cx, whose Rz this pass exists to remove."""
    q = qubit.qalloc(2)
    squin.h(q[1])
    squin.s(q[1])
    squin.cx(q[0], q[1])
    default_post_processing(q)


@pytest.mark.parametrize(
    "kernel",
    [
        _straight_line,
        _frames_diverge_across_qubits,
        _through_a_subroutine,
        _through_a_loop,
        _entangled,
    ],
    ids=[
        "straight_line",
        "frames_diverge_across_qubits",
        "through_a_subroutine",
        "through_a_loop",
        "entangled",
    ],
)
def test_eliminating_rz_does_not_change_what_is_measured(kernel, monkeypatch):
    on = GeminiLogicalSimulator().task(kernel).noiseless_tsim_circuit.stim_circuit
    with_rule = on.compile_sampler(seed=1234).sample(shots=4000)

    monkeypatch.setattr(
        EliminateLocalRz, "unsafe_run", lambda self, mt: RewriteResult()
    )
    off = GeminiLogicalSimulator().task(kernel).noiseless_tsim_circuit.stim_circuit
    without_rule = off.compile_sampler(seed=1234).sample(shots=4000)

    # Make sure disabling the pass changed the circuit we sampled.
    assert str(on) != str(off), "monkeypatch did not take effect"

    assert np.array_equal(with_rule, without_rule)
