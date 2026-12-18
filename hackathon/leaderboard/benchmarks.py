"""Measure MOVE depth and postselected logical errors with Gemini's noise model."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checks import CheckedTasks

COMMON = ("Logical zero", "Logical X", "Two-block Pauli")
SHOTS = 4096


def run(tasks: CheckedTasks) -> list[dict]:
    """Sample the compiled circuits returned by checks.verify.

    Count parallel MOVE instructions, including state preparation. Discard
    shots with any nonzero detector. An error is an accepted shot with a bit
    string outside the ideal logical outcomes. Bell shots must have equal bits.
    """
    results = []
    for name, (task, expected) in tasks.items():
        noisy = task.run(shots=SHOTS, with_noise=True)
        accepted = [
            tuple(bits)
            for flags, bits in zip(noisy.detectors, noisy.observables, strict=True)
            if not any(flags)
        ]
        results.append(
            dict(
                name=name,
                common=name in COMMON,
                moves=task.move_depth,
                shots=SHOTS,
                accepted=len(accepted),
                errors=sum(bits not in expected for bits in accepted),
            )
        )
    return results
