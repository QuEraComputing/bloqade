"""Read binary outcomes without assuming a dense table of 2**n counts."""

from math import fsum, isclose, isfinite
from typing import Any
from numbers import Real, Integral
from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray


def _label(outcome: object) -> str:
    if isinstance(outcome, str):
        if outcome and set(outcome) <= {"0", "1"}:
            return outcome
    else:
        bits = outcome if isinstance(outcome, tuple) else (outcome,)
        if bits and all(
            isinstance(b, (Integral, np.bool_)) and b in (0, 1) for b in bits
        ):
            return "".join("1" if b else "0" for b in bits)
    raise ValueError("Expected binary outcomes. Handle lost atoms before analysis.")


@dataclass
class Measurements:
    probabilities: dict[str, float]
    counts: dict[str, int] | None = None
    samples: NDArray[np.uint8] | None = None

    @property
    def width(self) -> int:
        return len(next(iter(self.probabilities)))

    @classmethod
    def from_histogram(
        cls, data: Mapping[Any, float], *, counts: bool
    ) -> "Measurements":
        if not isinstance(data, Mapping) or not data:
            raise ValueError("Expected a nonempty outcome mapping.")
        weights = {}
        for key, value in data.items():
            label = _label(key)
            if label in weights:
                raise ValueError(f"Duplicate outcome {label}.")
            if counts:
                if (
                    not isinstance(value, Integral)
                    or isinstance(value, bool)
                    or value < 0
                ):
                    raise ValueError("Counts must be nonnegative integers.")
                weights[label] = int(value)
            else:
                if not isinstance(value, Real) or not isfinite(value) or value < 0:
                    raise ValueError("Probabilities must be finite and nonnegative.")
                weights[label] = float(value)
        if len(set(map(len, weights))) != 1:
            raise ValueError("All outcomes must have the same width.")
        if counts:
            total = sum(weights.values())
            if total == 0:
                raise ValueError("At least one shot is required.")
            return cls({k: v / total for k, v in weights.items() if v}, weights)
        total = fsum(weights.values())
        if not isclose(total, 1.0, rel_tol=1e-6):
            raise ValueError("Probabilities must sum to one.")
        return cls({k: v / total for k, v in weights.items() if v})

    @classmethod
    def from_samples(cls, samples: object) -> "Measurements":
        rows = np.asarray(samples)
        if rows.ndim != 2 or not rows.size:
            raise ValueError(
                "Expected a nonempty (shots, bits) array. Select a single experiment."
            )
        if rows.dtype.kind not in "biufO" or not np.all((rows == 0) | (rows == 1)):
            raise ValueError(
                "Expected binary samples. Handle lost atoms before analysis."
            )
        rows = rows.astype(np.uint8, copy=True)
        outcomes, frequencies = np.unique(rows, axis=0, return_counts=True)
        counts = {
            "".join(map(str, bits)): int(n) for bits, n in zip(outcomes, frequencies)
        }
        return cls({k: v / len(rows) for k, v in counts.items()}, counts, rows)

    def expectation(self, pauli: str) -> float:
        positions = [i for i, axis in enumerate(pauli) if axis != "I"]
        return fsum(
            -weight if sum(bits[i] == "1" for i in positions) % 2 else weight
            for bits, weight in self.probabilities.items()
        )
