"""Analyze existing Bloqade results without running a circuit."""

from __future__ import annotations

from math import sqrt
from typing import TYPE_CHECKING, Any, Protocol
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray, ArrayLike

from ._state import State
from ._measurements import Measurements

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from bloqade.analysis.tomography import TomographyResult

__all__ = ["Analysis"]


class _MeasuredResult(Protocol):
    @property
    def measurements(self) -> ArrayLike | None: ...


def _read(result: _MeasuredResult) -> ArrayLike:
    try:
        rows = result.measurements
    except AttributeError as exc:
        raise TypeError(
            "Pass raw data by keyword, e.g. Analysis(samples=rows)."
        ) from exc
    if rows is None:
        raise ValueError("This result contains no raw measurements.")
    return rows


class Analysis:
    """Analyze one state or one or more sets of binary measurements.

    Supply exactly one input. A positional SDK simulator result supplies raw
    measurement columns, independent of decoded observables and kernel returns.
    For several experiments, map each measurement basis to a result or a
    (shots, bits) array. For hardware data, select a single subtask with
    `Analysis(samples=hardware_result.measurements[i])`. Raw loss markers
    must be handled before analysis. If the simulator already mapped loss
    to a bit, it cannot be distinguished from that outcome here.

    Raw inputs:
        samples: Binary rows in shot order. Resolve losses before analysis.
        counts: Bitstrings or tuples of bits mapped to integer frequencies.
        probabilities: Normalized outcome weights, e.g. PyQrack batch_run
            on a kernel returning measured bits in qubit order.
        state_vector: Normalized amplitudes with q0 in the least significant
            bit of the array index, as returned by PyQrack.
        density_matrix: Positive, unit-trace matrix in the same index order.
            PyQrack puts the first qubit supplied to reduced_density_matrix
            in the most significant bit. For example, supply
            `sim.reduced_density_matrix([q[1], q[0]])` to match the two-qubit
            state vector for q0, q1.

    The first character in every output and Pauli string refers to the first
    measurement column (q0 for states). Arrange columns consistently before
    combining experiments. The default readout basis is Z on every column.
    Set basis explicitly for known X or Y readout rotations. The state inputs
    describe the supplied state, including any measurement collapse.

    Examples:
        >>> data = Analysis(counts={"00": 5, "11": 5})
        >>> data.expectation("ZZ")
        1.0
        >>> Analysis(state_vector=[0, 1, 0, 0]).probabilities()
        {'10': 1.0}
        >>> runs = Analysis({"XX": [[0, 1]], "ZZ": [[1, 1]]})
        >>> runs.expectation("XX")
        -1.0
    """

    def __init__(
        self,
        result: (
            _MeasuredResult | Mapping[str, _MeasuredResult | ArrayLike] | None
        ) = None,
        *,
        samples: ArrayLike | None = None,
        counts: Mapping[Any, int] | None = None,
        probabilities: Mapping[Any, float] | None = None,
        state_vector: ArrayLike | None = None,
        density_matrix: ArrayLike | None = None,
        basis: str | None = None,
    ):
        inputs = (result, samples, counts, probabilities, state_vector, density_matrix)
        if sum(item is not None for item in inputs) != 1:
            raise ValueError("Provide exactly one result or raw data input.")
        self._runs: dict[str, Measurements] = {}
        self._state = None
        if state_vector is not None or density_matrix is not None:
            if basis is not None:
                raise ValueError("basis labels apply only to measurements.")
            self._state = State(
                state_vector=state_vector, density_matrix=density_matrix
            )
            self._width = self._state.width
            return

        if isinstance(result, Mapping):
            if basis is not None or not result:
                raise ValueError(
                    "Supply a nonempty basis mapping without a separate basis."
                )
            for label, run in result.items():
                rows = getattr(run, "measurements", run)
                if rows is None:
                    raise ValueError(f"No raw measurements for {label}.")
                self._runs[label] = Measurements.from_samples(rows)
        else:
            if counts is not None:
                data = Measurements.from_histogram(counts, counts=True)
            elif probabilities is not None:
                data = Measurements.from_histogram(probabilities, counts=False)
            elif result is not None:
                data = Measurements.from_samples(_read(result))
            else:
                assert samples is not None
                data = Measurements.from_samples(samples)
            self._runs[basis if basis is not None else "Z" * data.width] = data

        self._width = next(iter(self._runs.values())).width
        for name, run in self._runs.items():
            if run.width != self.num_qubits:
                raise ValueError(
                    "Every experiment must have the same number of columns."
                )
            if (
                not isinstance(name, str)
                or len(name) != run.width
                or not set(name) <= set("XYZ")
            ):
                raise ValueError("Specify one X, Y or Z basis letter per column.")

    @property
    def num_qubits(self) -> int:
        """Number of state qubits or measured columns in each experiment."""
        return self._width

    @property
    def measurement_bases(self) -> tuple[str, ...]:
        """Available measurement settings. Empty for a simulated state."""
        return tuple(self._runs)

    def _select(self, basis: str | None, pauli: str | None = None) -> Measurements:
        if self._state is not None:
            raise ValueError("This state contains no recorded measurements.")
        matches = [
            key
            for key in self._runs
            if (basis is None or key == basis)
            and (pauli is None or all(p == "I" or p == b for p, b in zip(pauli, key)))
        ]
        if len(matches) > 1:
            raise ValueError(f"Select a basis explicitly with basis= from {matches}.")
        if not matches:
            if pauli is not None:
                raise ValueError(
                    f"Cannot estimate {pauli} from the selected data. "
                    f"Provide measurements in the {pauli.replace('I','Z')} basis."
                )
            raise ValueError(
                f"Unknown basis {basis!r}. Choose from {self.measurement_bases}."
            )
        return self._runs[matches[0]]

    def samples(self, *, basis: str | None = None) -> NDArray[np.uint8]:
        """Copy the original binary rows, preserving shot order."""
        samples = self._select(basis).samples
        if samples is None:
            raise ValueError("Original samples are unavailable from aggregate data.")
        return samples.copy()

    def counts(self, *, basis: str | None = None) -> dict[str, int]:
        """Return recorded counts without inferring a shot count from probabilities."""
        counts = self._select(basis).counts
        if counts is None:
            raise ValueError("Counts require samples or integer frequencies.")
        return counts.copy()

    def probabilities(self, *, basis: str | None = None) -> dict[str, float]:
        """Return nonzero probabilities in column order, or Z probabilities for a state."""
        if self._state is not None:
            if basis is not None:
                raise ValueError("State probabilities use the computational basis.")
            return self._state.probabilities()
        return self._select(basis).probabilities.copy()

    def expectation(self, pauli: str, *, basis: str | None = None) -> float:
        """Evaluate an I/X/Y/Z string on the state or a compatible measurement set.

        Identity factors accept any measurement axis. Select basis explicitly
        if several experiments match. This method never runs a circuit.
        """
        if (
            not isinstance(pauli, str)
            or len(pauli) != self.num_qubits
            or not set(pauli) <= set("IXYZ")
        ):
            raise ValueError(f"Expected {self.num_qubits} Pauli letters from IXYZ.")
        if self._state is not None:
            if basis is not None:
                raise ValueError("basis labels apply only to measurements.")
            return self._state.expectation(pauli)
        return self._select(basis, pauli).expectation(pauli)

    def variance(self, pauli: str, *, basis: str | None = None) -> float:
        """Variance of Pauli outcomes under this distribution, not of the mean."""
        mean = self.expectation(pauli, basis=basis)
        return max(0.0, 1.0 - mean**2)

    def standard_error(self, pauli: str, *, basis: str | None = None) -> float:
        """Estimate the standard error of the Pauli mean from independent shots.

        Uses the sample variance with Bessel's correction. At least two
        recorded shots are required.
        """
        if self._state is not None:
            raise ValueError("A simulated state has no recorded shots.")
        variance = self.variance(pauli, basis=basis)
        counts = self._select(basis, pauli).counts
        if counts is None or (shots := sum(counts.values())) < 2:
            raise ValueError("Standard error requires at least two recorded shots.")
        return sqrt(variance / (shots - 1))

    def tomography(self) -> TomographyResult:
        """Reconstruct a single qubit from separate X, Y and Z sample arrays."""
        from bloqade.analysis.tomography import TomographyResult

        if set(self._runs) != {"X", "Y", "Z"}:
            raise ValueError("Single-qubit tomography requires X, Y and Z samples.")
        return TomographyResult({b: self.samples(basis=b)[:, 0] for b in self._runs})

    def plot_histogram(
        self, *, basis: str | None = None, ax: Axes | None = None
    ) -> Axes:
        """Plot nonzero probabilities and return the axes. Requires Matplotlib."""
        probabilities = self.probabilities(basis=basis)
        if ax is None:
            import matplotlib.pyplot as plt

            _, ax = plt.subplots()
        labels = sorted(probabilities)
        ax.bar(labels, [probabilities[key] for key in labels])
        ax.set_xlabel("Outcome")
        ax.set_ylabel("Probability")
        return ax
