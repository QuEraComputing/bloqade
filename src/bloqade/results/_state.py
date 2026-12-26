"""Exact probabilities and Pauli expectations for precomputed quantum states."""

import numpy as np
from numpy.typing import NDArray, ArrayLike


class State:
    """Copy a normalized state in PyQrack order, with q0 in the low bit.

    The first character of an outcome or Pauli label refers to q0. Accept
    small normalization errors from single-precision simulators.
    """

    def __init__(
        self,
        *,
        state_vector: ArrayLike | None = None,
        density_matrix: ArrayLike | None = None,
    ):
        if (state_vector is None) == (density_matrix is None):
            raise ValueError("Provide exactly one of state_vector or density_matrix.")

        data = np.array(
            state_vector if state_vector is not None else density_matrix,
            dtype=complex,
            copy=True,
        )
        if state_vector is not None:
            if data.ndim != 1:
                raise ValueError("state_vector must be one-dimensional.")
        elif data.ndim != 2 or data.shape[0] != data.shape[1]:
            raise ValueError("density_matrix must be square.")

        size = data.shape[0]
        if size < 2 or size & (size - 1):
            raise ValueError("State dimension must be a power of two of at least 2.")
        if not np.isfinite(data).all():
            raise ValueError("State entries must be finite.")

        if data.ndim == 1:
            weight = np.vdot(data, data).real
            if not np.isclose(weight, 1, rtol=1e-6):
                raise ValueError("state_vector must have unit norm.")
            data /= np.sqrt(weight)
        else:
            if not np.allclose(data, data.conj().T, rtol=0, atol=1e-8):
                raise ValueError("density_matrix must be Hermitian.")
            trace = np.trace(data).real
            if not np.isclose(trace, 1, rtol=1e-6):
                raise ValueError("density_matrix must have unit trace.")
            if (
                np.any(np.real(np.diag(data)) < 0)
                or np.linalg.eigvalsh(data)[0] < -1e-8
            ):
                raise ValueError("density_matrix must be positive semidefinite.")
            data /= trace

        self.width = size.bit_length() - 1
        self.source = "State vector" if data.ndim == 1 else "Density matrix"
        self._data = data

    def density_matrix(self) -> NDArray[np.complex128]:
        """Materialize the state in its original basis order."""
        if self._data.ndim == 1:
            return np.outer(self._data, self._data.conj())
        return self._data.copy()

    def outcome_weights(self, basis: str | None) -> NDArray[np.float64]:
        """Return Z probabilities indexed by the displayed bitstring (q0 first)."""
        if basis is not None and basis != "Z" * self.width:
            raise ValueError("State probabilities use the computational basis.")
        data = self._data
        probs = np.abs(data) ** 2 if data.ndim == 1 else data.diagonal().real
        # Reverse the qubit axes once, without building strings for every index.
        return probs.reshape((2,) * self.width).T.reshape(-1)

    def probabilities(self, basis: str | None = None) -> dict[str, float]:
        """Return nonzero computational-basis probabilities in qubit order."""
        return {
            f"{i:0{self.width}b}": float(p)
            for i, p in enumerate(self.outcome_weights(basis))
            if p > 0
        }

    def expectation(self, pauli: str) -> float:
        """Evaluate a validated Pauli string without constructing a dense operator."""
        data = self._data
        indices = np.arange(data.shape[0])
        targets = indices.copy()
        phases = np.ones(len(indices), dtype=complex)
        # P|i> = phase[i] |target[i]>. Y acts as iXZ.
        for q, axis in enumerate(pauli):
            if axis in "XY":
                targets ^= 1 << q
            if axis in "ZY":
                phases *= 1 - 2 * ((indices >> q) & 1)
            if axis == "Y":
                phases *= 1j

        if data.ndim == 1:
            return float(np.vdot(data[targets], phases * data).real)
        return float(np.dot(phases, data[indices, targets]).real)
