"""Simulate small, time-independent Pauli Hamiltonians or build SQUIN circuits.

The leftmost character of a Pauli word or basis label refers to q0, the
least significant bit of a PyQrack state index. Coefficients are angular
frequencies and times use the corresponding inverse units (hbar = 1).

>>> from bloqade import evolution
>>> H = evolution.ising_chain(n=4, J=1.0, h=0.5, boundary="open")
>>> plan = evolution.trotter(H, dt=0.1, steps=20, order=2)
>>> kernel = plan.to_squin()
>>> reference = evolution.exact(H, initial="0000", times=[0, 1, 2])
>>> round(float(reference.expectation("ZIIZ")[-1]), 5)
0.41716
"""

from math import isfinite
from typing import Literal
from numbers import Real
from dataclasses import dataclass
from collections.abc import Iterable

import numpy as np
from scipy import sparse
from numpy.typing import NDArray, ArrayLike
from scipy.sparse.linalg import expm_multiply

from ._squin import rzz as rzz, build_kernel

__all__ = [
    "PauliSum",
    "Trajectory",
    "TrotterPlan",
    "exact",
    "ising_chain",
    "rzz",
    "trotter",
]


def _real(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("Expected a finite real number")
    return float(value)


def _check_word(word: str, n: int) -> None:
    if not isinstance(word, str) or len(word) != n or not set(word) <= set("IXYZ"):
        raise ValueError(f"Expected {n} Pauli characters from IXYZ, got {word!r}")


@dataclass(frozen=True)
class PauliSum:
    """Ordered (real coefficient, Pauli word) pairs of equal, positive width."""

    terms: tuple[tuple[float, str], ...]

    def __init__(self, terms: Iterable[tuple[float, str]]):
        pairs = tuple((_real(c), word) for c, word in terms)
        if not pairs or not isinstance(pairs[0][1], str) or not pairs[0][1]:
            raise ValueError("Supply at least one nonempty Pauli word")
        for _, word in pairs:
            _check_word(word, len(pairs[0][1]))
        object.__setattr__(self, "terms", pairs)

    @property
    def n(self) -> int:
        """Number of qubits."""
        return len(self.terms[0][1])


def ising_chain(
    n: int, J: float, h: float, *, boundary: Literal["open"] = "open"
) -> PauliSum:
    """Build J sum Z_i Z_(i+1) + h sum X_i on an open chain, ZZ terms first."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    if boundary != "open":
        raise ValueError("Only open boundaries are supported")
    edges = [(J, "I" * i + "ZZ" + "I" * (n - i - 2)) for i in range(n - 1)]
    sites = [(h, "I" * i + "X" + "I" * (n - i - 1)) for i in range(n)]
    return PauliSum(edges + sites)


@dataclass(frozen=True)
class TrotterPlan:
    """A repeated step in circuit execution order, with rotation angles in radians."""

    hamiltonian: PauliSum
    dt: float
    steps: int
    order: Literal[1, 2]

    def __post_init__(self):
        _real(self.dt)
        if (
            isinstance(self.steps, bool)
            or not isinstance(self.steps, int)
            or self.steps < 0
        ):
            raise ValueError("steps must be a nonnegative integer")
        if type(self.order) is not int or self.order not in (1, 2):
            raise ValueError("order must be 1 or 2")

    @property
    def rotations(self) -> tuple[tuple[float, str], ...]:
        """One step as (angle, word) pairs. Skip zero angles and global phases."""
        forward = tuple(
            (2 * float(self.dt) * c / self.order, word)
            for c, word in self.hamiltonian.terms
            if self.dt and c and word.strip("I")
        )
        if self.order == 1 or not forward:
            return forward
        angle, word = forward[-1]
        half = forward[:-1]
        return half + ((2 * angle, word),) + half[::-1]

    def to_squin(self, *, measure: bool = False):
        """Return a zero-input SQUIN kernel starting in the all-zero state.

        The default returns live qubits for state-vector simulation. Set
        measure=True to return terminal Z measurements in q0-first order.
        """
        return build_kernel(self.hamiltonian.n, self.rotations, self.steps, measure)


def trotter(
    hamiltonian: PauliSum, *, dt: float, steps: int, order: Literal[1, 2] = 1
) -> TrotterPlan:
    """Use input order for first order, or forward and reversed half-steps for second order."""
    return TrotterPlan(hamiltonian, dt, steps, order)


_PAULIS = {
    "I": sparse.csr_matrix([[1, 0], [0, 1]], dtype=complex),
    "X": sparse.csr_matrix([[0, 1], [1, 0]], dtype=complex),
    "Y": sparse.csr_matrix([[0, -1j], [1j, 0]]),
    "Z": sparse.csr_matrix([[1, 0], [0, -1]], dtype=complex),
}


def _operator(word: str):
    matrix = _PAULIS[word[-1]]
    for letter in reversed(word[:-1]):
        matrix = sparse.kron(matrix, _PAULIS[letter], format="csr")
    return matrix


@dataclass(frozen=True)
class Trajectory:
    """One state per requested time. Column j is the amplitude at basis index j."""

    times: NDArray[np.float64]
    states: NDArray[np.complex128]

    def probabilities(self) -> NDArray[np.float64]:
        """Return computational-basis probabilities in the same order as states."""
        return np.abs(self.states) ** 2

    def expectation(self, word: str) -> NDArray[np.float64]:
        """Evaluate a Pauli word on every state without sampling."""
        _check_word(word, int(self.states.shape[1]).bit_length() - 1)
        applied = (_operator(word) @ self.states.T).T
        return np.sum(self.states.conj() * applied, axis=1).real


def exact(
    hamiltonian: PauliSum, *, initial: str | ArrayLike, times: ArrayLike
) -> Trajectory:
    """Evaluate exp(-itH) on a basis label or normalized initial vector with SciPy.

    The calculation uses numerical matrix-exponential action without
    Trotter splitting. Times are absolute and returned in input order.
    For small systems only. Saving m states takes O(m * 2**n) amplitudes
    in addition to sparse operators.
    """
    n = hamiltonian.n
    if isinstance(initial, str):
        if len(initial) != n or not set(initial) <= {"0", "1"}:
            raise ValueError(f"Expected a basis label with {n} bits")
        psi = np.zeros(2**n, dtype=np.complex128)
        psi[int(initial[::-1], 2)] = 1
    else:
        psi = np.asarray(initial, dtype=np.complex128)
        if psi.shape != (2**n,) or not np.isclose(
            np.linalg.norm(psi), 1, atol=1e-8, rtol=0
        ):
            raise ValueError(f"Expected a normalized vector of length {2**n}")
    grid = np.asarray(times)
    if (
        grid.ndim != 1
        or grid.size == 0
        or grid.dtype.kind not in "fiu"
        or not np.isfinite(grid).all()
    ):
        raise ValueError("times must be a nonempty, finite sequence of real times")
    grid = grid.astype(np.float64)
    matrix = sparse.csr_matrix((2**n, 2**n), dtype=complex)
    for coefficient, word in hamiltonian.terms:
        matrix += coefficient * _operator(word)
    generator = -1j * matrix
    if (
        grid.size > 1
        and grid[0] < grid[-1]
        and np.array_equal(grid, np.linspace(grid[0], grid[-1], grid.size))
    ):
        # SciPy chooses the expansion order from the interval length, which
        # can be too short for the initial evolution to a distant start time.
        if grid[0] != 0:
            psi = expm_multiply(grid[0] * generator, psi)
        states = expm_multiply(
            generator, psi, start=0.0, stop=grid[-1] - grid[0], num=len(grid)
        )
    else:
        states = np.stack([expm_multiply(t * generator, psi) for t in grid])
    return Trajectory(grid, states)
