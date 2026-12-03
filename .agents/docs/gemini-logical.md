# Logical kernels

Use `bloqade.gemini.logical.kernel` to express an algorithm in terms of encoded
qubits. For example, `logical.h` applies a Hadamard to a whole Steane block.
The compiler translates the logical gate into operations on the physical qubits.

For readout, see `logical.terminal_measure`. It groups the physical measurements
by logical qubit. See `logical.default_post_processing` for how those measurements
define detectors and logical observables.
