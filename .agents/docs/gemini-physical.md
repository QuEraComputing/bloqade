# Physical kernels

Use `bloqade.gemini.physical.kernel` when your program specifies the gates on
individual physical qubits. For example, `physical.h` applies a Hadamard to one
physical qubit. The kernel can also specify where qubits are placed and moved.

For readout, use `physical.broadcast.measure` on the full register at the end of
the circuit. Each measurement corresponds to a physical qubit.
