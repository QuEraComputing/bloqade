# Custom QEC on the Gemini physical interface

Use `bloqade.gemini.physical.qec` to run an experimental code that encodes
one logical qubit per block. Write the experiment in ordinary SQuIN, ending
with a broadcast measurement of all logical qubits. Pass the circuit to
`LowerToPhysical(code).emit` and run the result on the physical simulator.

A `Microarchitecture` subclass declares a table of initial atom locations
on Gemini. Each logical allocation takes the next row. The base allocator
pins the atoms at those sites and calls the code's `initialize` kernel to
prepare logical zero. Gate kernels receive the physical registers and their
corresponding rows, in logical operand order. The location of each atom in
the table stays fixed when the physical compiler routes a gate.

The [Microarchitecture docstring](../../src/bloqade/gemini/physical/qec/microarchitecture.py)
specifies the arguments and results of each kernel.
The [Steane7 subclass](../../src/bloqade/gemini/physical/qec/steane.py) implements
transversal gates and inherits the base implementation of controlled X.

The default readout returns detector parities and one logical Z observable
per block. A custom readout takes the physical registers in measurement order.
Use `qec.terminal_measure` to collect their bits in one measurement.

The [Bell coincidence example](../../demo/demo_custom_qec.py) compares the
[Gemini logical interface](gemini-logical.md), a hand-written physical
circuit, and a custom-code circuit. It measures the joint logical Z parity
and uses each circuit's detector error model to decode its noisy shots.
