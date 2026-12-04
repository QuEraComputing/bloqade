# Custom QEC on the Gemini physical interface

Use `bloqade.gemini.physical.qec` to run an experimental code that encodes
one logical qubit per block. Write the experiment in ordinary SQuIN, ending
with a broadcast measurement of all logical qubits. Pass the circuit to
`LowerToPhysical(code).emit` and run the result on the physical simulator.

A `Microarchitecture` subclass declares a table of initial atom locations
on Gemini. The rewrite pins each new block to the next row and passes that
ordered register of atoms to the code's `initialize` kernel to prepare
logical zero. Gates act on one or two such registers. For example, `q[0]`
is the first atom in the block's row even when different rows use different
sites. The physical compiler routes the atoms for later gates.

The [Microarchitecture docstring](../../src/bloqade/gemini/physical/qec/microarchitecture.py)
specifies the arguments and results of each kernel.
The [Steane7 subclass](../../src/bloqade/gemini/physical/qec/steane.py) implements
transversal H and CZ and defines controlled X with
`cx = cx_from_cz_h(cz, h)` from `qec.helpers`.

Use `qec.dumps(code)` to save a code's layout and kernels in a versioned JSON
document. `qec.loads(document)` restores a microarchitecture for
`LowerToPhysical`, including codes defined locally in an experiment.
The [serialization module](../../src/bloqade/gemini/physical/qec/serialization.py)
describes the format and dialect requirements.

The default readout returns detector parities and one logical Z observable
per block. A custom readout takes the physical registers in measurement order.
Use `qec.terminal_measure` to collect their bits in one measurement.

The [Bell coincidence example](../../docs/digital/examples/gemini_physical/steane_bell_pair.py) compares the
[Gemini logical interface](gemini-logical.md), a hand-written physical
circuit, and a custom-code circuit. It measures the joint logical Z parity
and uses each circuit's detector error model to decode its noisy shots.
