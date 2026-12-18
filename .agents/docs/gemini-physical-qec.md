# Custom QEC on the Gemini physical interface

Use `bloqade.gemini.physical.qec` to run an experimental code that encodes
one logical qubit per block. Write the experiment in ordinary SQuIN, ending
with a broadcast measurement of all logical qubits. Pass the circuit to
`LowerToPhysical(code).emit` and run the result on the physical simulator.

A `Microarchitecture` subclass declares a table of initial atom locations
on Gemini. The rewrite pins each block to the next row. Codes can prepare
logical zero per block with `initialize`, or prepare the full register with
`initialize_broadcast` and one set of initial rotations per block.

Gates act on one or two registers. Gates that act on whole registers can
run on several blocks together. For example, `q[0]`
is the first atom in the block's row even when different rows use different
sites. The physical compiler routes the atoms for later gates.

A gate can allocate ancillas with `physical.qalloc` and return the register.
The compiler chooses their sites. The lowerer keeps each invocation's
register separate until terminal measurement.

The [Microarchitecture docstring](../../src/bloqade/gemini/physical/qec/microarchitecture.py)
specifies the arguments and results of each kernel.
The [Steane7 subclass](../../src/bloqade/gemini/physical/qec/steane.py) implements
the Clifford gates transversally, including the Steane sign conventions
for S, sqrt(X) and CY. `GeminiSteane7` inherits these gates, the reference
encoder and the readout. It selects native initialization when
[logical2](gemini-logical.md#compare-the-two-local-compilers) generates MOVE.
Standalone SQuIN from `LowerToPhysical.emit` always includes the encoder.
The [FlaggedSteane7 subclass](../../src/bloqade/gemini/physical/qec/flagged_steane.py)
replaces S with a nontransversal gate using two verified cat states
and two rounds of Z-syndrome extraction. Its `s_detectors` checks the
ancillas for one call. The data checks come from `Steane7`.
The [Shor9 subclass](../../src/bloqade/gemini/physical/qec/shor.py) encodes each
qubit in three triples, with transversal CX and a logical Z readout from
the parity of the three row leaders.
The [FourQubit subclass](../../src/bloqade/gemini/physical/qec/four_qubit.py)
uses a fresh flag for each logical S and provides a logical Y readout.
The [FiveQubit subclass](../../src/bloqade/gemini/physical/qec/five_qubit.py)
uses fresh syndrome and flag atoms inside a pieceable CNOT. Its
`decoded_readout` supplies the outgoing syndrome for `five_qubit.correct_cnot`.

`FourQubit`, `FiveQubit` and `FlaggedSteane7` enable gate ancillas by default.
Pass `use_ancillas=False` to their constructors to run the same data gates
without the intermediate checks, gate detectors or associated fault protection.
Data readout is unchanged.

Use `qec.dumps(code)` to save a code's layout, kernels and readouts in a
versioned JSON document. `qec.loads(document)` restores a microarchitecture
for `LowerToPhysical`, including codes defined locally in an experiment.
`qec.dumps` rejects codes that use native qlue initialization, including
`GeminiSteane7`. Use `Steane7` to save the routed encoder.
The [serialization module](../../src/bloqade/gemini/physical/qec/serialization.py)
describes the format and dialect requirements.

The [local hackathon app](../../hackathon/README.md) checks trusted snapshots
against logical circuits, simulates noisy shots and displays the compiled
gadgets. Its own Python project uses the enclosing Bloqade checkout.

Add a code to the parameter list in the
[shared verification test](../../test/gemini/test_microarchitectures.py) to compare
its noiseless logical readout with direct simulation. The check always tests
logical zero and runs the other kernels when the code has the required gates
and blocks. Add further checks as functions taking a microarchitecture.

## Terminal readout

The physical interface measures all data and ancillas in one terminal
broadcast. Choose the `readout=` argument of `LowerToPhysical.emit` according
to the experiment.

| Experiment | Argument to `emit` |
|---|---|
| Logical Z with the code's standard checks | Omit `readout` |
| Alternative data measurement with automatic gate detectors | `readout=qec.Readout(...)` |
| Joint observables, custom decoding or checks across invocations | `readout=custom_kernel` |
| Raw physical measurements grouped by logical block | `readout=qec.terminal_measure` |

The default readout and `qec.Readout` separate two responsibilities.

- The data readout defines the basis, data checks and logical observable of each block.
- Each gate defines how to interpret its own ancillas through a companion
  kernel such as `s_detectors` or `cx_detectors`.

The lowerer matches each invocation to its detector kernel. The data
readout can therefore work with any sequence of supported gates. A custom
physical readout kernel takes responsibility for all measurement and
post-processing, including ancilla detectors.

### Alternative logical measurement bases

A code may expose reusable readouts with names such as `read_x` and
`read_y`. These attributes are optional. Pass them explicitly to `emit`.
For example, the four-qubit code provides a logical Y readout.

```python
from bloqade.gemini.physical import qec

code = qec.FourQubit()
lower = qec.LowerToPhysical(code)

measure_z = lower.emit(circuit)
measure_y = lower.emit(circuit, readout=code.read_y)
raw = lower.emit(circuit, readout=qec.terminal_measure)
```

See the [`Microarchitecture` and `Readout` docstrings](../../src/bloqade/gemini/physical/qec/microarchitecture.py)
for the kernel contracts and measurement order.

The [Bell coincidence example](../../docs/digital/examples/gemini_physical/steane_bell_pair.py) compares the
[Gemini logical interface](gemini-logical.md), a hand-written physical
circuit, and a custom-code circuit. It measures the joint logical Z parity
and uses each circuit's detector error model to decode its noisy shots.
