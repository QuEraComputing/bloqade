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

A gate can allocate ancillas with `physical.qalloc` and return the register.
The compiler chooses their sites. The lowerer pairs each returned register
with the corresponding gate detector kernel, such as `s_detectors`. Each
invocation gets its own measurement row, including calls in a broadcast.

The [Microarchitecture docstring](../../src/bloqade/gemini/physical/qec/microarchitecture.py)
specifies the arguments and results of each kernel.
The [Steane7 subclass](../../src/bloqade/gemini/physical/qec/steane.py) implements
transversal H and CZ and defines controlled X with
`cx = cx_from_cz_h(cz, h)` from `qec.helpers`.
The [FlaggedSteane7 subclass](../../src/bloqade/gemini/physical/qec/flagged_steane.py)
keeps those gates and adds a nontransversal S with two verified cat states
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

Add a code to the parameter list in the
[shared verification test](../../test/gemini/test_microarchitectures.py) to compare
its noiseless logical readout with direct simulation. The check always tests
logical zero and runs the other kernels when the code has the required gates
and blocks. Add further checks as functions taking a microarchitecture.

The default readout returns detector parities and one logical Z observable
per block. Use `qec.Readout` to change the data basis or checks while keeping
gate detectors. For raw results or checks across invocations, pass a custom
kernel that calls `qec.terminal_measure` on the blocks in measurement order.

The [Bell coincidence example](../../docs/digital/examples/gemini_physical/steane_bell_pair.py) compares the
[Gemini logical interface](gemini-logical.md), a hand-written physical
circuit, and a custom-code circuit. It measures the joint logical Z parity
and uses each circuit's detector error model to decode its noisy shots.
