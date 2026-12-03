# Custom QEC on the Gemini physical interface

Use `bloqade.gemini.physical.qec` to run an experimental code that encodes
one logical qubit per block. Write the experiment in ordinary SQuIN. Each
logical allocation creates one block, and the final broadcast measurement
sets the order of the blocks in the result.

```python
from bloqade import squin
from bloqade.gemini import physical
from bloqade.gemini.physical import qec

@squin.kernel
def flip():
    q = squin.qalloc(1)
    squin.x(q[0])
    return squin.broadcast.measure(q)

lower = qec.LowerToPhysical(qec.Steane7())
task = physical.GeminiPhysicalSimulator().task(lower.emit(flip))
result = task.run(shots=8, with_noise=False)
```

A `Microarchitecture` subclass supplies physical kernels for allocation,
supported gates, and readout. Its allocation kernel chooses the atoms' initial
sites on Gemini and prepares logical zero. Each gate kernel acts on the atoms
of one or two blocks. The physical compiler routes the resulting gates.
See the [Steane7 definition](../../src/bloqade/gemini/physical/qec/steane.py)
for a complete subclass.

The default readout returns detector parities and one logical Z observable per
block. For the physical measurement bits grouped by block, pass
`readout=qec.terminal_measure` to `emit`.

[Run the three-way Steane example](../../demo/demo_custom_qec.py) to compare
this path with a hand-written physical kernel and the optimized
[Gemini logical interface](gemini-logical.md).
