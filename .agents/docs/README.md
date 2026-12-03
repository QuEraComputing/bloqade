# Working with Gemini

Import `logical` or `physical` from `bloqade.gemini`. Choose by what one
qubit in your program represents.

- [Logical kernels](gemini-logical.md) operate on encoded qubits. Start here for
  fault-tolerant circuits, decoding, and post-selection.
- [Physical kernels](gemini-physical.md) operate on individual atoms. Start here
  to specify their gates, placement, and readout.

Both decorators compile a Python function into a Kirin method. Pass it to the
matching simulator with `task = simulator.task(kernel)`. Sample shots with
`task.run(shots=100)` or step through the compiled atom moves with
`task.visualize()`, including state preparation for logical qubits.

To model a custom layout, use `bloqade.gemini.arch.ArchBuilder` to build the
`ArchSpec` that Lanes compiles against. The layout viewer and the move debugger
used by `task.visualize()` live in `bloqade.gemini.visualize`.

Within each namespace, look in `simulation` for task construction and
`device` for submission and result handling. Shared sampling backends live in
`bloqade.simulation`. The `bloqade.lanes` compiler validates kernels and
translates them into gate and movement instructions.
