# Working with Gemini

Import `logical` or `physical` from `bloqade.gemini`. Choose by what one
qubit in your program represents.

- [Logical kernels](gemini-logical.md) operate on encoded qubits. Start here for
  fault-tolerant circuits, decoding, and post-selection.
- [Physical kernels](gemini-physical.md) operate on individual atoms. Start here
  to specify their gates, placement, and readout.

See [Placement and movement](placement-and-movement.md) to choose starting
sites for blocks or atoms and direct atom moves in a physical kernel.

Both decorators compile a Python function into a Kirin method. See
[Simulation and device emulation](simulation.md) to inspect and sample a
compiled kernel or test a device submission locally.

To model a custom layout, use `bloqade.gemini.arch.ArchBuilder` to build the
`ArchSpec` that Lanes compiles against. The layout viewer and the move debugger
used by `task.visualize()` live in `bloqade.gemini.visualize`.

Within each namespace, `device` handles submission and device results. The
`bloqade.lanes` compiler validates kernels and translates them into gate and
movement instructions.
