# Working with Gemini

Choose a kernel from `bloqade.gemini` by what one qubit represents.

- [Logical kernels](gemini-logical.md) operate on encoded qubits. Use them for
  fault-tolerant circuits and post-selection.
- [Physical kernels](gemini-physical.md) operate on individual atoms. Use them
  to specify gates and readout at the atom level.

For experimental codes, see [Custom QEC on the Gemini physical interface](gemini-physical-qec.md).

Both decorators compile a Python function into a Kirin method. The
`bloqade.lanes` compiler validates kernels and translates them into gate
and movement instructions.

- [Placement and movement](placement-and-movement.md) covers starting sites,
  explicit moves, and custom layouts.
- [Simulation and device emulation](simulation.md) shows how to inspect a
  circuit, sample it, or test a device submission locally.
