# Logical kernels

Each qubit in this Bell circuit is a Steane block of seven atoms. The
compiler expands logical gates into operations on those atoms.

```python
from bloqade.gemini import logical

@logical.kernel
def bell():
    q = logical.qalloc(2)
    logical.h(q[0])
    logical.cx(q[0], q[1])
    return logical.default_post_processing(q)
```

Clifford gates can act throughout the circuit. Use `logical.t` only as the
first gate on its qubit.

For custom readout, `logical.terminal_measure` groups physical bits by block.
`logical.default_post_processing` uses those bits to compute Steane detectors
and logical observables.

Reusable circuits live in `logical.kernels`. For decoding, post-selection,
and tomography, see `logical.experiments.PostSelectionExperiment`.

To select starting slots for the blocks, see
[Placement and movement](placement-and-movement.md#choose-the-starting-layout).
For a hardware submission, use `logical.device.GeminiLogicalDevice`. To run the
Bell kernel locally, see [Simulation and device emulation](simulation.md).
