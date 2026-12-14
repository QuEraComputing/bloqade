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

## Compare the two local compilers

Use the internal `logical2` simulator to compare supported logical kernels. It
uses `physical.qec.Steane7` and returns a physical simulation task. Inspect
the expanded kernel with `logical2.lower(bell)` or the routed program with
`task.visualize()`.

```python
from bloqade.gemini import logical2

for api in (logical, logical2):
    task = api.GeminiLogicalSimulator().task(bell)
    result = task.run(shots=32, with_noise=False)
    assert all(left == right for left, right in result.observables)
    print(api.__name__, task.move_depth, task.cz_pulse_count)
```

`logical2` encodes all blocks together in three CZ layers. It preserves
transversal broadcasts and uses the physical simulator's sequential pass
with cascade routing. Its move depth and CZ count include the encoder.
The original `logical` task counts only the circuit after preparation. It
models six movement steps inside initialization, which can give a different
noise estimate from routing each physical move.

Use `logical` for pinned logical allocations, STAR rotations, logical
visualization, device emulation, experiments and hardware submission.
