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

The internal `logical2` simulator runs the same logical source with either
Steane initializer. Both use the physical pipeline with sequential scheduling,
cascade routing and palindrome moves. They share the encoded gates and readout.

```python
from bloqade.gemini import logical2
from bloqade.gemini.physical import qec

routed = logical2.GeminiLogicalSimulator()  # code=qec.Steane7()
native = logical2.GeminiLogicalSimulator(code=qec.GeminiSteane7())
for simulator in (logical.GeminiLogicalSimulator(), routed, native):
    task = simulator.task(bell)
    result = task.run(shots=32, with_noise=False)
    assert all(left == right for left, right in result.observables)
    print(task.move_depth, task.cz_pulse_count)
```

`Steane7` routes the reference SQuIN encoder for all blocks in three CZ
layers. Its move depth and CZ count include preparation. Inspect the
standalone SQuIN encoder and circuit with `logical2.lower(bell)`.

`GeminiSteane7` uses the same words with sites 0 through 6 in Gemini's
native order. It inserts one batched initialization after `move.Fill`.
As in `logical`, move depth and CZ count exclude the native encoder.
The default logical noise model supplies both the clean encoder and the
noisy encoder, which models six movement steps during initialization.

Inspect `native.task(bell).physical_move_kernel` for the simulation program
with `move.PhysicalInitialize`. To generate hardware MOVE with a single
`move.LogicalInitialize`, call
`logical2.lower_to_move(bell, code=qec.GeminiSteane7())`.
This returns the program without submitting it.

Use `logical` for pinned logical allocations, STAR rotations, logical
visualization, device emulation, experiments and hardware submission.
