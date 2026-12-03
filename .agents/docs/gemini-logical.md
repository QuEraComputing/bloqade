# Logical kernels

In a logical Bell pair, each operand is a Steane-encoded qubit. The compiler
expands the logical gates into operations on the atoms in those blocks.

```python
from bloqade.gemini import logical

@logical.kernel
def bell():
    q = logical.qalloc(2)
    logical.h(q[0])
    logical.cx(q[0], q[1])
    return logical.default_post_processing(q)
```

Use `logical.qalloc_at` to pin blocks to logical slots. Clifford gates can act
throughout the circuit. Use `logical.t` only as the first gate on its qubit.
For custom readout, `logical.terminal_measure` groups physical bits by block.
`logical.default_post_processing` uses those bits to compute Steane detectors
and logical observables.

Use `logical.GeminiLogicalSimulator` to sample the circuit. For a device
submission, use `logical.device.GeminiLogicalDevice` or run it locally with
`logical.GeminiLogicalDeviceEmulator`.

Reusable circuits live in `logical.kernels`. A decoder from `bloqade.decoders`
can use `task.detector_error_model` and the sampled detector bits to predict
observable flips. See `logical.experiments.PostSelectionExperiment` for decoding,
post-selection, and tomography.
