# Simulating a kernel

Compile once and sample the same task with and without noise. For the
[logical Bell kernel](gemini-logical.md), use the logical simulator.

```python
from bloqade.gemini import logical

task = logical.GeminiLogicalSimulator().task(bell)
noisy = task.run(shots=100, with_noise=True)
ideal = task.run(shots=100, with_noise=False)
```

For a [physical kernel](gemini-physical.md), use `physical.GeminiPhysicalSimulator`.
Before sampling, inspect the noisy circuit with `task.tsim_circuit` or step
through the atom moves with `task.visualize()`, including logical state preparation.

Read `noisy.detectors` and `noisy.observables` by shot. A decoder uses the
detector bits and `task.detector_error_model` to predict observable flips.
When the backend samples raw measurements, read them from `noisy.measurements`.

Task construction lives in `logical.simulation` and `physical.simulation`.
Both simulators accept a `backend` from `bloqade.simulation`, such as
`PPVMSimulatorBackend` or `TsimSimulatorBackend`.
