# Simulation and device emulation

Use a simulator to inspect a compiled kernel and sample its circuit. Use a
device emulator to test how your application submits work and reads device
results. Both run locally. Import `logical` and `physical` from `bloqade.gemini`.

| Kernel | Simulator | Device emulator |
| --- | --- | --- |
| [Logical](gemini-logical.md) | `logical.GeminiLogicalSimulator` | `logical.GeminiLogicalDeviceEmulator` |
| [Physical](gemini-physical.md) | `physical.GeminiPhysicalSimulator` | `physical.GeminiPhysicalDeviceEmulator` |

## Simulate a kernel

Compile the [logical Bell kernel](gemini-logical.md) once, then sample the
same task with and without noise.

```python
from bloqade.gemini import logical

task = logical.GeminiLogicalSimulator().task(bell)
noisy = task.run(shots=100, with_noise=True)
ideal = task.run(shots=100, with_noise=False)
```

Before sampling, inspect the noisy circuit with `task.tsim_circuit` or step
through the atom moves with `task.visualize()`, including logical state preparation.

Read `noisy.detectors` and `noisy.observables` by shot. A decoder uses the
detector bits and `task.detector_error_model` to predict observable flips.
When the backend samples raw measurements, read them from `noisy.measurements`.

Task construction lives in `logical.simulation` and `physical.simulation`.
Both simulators accept a `backend` from `bloqade.simulation`, such as
`PPVMSimulatorBackend` or `TsimSimulatorBackend`.

## Emulate a device submission

Put each kernel and its shot count in a `TaskBuilder`. The emulator validates
the submission using the device rules and returns a future.

```python
from bloqade.core.device.task_builder import TaskBuilder
from bloqade.gemini import logical

builder = TaskBuilder()
builder.add_subtask(bell, num_shots=100)
result = logical.GeminiLogicalDeviceEmulator().run_async(builder).result()
```

The future resolves to a `GeminiLogicalResult` or `GeminiPhysicalResult`.
Use `result.shot_results()` for device readout frames or `result.measurements`
for bits in program order.

The simulator's `task.run()` returns samples for one kernel. In the example,
`noisy.detectors[0]` contains the detector bits for the first shot. The simulator's
`task.run_async().result()` returns the same format. The emulator's
`run_async(builder).result()` returns a device result for the whole submission,
so `result.detectors[0][0]` selects the first shot of the first subtask.
