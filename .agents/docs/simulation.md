# Simulation and device emulation

Use a simulator to inspect and sample a compiled circuit. Use a device
emulator to test submission and readout through the device API. Both run locally.

| Example kernel | Simulator | Device emulator |
| --- | --- | --- |
| [Logical Bell pair](gemini-logical.md) | `logical.GeminiLogicalSimulator` | `logical.GeminiLogicalDeviceEmulator` |
| [Physical Bell pair](gemini-physical.md) | `physical.GeminiPhysicalSimulator` | `physical.GeminiPhysicalDeviceEmulator` |

## Simulate a kernel

Compile the logical `bell` kernel once, then sample it with and without noise.

```python
from bloqade.gemini import logical

task = logical.GeminiLogicalSimulator().task(bell)
noisy = task.run(shots=100, with_noise=True)
ideal = task.run(shots=100, with_noise=False)
```

Inspect the noisy circuit with `task.tsim_circuit`. Use `task.visualize()` to
step through atom moves, including state preparation for a logical kernel.
The move debugger lives in `bloqade.gemini.visualize`.

A decoder from `bloqade.decoders` uses `task.detector_error_model` and
`noisy.detectors` to predict flips in `noisy.observables`. Backends that
sample raw measurements also expose `noisy.measurements`.

Task construction lives in `logical.simulation` and `physical.simulation`.
Both simulators accept a `backend` from `bloqade.simulation`, such as
`PPVMSimulatorBackend` or `TsimSimulatorBackend`.

## Emulate a device submission

Put each kernel and its shot count in a `TaskBuilder`. The emulator validates
the submission using the device rules.

```python
from bloqade.core.device import TaskBuilder

builder = TaskBuilder()
builder.add_subtask(bell, num_shots=100)
result = logical.GeminiLogicalDeviceEmulator().run_async(builder).result()
```

Use `result.shot_results()` for device readout frames or `result.measurements`
for bits in program order.

The simulator's `task.run()` and `task.run_async().result()` both return
samples for one kernel. In the example, `noisy.detectors[0]` holds the first
shot's detector bits. The emulator's `run_async(builder).result()` returns a
`GeminiLogicalResult` or `GeminiPhysicalResult` for the whole submission.
`result.detectors[0][0]` holds the detector bits for the first shot of the
first subtask.
