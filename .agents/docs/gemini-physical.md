# Physical kernels

In a physical Bell pair, the gates act on two atoms. The kernel specifies
their final measurement.

```python
from bloqade.gemini import physical

@physical.kernel
def bell():
    q = physical.qalloc(2)
    physical.h(q[0])
    physical.cx(q[0], q[1])
    return physical.broadcast.measure(q)
```

Let the compiler place the atoms, or use `bloqade.gemini.new_at` to allocate
at a fixed site and `bloqade.gemini.move_to` to request a destination. Measure
all allocated qubits together at the end. To track a parity across shots,
annotate the measurement bits with `physical.set_detector` or `physical.set_observable`.

Use `physical.GeminiPhysicalSimulator` to sample the circuit. For local
device-style submissions, pass a `TaskBuilder` from `bloqade.core.device.task_builder`
to `physical.GeminiPhysicalDeviceEmulator.run_async`.
