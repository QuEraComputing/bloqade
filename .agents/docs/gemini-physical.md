# Physical kernels

This Bell circuit entangles two atoms and returns their measurement bits.

```python
from bloqade.gemini import physical

@physical.kernel
def bell():
    q = physical.qalloc(2)
    physical.h(q[0])
    physical.cx(q[0], q[1])
    return physical.broadcast.measure(q)
```

Measure all allocated qubits together at the end. Use `physical.set_detector`
or `physical.set_observable` to record the parity of selected measurement bits
within each shot.

To choose atom sites or direct moves, see
[Placement and movement](placement-and-movement.md).
To run the kernel locally, see [Simulation and device emulation](simulation.md).
