# Interoperability with cirq

The [Cirq](https://quantumai.google/cirq) framework is a powerful tool for writing quantum circuits targeting near-term devices.
Instead of reinventing the wheel, Bloqade offers convenient interoperability with Cirq that allows you to jointly use both libraries in order to develop your quantum program.

Specifically, you can turn a [`cirq.Circuit`](https://quantumai.google/reference/python/cirq/Circuit) object into a [squin](https://bloqade.quera.com/docs/program/domain-specific-languages/squin/) kernel function and vice versa.

For details on each of these, please see the documentation pages below:

* [Obtaining a squin kernel function from a `cirq.Circuit`](https://bloqade.quera.com/docs/program/conversions/cirq/#cirq-to-squin)
* [Emitting a `cirq.Circuit` from a squin kernel](https://bloqade.quera.com/docs/program/conversions/cirq/#squin-to-cirq)

See the `cirq_utils` API reference for [lowering](https://bloqade.quera.com/docs/reference/bloqade/stable/generated/bloqade/cirq_utils/lowering/) and [emission](https://bloqade.quera.com/docs/reference/bloqade/stable/generated/bloqade/cirq_utils/emit/base/).

## TL;DR

Here's a short example:

```python
from bloqade import cirq_utils
import cirq

q = cirq.LineQubit.range(2)
circuit = cirq.Circuit(
    cirq.H(q[0]),
    cirq.CX(q[0], q[1])
)
print(circuit)

main = cirq_utils.load_circuit(circuit)
main.print()

roundtrip_circuit = cirq_utils.emit_circuit(main)
print(roundtrip_circuit)
```
