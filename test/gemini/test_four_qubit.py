from itertools import product

import cirq
import pytest
from bloqade.types import Register
from kirin.dialects import ilist
from bloqade.cirq_utils import emit_circuit
from bloqade.squin.gate import stmts as gate

from bloqade import squin
from bloqade.gemini import physical
from bloqade.gemini.physical import qec


class PlusInput(qec.FourQubit):
    """The encoded |+> is a product of Bell pairs on (0, 1) and (2, 3)."""

    @physical.kernel(verify=False)
    def initialize(q: Register):
        physical.broadcast.h(q[::2])
        physical.broadcast.cx(q[::2], q[1::2])


def inject_zz_at_first_data_cz(kernel):
    """Insert one correlated fault into the compiled circuit for this test."""
    cz = next(op for op in kernel.callable_region.walk() if isinstance(op, gate.CZ))
    gate.Z(cz.controls).insert_after(cz)
    gate.Z(cz.targets).insert_after(cz)


@pytest.mark.parametrize(
    "code, flags", [(PlusInput(), 1), (PlusInput(use_ancillas=False), 0)]
)
@pytest.mark.parametrize("roundtrip", [False, True], ids=["original", "json"])
def test_s_on_plus(code, flags, roundtrip):
    @squin.kernel
    def phase():
        q = squin.qalloc(1)
        squin.s(q[0])
        return squin.broadcast.measure(q)

    if roundtrip:
        code = qec.loads(qec.dumps(code))
    kernel = qec.LowerToPhysical(code).emit(phase, readout=code.read_y)
    sim = physical.GeminiPhysicalSimulator()
    task = sim.task(kernel)
    assert task.noiseless_tsim_circuit.stim_circuit.num_qubits == 4 + flags
    clean = task.run(shots=8, with_noise=False)
    assert clean.observables == [[False]] * 8  # S|+> has logical Y = +1.
    assert clean.detectors == [[False] * flags] * 8

    # Z0 Z2 is logical Z. It reverses Y without changing any stabilizer.
    inject_zz_at_first_data_cz(kernel)
    faulty = sim.task(kernel).run(shots=8, with_noise=False)
    assert faulty.observables == [[True]] * 8
    assert faulty.detectors == [[True] * flags] * 8


def test_repeated_s_preserves_the_first_flag():
    @squin.kernel
    def phase_twice():
        q = squin.qalloc(1)
        squin.x(q[0])
        squin.s(q[0])
        squin.s(q[0])
        return squin.broadcast.measure(q)

    kernel = qec.LowerToPhysical(qec.FourQubit()).emit(phase_twice)
    inject_zz_at_first_data_cz(kernel)
    result = (
        physical.GeminiPhysicalSimulator().task(kernel).run(shots=8, with_noise=False)
    )
    # The two ZZ checks pass. Only the first of the two S flags fires.
    assert result.detectors == [[False, False, True, False]] * 8
    assert result.observables == [[True]] * 8


def test_single_gate_faults_against_the_full_ideal_syndrome():
    """Propagate each gate fault to the output of the actual five-atom gadget."""
    a, b, c, d, flag = cirq.LineQubit.range(5)
    gadget = emit_circuit(
        qec.FourQubit.s,
        args=(ilist.IList([a, b, c, d]),),
        circuit_qubits=[flag],
        ignore_returns=True,
    )
    operations = list(gadget.all_operations())
    x, y, z = cirq.X, cirq.Y, cirq.Z
    checks = [x(a) * x(b) * x(c) * x(d), z(a) * z(b), z(c) * z(d), z(flag)]
    logical_x, logical_z = x(a) * x(b), z(a) * z(c)
    # The data CZ can fail with logical Z. Its full data syndrome stays zero,
    # and X on the flag flips the terminal measurement after its basis change.
    data_cz = operations.index(cirq.CZ(a, c))
    assert logical_z.after(operations[data_cz + 1 :]) == logical_z * x(flag)

    for i, op in enumerate(operations):
        for paulis in product([cirq.I, x, y, z], repeat=len(op.qubits)):
            fault = cirq.PauliString(p(q) for p, q in zip(paulis, op.qubits))
            error = fault.after(operations[i + 1 :])
            if all(cirq.commutes(error, check) for check in checks):
                assert cirq.commutes(error, logical_x), (op, fault)
                assert cirq.commutes(error, logical_z), (op, fault)
