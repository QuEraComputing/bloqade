from bloqade import squin
from bloqade.gemini import physical
from bloqade.gemini.physical import qec


def test_shor_zero_stabilizers():
    @squin.kernel
    def two_zeros():
        return squin.broadcast.measure(squin.qalloc(2))

    @physical.kernel(verify=False)
    def measure_z_and_x(blocks):
        physical.broadcast.h(blocks[1])
        return qec.terminal_measure(blocks)

    kernel = qec.LowerToPhysical(qec.Shor9()).emit(two_zeros, readout=measure_z_and_x)
    task = physical.GeminiPhysicalSimulator().task(kernel)
    for z, x in task.run(shots=64, with_noise=False).return_values:
        assert len(z) == len(x) == 9
        # Each triple has two ZZ stabilizers. One Z per triple gives logical Z.
        for i in (0, 3, 6):
            assert z[i] == z[i + 1] == z[i + 2]
        assert sum(z[::3]) % 2 == 0
        # The two X stabilizers each span two adjacent triples.
        for i in (0, 3):
            assert sum(x[i : i + 6]) % 2 == 0
