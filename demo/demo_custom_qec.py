"""Prepare and measure |1⟩ in the Steane code using three Gemini interfaces."""

from bloqade import squin
from bloqade.gemini import new_at, logical, physical
from bloqade.gemini.physical import qec
from bloqade.gemini.state_prep import steane7_initialize_broadcast


@logical.kernel
def builtin_steane():
    q = logical.qalloc(1)
    logical.x(q[0])
    return logical.default_post_processing(q)


@physical.kernel(aggressive_unroll=True)
def manual_steane():
    # Place the seven atoms in word 0 and encode logical zero.
    block = []
    for site in range(7):
        block = block + [new_at(0, 0, site)]
    steane7_initialize_broadcast([0.0], [0.0], [0.0], [block])
    physical.broadcast.x(block)

    # The three stabilizer parities and the logical Z parity come from one shot.
    m = physical.broadcast.measure(block)
    detectors = [
        physical.set_detector([m[0], m[1], m[2], m[3]], coordinates=[0, 0]),
        physical.set_detector([m[1], m[2], m[4], m[5]], coordinates=[0, 1]),
        physical.set_detector([m[2], m[3], m[4], m[6]], coordinates=[0, 2]),
    ]
    return detectors, [physical.set_observable([m[0], m[1], m[5]])]


@squin.kernel
def custom_circuit():
    q = squin.qalloc(1)
    squin.x(q[0])
    return squin.broadcast.measure(q)


if __name__ == "__main__":
    custom_steane = qec.LowerToPhysical(qec.Steane7()).emit(custom_circuit)
    physical_sim = physical.GeminiPhysicalSimulator()
    for name, simulator, circuit in (
        ("Built-in Steane", logical.GeminiLogicalSimulator(), builtin_steane),
        ("Hand-written Steane", physical_sim, manual_steane),
        ("Custom Steane", physical_sim, custom_steane),
    ):
        result = simulator.task(circuit).run(shots=4, with_noise=False)
        assert result.detectors == [[False, False, False]] * 4
        assert result.observables == [[True]] * 4
        print(
            name, "detectors", result.detectors[0], "observable", result.observables[0]
        )
