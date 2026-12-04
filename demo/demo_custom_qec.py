"""Decode the Z-basis coincidence of a Steane Bell pair on three Gemini interfaces."""

import numpy as np
from bloqade.decoders import TableDecoder

from bloqade import squin
from bloqade.gemini import new_at, logical, physical
from bloqade.gemini.physical import qec
from bloqade.gemini.state_prep import steane7_initialize_broadcast
from bloqade.gemini.logical.stdlib import set_detector


@squin.kernel
def bell_parity(left, right):
    # Each block contributes three syndrome bits and has logical Z on sites 0, 1, 5.
    detectors = set_detector(left) + set_detector(right)
    zz = squin.set_observable([left[0], left[1], left[5], right[0], right[1], right[5]])
    return detectors, zz


@logical.kernel
def builtin_steane():
    q = logical.qalloc(2)
    logical.h(q[0])
    logical.cx(q[0], q[1])
    bits = logical.terminal_measure(q)
    return bell_parity(bits[0], bits[1])


@physical.kernel(aggressive_unroll=True)
def manual_steane():
    left = []
    right = []
    for site in range(7):
        left = left + [new_at(0, 0, site)]
        right = right + [new_at(0, 2, site)]
    steane7_initialize_broadcast([0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [left, right])
    physical.broadcast.h(left)
    physical.broadcast.cx(left, right)
    bits = physical.broadcast.measure(left + right)
    return bell_parity(bits[:7], bits[7:])


@squin.kernel
def custom_circuit():
    q = squin.qalloc(2)
    squin.h(q[0])
    squin.cx(q[0], q[1])
    return squin.broadcast.measure(q)


@physical.kernel(verify=False)
def custom_readout(blocks):
    bits = qec.terminal_measure(blocks)
    return bell_parity(bits[0], bits[1])


if __name__ == "__main__":
    custom_steane = qec.LowerToPhysical(qec.Steane7()).emit(
        custom_circuit, readout=custom_readout
    )
    physical_sim = physical.GeminiPhysicalSimulator()
    for name, simulator, circuit in (
        ("Built-in Steane", logical.GeminiLogicalSimulator(), builtin_steane),
        ("Hand-written Steane", physical_sim, manual_steane),
        ("Custom Steane", physical_sim, custom_steane),
    ):
        task = simulator.task(circuit)
        assert not np.any(task.run(shots=16, with_noise=False).observables)
        shots = task.run(shots=1_000, with_noise=True)
        decoder = TableDecoder(task.detector_error_model)
        flips = decoder.decode(np.asarray(shots.detectors, dtype=bool))
        raw = np.asarray(shots.observables, dtype=bool)
        decoded = raw ^ flips
        # Equal logical Z outcomes (00 or 11) have even parity.
        print(
            f"{name} raw coincidence {np.mean(~raw):.1%}, decoded {np.mean(~decoded):.1%}"
        )
