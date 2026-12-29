# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Decode a Steane Bell pair on Gemini
#
# Prepare the same Bell pair with Gemini's logical, physical, and custom QEC
# interfaces. In an ideal Z-basis measurement, the two logical bits always
# agree (00 or 11). We compare how often they agree in noisy shots before and
# after decoding.

# %%
import numpy as np
from bloqade.decoders import TableDecoder

from bloqade import squin
from bloqade.gemini import new_at, logical, physical
from bloqade.gemini.physical import qec
from bloqade.gemini.state_prep import steane7_initialize_broadcast
from bloqade.gemini.logical.stdlib import set_detector

# %% [markdown]
# ## Define a shared readout
#
# Each Steane block yields seven measurement bits. Three parity checks per
# block give the decoder its syndrome. The parity of sites 0, 1, and 5 gives
# logical Z for each block. Taking the parity across both triples gives a
# single ZZ observable that is zero when the two logical bits agree.


# %%
@squin.kernel
def bell_parity(left, right):
    detectors = set_detector(left) + set_detector(right)
    zz = squin.set_observable([left[0], left[1], left[5], right[0], right[1], right[5]])
    return detectors, zz


# %% [markdown]
# ## Use the built-in logical interface
#
# Gemini supplies the Steane encoding. Apply H and CX to the two logical
# qubits, then pass their terminal measurements to the shared readout.


# %%
@logical.kernel
def builtin_steane():
    q = logical.qalloc(2)
    logical.h(q[0])
    logical.cx(q[0], q[1])
    bits = logical.terminal_measure(q)
    return bell_parity(bits[0], bits[1])


# %% [markdown]
# ## Write the physical circuit directly
#
# Place one seven-qubit block in word 0 and the other in word 2. Prepare both
# in logical zero, apply H to every qubit in the first block, and apply CX
# between corresponding qubits of the two blocks.


# %%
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


# %% [markdown]
# ## Lower a SQuIN circuit with a custom code
#
# Write the Bell circuit on two ordinary SQuIN qubits. `LowerToPhysical` uses
# `qec.Steane7` to place each block and expand each gate. The readout receives
# the physical blocks in the order measured by the SQuIN circuit.


# %%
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


custom_steane = qec.LowerToPhysical(qec.Steane7()).emit(
    custom_circuit, readout=custom_readout
)

# %% [markdown]
# ## Compare raw and decoded coincidences
#
# First check that every noiseless shot has even ZZ parity. For noisy shots,
# use each circuit's detector error model to predict a parity flip from the
# syndrome. XOR that prediction with the measured parity and count the
# fraction of shots with even parity.

# %%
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
    print(
        f"{name} raw coincidence {np.mean(~raw):.1%}, decoded {np.mean(~decoded):.1%}"
    )
