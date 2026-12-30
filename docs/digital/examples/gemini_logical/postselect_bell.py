# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Keep Bell shots without reported loss
#
# Run a Bell pair locally with PPVM. No account or device is needed.
# We want the fraction of unequal logical Z bits **among shots with no
# reported loss and no triggered detectors**.
#
# With PPVM, `task.run()` converts a lost measurement to `True`, just like a
# measured one. A lost shot can even have all-zero detector parities. To tell
# these cases apart, sample once and check for `None` before converting to bits.

# %%
import numpy as np
from bloqade.gemini import logical
from bloqade.simulation import PPVMSimulatorBackend
from bloqade.lanes.noise_model import generate_logical_noise_model
from bloqade.cirq_utils.noise.model import GeminiOneZoneNoiseModel


@logical.kernel
def bell():
    q = logical.qalloc(2)
    logical.h(q[0])
    logical.cx(q[0], q[1])
    return logical.default_post_processing(q)


# Raise the simulated loss probability to make the effect easy to see.
noise = generate_logical_noise_model(GeminiOneZoneNoiseModel(local_loss_prob=0.02))
backend = PPVMSimulatorBackend(seed=17)
task = logical.GeminiLogicalSimulator(noise_model=noise, backend=backend).task(bell)
raw = backend.sample(task.physical_squin_kernel, shots=128).measurements

# %% [markdown]
# Each row has 14 physical measurements. Keep the original zero-based row
# numbers as shot IDs. Use the circuit's own annotations to compute the two
# logical bits in register order, q[0] then q[1]. Skipping the reference sample
# gives the measured parities directly. This conversion draws no new shots.

# %%
converter = task.tsim_circuit.compile_m2d_converter(skip_reference_sample=True)


def select_shots(measurements, converter):
    has_loss = np.equal(measurements, None).any(axis=1)
    complete = np.flatnonzero(~has_loss)
    detectors, bits = converter.convert(
        measurements=measurements[complete].astype(bool), separate_observables=True
    )
    quiet = ~detectors.any(axis=1)
    return has_loss, complete[quiet], bits[quiet]

# %% [markdown]
# `has_loss` covers the original batch. Row i of `logical_bits` comes from
# `raw[shot_ids[i]]`. A quiet detector record does not rule out logical errors.

# %%
has_loss, shot_ids, logical_bits = select_shots(raw, converter)
print(f"Local PPVM | {has_loss.sum()} with loss | kept {len(shot_ids)}/{len(raw)}")
if len(shot_ids):
    print("First shot kept, [q0, q1]:", shot_ids[0], logical_bits[0].astype(int))
    unequal = logical_bits[:, 0] != logical_bits[:, 1]
    print(f"Mismatch rate among kept shots: {unequal.mean():.1%}")
else:
    print("No estimate. Check the loss setting or collect more shots.")
