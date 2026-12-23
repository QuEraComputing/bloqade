# %% [markdown]
# # Check a Trotter circuit against exact evolution
#
# Start with four spins in $|0000\rangle$ and evolve the open chain
# $H = J \sum_i Z_i Z_{i+1} + h \sum_i X_i$.
# We'll compare the end-to-end correlation and the probability of the initial
# state. Both can be obtained from the same set of Z measurements.
#
# %%
import numpy as np
from matplotlib import pyplot as plt
from bloqade.pyqrack import StackMemorySimulator

from bloqade import evolution

H = evolution.ising_chain(n=4, J=1.0, h=0.5, boundary="open")
times = np.linspace(0.0, 2.0, 21)
reference = evolution.exact(H, initial="0000", times=times)
correlation = reference.expectation("ZIIZ")
p_zero = reference.probabilities()[:, 0]

# %% [markdown]
# The first character of a word refers to q0, the low bit of the state index.
# The step applies the ZZ terms first, then the X terms. A coefficient $c$
# yields rotation angle $2c\Delta t$. Inspect the schedule before lowering.
#
# %%
plan = evolution.trotter(H, dt=0.1, steps=20)
print(plan.rotations)
sim = StackMemorySimulator()
state = np.asarray(sim.state_vector(plan.to_squin()))
state /= np.linalg.norm(state)
print("Final fidelity", abs(np.vdot(reference.states[-1], state)) ** 2)

# %% [markdown]
# An unmeasured circuit gives the pre-readout state. To collect shots, build
# a measured kernel instead. PyQrack returns a normalized probability for
# each observed tuple of bits. Multiply the two end-spin signs in each row.
#
# %%
measured = evolution.trotter(H, dt=0.1, steps=5).to_squin(measure=True)
histogram = sim.task(measured).batch_run(shots=64)
estimate = sum(p * (-1) ** (int(row[0]) + int(row[3])) for row, p in histogram.items())
print("At t = 0.5", estimate, "from 64 shots,", correlation[5], "from exact evolution")

# %% [markdown]
# Plot a noiseless circuit sweep. Each point uses one state-vector simulation,
# so the difference from the reference is independent of shot noise.
#
# %%
indices = np.arange(16)
parity = 1 - 2 * ((indices ^ (indices >> 3)) & 1)
probabilities = []
for steps in range(len(times)):
    circuit = evolution.trotter(H, dt=0.1, steps=steps).to_squin()
    p = np.abs(sim.state_vector(circuit)) ** 2
    probabilities.append(p / p.sum())

p_trotter = np.asarray(probabilities)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
for ax, ylabel, exact, circuit_values in [
    (axes[0], "End-to-end correlation", correlation, p_trotter @ parity),
    (axes[1], "Probability of 0000", p_zero, p_trotter[:, 0]),
]:
    ax.plot(times, exact, label="Exact")
    ax.plot(times, circuit_values, "o", fillstyle="none", label="First order")
    ax.set(xlabel="Simulated time", ylabel=ylabel)
    ax.legend()
plt.show()

# %% [markdown]
# To check convergence, keep final time fixed. Comparing complete states
# can reveal phase differences that are invisible in the Z probabilities.
#
# %%
for order in (1, 2):
    for steps in (10, 20, 40):
        plan = evolution.trotter(H, dt=2.0 / steps, steps=steps, order=order)
        psi = np.asarray(sim.state_vector(plan.to_squin()))
        psi /= np.linalg.norm(psi)
        fidelity = abs(np.vdot(reference.states[-1], psi)) ** 2
        print(order, steps, np.sqrt(max(0, 1 - fidelity)))
