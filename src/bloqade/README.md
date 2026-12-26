# The Bloqade package

The `bloqade` distribution ships the [Gemini SDK](gemini/) in the shared
`bloqade` Python namespace. The logical and physical kernel APIs, devices,
simulator interfaces, and decoding workflows live here. Import the SDK with
`from bloqade import gemini`.

## Analyze existing results

Use [`bloqade.results.Analysis`](results/__init__.py) to compare measurements
and simulated states without running a circuit. The first character of a Pauli
string refers to the first measurement column or to qubit 0 of a PyQrack state.

```python
from bloqade.results import Analysis

shots = Analysis(counts={"00": 49, "01": 2, "11": 49})
state = Analysis(state_vector=[2**-0.5, 0, 0, 2**-0.5])

print(shots.expectation("ZZ"), shots.standard_error("ZZ"))
print(state.expectation("ZZ"))
```

Pass a Gemini simulator result directly with `Analysis(result)` to analyze
its raw measurements. For a PyQrack kernel returning measured bits, use
`Analysis(probabilities=task.batch_run(shots=1000))`. Keep the original
shots or counts if you need a standard error.

### Plot outcome probabilities

Install `pip install 'bloqade[atom-vis]'` for Matplotlib. Call
`shots.plot_distribution()` for a single distribution or use `compare` to
display two results side by side. The example below compares 100 shots with
the state vector of an ideal Bell pair.

```python
from matplotlib import pyplot as plt
from bloqade.results import Analysis

shots = Analysis(counts={"00": 49, "01": 2, "11": 49})
state = Analysis(state_vector=[2**-0.5, 0, 0, 2**-0.5])
ax = shots.plot_distribution(compare=state, title="Bell pair readout")
plt.show()
```

The returned Matplotlib axes support further customization and export with
`ax.figure.savefig("readout.svg")`. Pass `ax=` to draw in an existing subplot.
For a result with several measurement settings, select one with `basis="ZZ"`.
Use the same qubit order in both inputs. State vectors and density matrices
give computational-basis probabilities.

By default the plot keeps up to 12 outcomes. The hatched **Other** bar sums
the remaining probability in each distribution. Use `number_to_keep=None`
to show all nonzero outcomes or `sort="probability"` to rank them by
decreasing probability. Bar heights stay on the 0 to 1 scale.

### Reconstruct a single qubit

For single-qubit tomography, combine three runs of the same state preparation.
Label each result with its measurement basis. The runs can have different shot
counts. Here the flat arrays represent a qubit prepared in the +Y state.

```python
from bloqade.results import Analysis

data = Analysis.from_results({"X": [0, 1], "Y": [0, 0, 0], "Z": [1, 0]})
print(data.density_matrix)
print(data.fidelity_bloch([0, 1, 0]))
print(data.counts(basis="Y"))
```

You can also supply a single-column simulator result for each basis. For
encoded qubits, use decoded shots. If you already have a `TomographyResult`
from a postselection experiment, use `Analysis(result)` to access the same
statistics.

## What gets installed

`pip install bloqade` installs the Gemini SDK and these companion distributions:

| Distribution | What it provides |
| --- | --- |
| `bloqade-circuit` | Circuit programming, with the `cirq`, `qasm2`, `qasm3`, `qbraid`, and `stim` extras enabled by default. |
| `bloqade-analog` | Analog neutral atom programming with `bloqade.analog`. |
| `bloqade-lanes` | Neutral atom compiler dialects and passes, including placement and atom movement. |
| `bloqade-tsim` | Sampling noisy quantum circuits with non-Clifford gates. |
| `bloqade-core` | Shared device, task, and result interfaces. |
| `bloqade-decoders` | Quantum error correction decoders and their interfaces. |
| `bloqade-ppvm` | Pauli propagation and stabilizer-tableau simulation. |

The other direct dependencies are `kirin-toolchain`, `numpy`, `scipy`,
`rustworkx`, and `typing-extensions`. Version requirements are in
[pyproject.toml](../../pyproject.toml).

## Optional extras

The `bloqade` distribution offers `cudaq`, `sim`, `decoding`, `atom-vis`,
`circ-opt`, and `pyqrack-accel`. For example, install the additional decoding
solvers with `pip install 'bloqade[decoding]'`. See the
[installation guide](../../docs/install.md) for the other options.
