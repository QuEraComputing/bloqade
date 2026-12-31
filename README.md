# Welcome to Bloqade -- QuEra's Neutral Atom SDK

[![CI](https://github.com/QuEraComputing/bloqade/actions/workflows/ci.yml/badge.svg)](https://github.com/QuEraComputing/bloqade/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/QuEraComputing/bloqade/graph/badge.svg?token=BpHsAYuzdo)](https://codecov.io/gh/QuEraComputing/bloqade)
[![Supported Python versions](https://img.shields.io/pypi/pyversions/bloqade.svg?color=%2334D058)](https://pypi.org/project/bloqade)
[![Documentation](https://img.shields.io/badge/Documentation-6437FF)](https://bloqade.quera.com/docs/)
[![DOI](https://zenodo.org/badge/629628885.svg)](https://zenodo.org/doi/10.5281/zenodo.11114109)


Bloqade is QuEra's Python SDK for neutral atom quantum computing. This
repository contains the Gemini SDK for writing and running logical and physical
quantum programs. Installing `bloqade` also installs the companion packages for
circuit and analog programming, compilation, simulation, and decoding.

> [!IMPORTANT]
>
> This project is in the early stage of development. API and features are subject to change.

## Installation

Use `uv` to add Bloqade to a project (recommended).

```bash
uv add bloqade
```

To install with pip, run `pip install bloqade`.

## Inspect a kernel

[Run the example notebook](docs/kernel-views.ipynb) to explore measurement
feedback, jump between circuit paths and inspect a Kirin method. Run
`uv sync --frozen --group doc` from this checkout and select its
`.venv` as the notebook kernel.

`visualize.draw` reads the existing Kirin IR without running the program.
SQuIN and native gate kernels open on **Circuit** with an **IR** tab.
Other methods open directly on **IR**.

```python
from bloqade import squin, visualize

@squin.kernel
def feedback():
    q = squin.qalloc(3)
    squin.h(q[0])
    if squin.is_one(squin.measure(q[0])):
        squin.x(q[1])
    else:
        squin.z(q[1])
    for i in range(2):
        squin.cx(q[i], q[2])
    return squin.broadcast.measure(q)

view = visualize.draw(feedback)
view.save("feedback.html")
view  # Display in a trusted notebook
```

![A measurement selects X or Z in one conditional block, followed by two loop iterations.](docs/kernel-feedback.png)

Each conditional shows its two alternatives on the same wires. Choose
**Explore paths** to follow one branch at a time, or switch to **IR** and
select a statement to inspect its operands and uses. To open only one view, use
`visualize.circuit(feedback)` or `visualize.pretty_print(feedback)`.
Standalone HTML files include program details and constants. Review the
contents before sharing them.

## Documentation

See the [Bloqade documentation](https://bloqade.quera.com/docs/)
for the full SDK.

## Contributing

We welcome contributions! Please check the [contribution guidelines](https://queracomputing.github.io/bloqade/latest/contrib/) for a detailed guide.

> [!NOTE]
>
> We welcome contributions that use AI assistance. However, **we ask that first-time contributors do not submit AI-generated PRs**.


## License

Apache License 2.0 with LLVM Exceptions
