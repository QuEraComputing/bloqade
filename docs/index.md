<div align="center">
<picture>
  <img id="logo_light_mode" src="assets/logo.svg" style="width: 70%" alt="Bloqade Logo">
  <img id="logo_dark_mode" src="assets/logo-dark.svg" style="width: 70%" alt="Bloqade Logo">
</picture>
<!--pad the following div a bit top-->
<div style="padding-top: -100px">
<h2>the Software Development Kit for neutral atom quantum computers</h2>
</div>
</div>

For the current SDK, see the [Bloqade documentation](https://bloqade.quera.com/docs/start/)
and [versioned API reference](https://bloqade.quera.com/docs/reference/bloqade/stable/).

Bloqade is [QuEra Computing](https://quera.com)'s software development kit (SDK) for neutral atom quantum computers. It is designed to be a hub of embedded domain-specific languages (eDSLs) for neutral atom quantum computing. Bloqade is built on top of [Kirin](https://github.com/QuEraComputing/kirin), the Kernel Intermediate Representation Infrastructure.

!!! warning
    Bloqade is currently in the early stages of development. The APIs and features are subject to change. While we do not promise stability and backward compatibility at the moment, we will try to minimize breaking changes as much as possible. If you are concerned about the stability of the APIs, consider pin the version of Bloqade in your project.

!!! info
    The old version (<= 0.15) of Bloqade is still available as a sub-package `bloqade-analog`. You can keep using it via `bloqade.analog` module. For example `from bloqade import start` becomes `from bloqade.analog import start`. See [Installation](install.md) for more information.

## Installation

To install Bloqade, you can use the following command:

```bash
pip install bloqade
```

See the [installation guide](https://bloqade.quera.com/docs/start/installation/) for common options, the [full list of extras](install.md#optional-extras) for this checkout, and the [development guide](https://bloqade.quera.com/docs/start/contributing/#development) to set up a development environment.

## Getting Started

To get started with Bloqade, you can refer to the following tutorials:

- [Background](https://bloqade.quera.com/docs/start/background/): Background information on neutral atom quantum computing.
- [Digital quick start](https://bloqade.quera.com/docs/start/quick-start/): A quick start guide on writing digital circuits.
- [Analog quick start](quick_start/analog/index.md): A quick start guide for the analog quantum computing eDSL (same as older `bloqade` versions).

## Contributing

We welcome contributions to Bloqade. Please refer to the [contribution guide](https://bloqade.quera.com/docs/start/contributing/) for more information.

## License

Bloqade is licensed under the Apache License 2.0.
