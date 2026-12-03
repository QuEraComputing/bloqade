# Repository scope

This repository publishes `bloqade`, the Python package that ships the Gemini
SDK for writing and running neutral-atom programs.

It is not meant to contain low-level compiler infrastucture, even if they are in the same namespace.
Develop compiler dialects and passes in [bloqade-lanes](https://github.com/QuEraComputing/bloqade-lanes),
the circuit language in [bloqade-circuit](https://github.com/QuEraComputing/bloqade-circuit),
and shared device interfaces in [bloqade-core](https://github.com/QuEraComputing/bloqade-core).
See the [package overview](src/bloqade/README.md) for the other companion packages.

## Documentation

Keep a single source of truth. Document inputs, outputs, edge cases, and
implementation constraints in the relevant module, class, or function docstring.
Reserve [.agents/docs](.agents/docs/README.md) for concepts and architecture.
Refer readers to the namespace and symbol for details.

## Workflow

- Make the smallest coherent change.
- Follow the existing style
- Write in plain technical English.
- Keep tests and docs in sync with behavior.
- Keep agent docs "big picture" -- they should change rarely.
- Detailed behavior docs should be "local" in docstrings.
- Prefer readable integration tests and check self-consistency. Avoid mocking and boilerplate.
- Run focused tests, then the full `pytest` suite.
- Keep commits self-contained. Separate implementations, migrations, and
  deletions. Squash fixups and review `git diff` and `git status` before handoff.
- Code simplicity and legibility is of paramount importance.
- Open or update the PR when the change is ready. Prefer an upstream branches.
- Keep the PR description brief and quote the original prompt.
- See the [contribution guidelines](CONTRIBUTING.md).
