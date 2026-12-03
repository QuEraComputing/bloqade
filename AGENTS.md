# Repository scope

This repository publishes `bloqade`, the Python package that ships the Gemini
SDK for writing and running neutral-atom programs. Develop compiler dialects
and passes in [bloqade-lanes](https://github.com/QuEraComputing/bloqade-lanes),
the circuit language in [bloqade-circuit](https://github.com/QuEraComputing/bloqade-circuit),
and shared device interfaces in [bloqade-core](https://github.com/QuEraComputing/bloqade-core).
See the [package overview](src/bloqade/README.md) for the other companion packages.

## Documentation

Keep a single source of truth. Document inputs, outputs, edge cases, and
implementation constraints in the relevant module, class, or function docstring.
Reserve [.agents/docs](.agents/docs/README.md) for concepts and architecture.
Refer readers to the namespace and symbol for details.

## Workflow

- Create your own `worktree-<name>` worktree. Name your branch according to
  workspace rules. Check `git status` before editing and flag unrelated changes.
- Make the smallest coherent change. Use subagents to compare designs. Follow
  the existing style and write in plain technical English.
- Keep tests and docs in sync with behavior. Prefer readable integration tests
  that exercise public APIs and check self-consistency. Run focused tests,
  then the full `pytest` suite.
- Keep commits self-contained. Separate implementations, migrations, and
  deletions. Squash fixups and review `git diff` and `git status` before handoff.
- Open or update the PR when the change is ready. Prefer an upstream branch
  so CI runs. Keep the description brief and quote the original request.
  See the [contribution guidelines](CONTRIBUTING.md).
