#!/usr/bin/env bash
# Run from the repository root after uv build.
set -euo pipefail

root=$PWD
workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT
cd "$workdir"

uv venv --python 3.12 --seed
.venv/bin/python -I --version
.venv/bin/python -I -m pip install --no-compile "$root"/dist/*.whl
.venv/bin/python -I -m pip check
.venv/bin/python -I "$root/.github/scripts/smoke_test_gemini.py"
