"""Tests for the daily direct-dependency updater."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/bump_dependencies.py"
SPEC = importlib.util.spec_from_file_location("bump_dependencies", SCRIPT)
assert SPEC and SPEC.loader
updater = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(updater)


def releases(*versions, yanked=()):
    return {version: [{"yanked": version in yanked}] for version in versions}


def project(*dependencies, version="0.35.0-dev"):
    entries = ",\n".join(f'    "{dependency}"' for dependency in dependencies)
    return f'[project]\nname = "bloqade"\nversion = "{version}"\ndependencies = [\n{entries}\n]\n'


def test_patch_only_does_not_bump_bloqade():
    original = project("bloqade-analog==0.16.3")
    updated, changes, minor = updater.update_text(
        original,
        lambda _: releases("0.16.4", "0.16.8", "0.17.0rc1", "1.0.0"),
    )
    assert '"bloqade-analog==0.16.8"' in updated
    assert 'version = "0.35.0-dev"' in updated
    assert changes == [("bloqade-analog", "0.16.3", "0.16.8")]
    assert not minor


def test_multiple_updates_bump_bloqade_once():
    original = project(
        "bloqade-circuit[stim]==0.14.1",
        "bloqade-analog==0.16.3",
        "ppvm @ git+https://github.com/QuEraComputing/ppvm.git@main#subdirectory=ppvm-python",
    )
    available = {
        "bloqade-circuit": releases("0.14.4", "0.15.2", "0.16.0", yanked=("0.16.0",)),
        "bloqade-analog": releases("0.16.8"),
    }
    updated, changes, minor = updater.update_text(original, available.__getitem__)
    assert '"bloqade-circuit[stim]==0.15.2"' in updated
    assert '"bloqade-analog==0.16.8"' in updated
    assert "ppvm @ git+" in updated
    assert 'version = "0.36.0-dev"' in updated
    assert len(changes) == 2
    assert minor


def test_no_change_is_idempotent():
    original = project("bloqade-analog==0.16.8")
    updated, changes, minor = updater.update_text(
        original, lambda _: releases("0.16.8", "0.17.0.dev1", "1.0.0")
    )
    assert updated == original
    assert not changes
    assert not minor


def test_project_dependencies_only_check_sdk_pins():
    original = (SCRIPT.parents[2] / "pyproject.toml").read_text()
    checked = set()

    def fetch(name):
        checked.add(name)
        return {}

    updated, changes, minor = updater.update_text(original, fetch)
    assert {
        "bloqade-analog",
        "bloqade-circuit",
        "bloqade-core",
        "bloqade-decoders",
        "bloqade-lanes",
        "bloqade-ppvm",
        "bloqade-tsim",
        "kirin-toolchain",
    } <= checked
    assert checked.isdisjoint({"numpy", "scipy", "rustworkx", "typing-extensions"})
    assert updated == original
    assert not changes
    assert not minor


@pytest.mark.parametrize(
    "requirement",
    [
        "bloqade-analog>=0.16.3",
        "bloqade-circuit[stim]~=0.16.1",
        "bloqade-ppvm==0.5.*",
        "kirin-toolchain~=0.23.0",
        "Bloqade_New",
        "bloqade-new @ git+https://example.com/new.git@main",
    ],
)
def test_rejects_non_exact_sdk_pins_before_fetching(requirement):
    original = project("bloqade-core==0.7.0", requirement)
    with pytest.raises(ValueError, match="exact SDK pin"):
        updater.update_text(original, pytest.fail)


def test_external_requirements_are_unchanged():
    original = project("numpy>=2.2.6", "scipy~=1.15.3", "other==1.2.3")
    assert updater.update_text(original, pytest.fail) == (original, [], False)
