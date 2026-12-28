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
    original = project("bloqade-analog~=0.16.3")
    updated, changes, minor = updater.update_text(
        original,
        lambda _: releases("0.16.4", "0.16.8", "0.17.0rc1", "1.0.0"),
    )
    assert '"bloqade-analog~=0.16.8"' in updated
    assert 'version = "0.35.0-dev"' in updated
    assert changes == [("bloqade-analog", "0.16.3", "0.16.8")]
    assert not minor


def test_multiple_updates_bump_bloqade_once():
    original = project(
        "bloqade-circuit[stim]~=0.14.1",
        "bloqade-analog~=0.16.3",
        "ppvm @ git+https://github.com/QuEraComputing/ppvm.git@main#subdirectory=ppvm-python",
    )
    available = {
        "bloqade-circuit": releases("0.14.4", "0.15.2", "0.16.0", yanked=("0.16.0",)),
        "bloqade-analog": releases("0.16.8"),
    }
    updated, changes, minor = updater.update_text(original, available.__getitem__)
    assert '"bloqade-circuit[stim]~=0.15.2"' in updated
    assert '"bloqade-analog~=0.16.8"' in updated
    assert "ppvm @ git+" in updated
    assert 'version = "0.36.0-dev"' in updated
    assert len(changes) == 2
    assert minor


def test_no_change_is_idempotent():
    original = project("bloqade-analog~=0.16.8")
    updated, changes, minor = updater.update_text(
        original, lambda _: releases("0.16.8", "0.17.0.dev1", "1.0.0")
    )
    assert updated == original
    assert not changes
    assert not minor


def test_minimums_report_new_releases_without_changing_the_floor(capsys):
    original = project(
        "bloqade-lanes>=0.14.0",
        "typing-extensions>=4.12",
        "bloqade-circuit[stim]~=0.16.1",
    )
    available = {
        "bloqade-lanes": releases("0.14.1", "1.0.0"),
        "typing-extensions": releases("4.12.0", "4.16.0"),
        "bloqade-circuit": releases("0.16.2"),
    }
    updated, changes, minor = updater.update_text(original, available.__getitem__)
    assert capsys.readouterr().out.splitlines() == [
        "bloqade-lanes>=0.14.0 already allows 0.14.1",
        "typing-extensions>=4.12 already allows 4.16.0",
    ]
    assert updated == original.replace("~=0.16.1", "~=0.16.2")
    assert changes == [("bloqade-circuit", "0.16.1", "0.16.2")]
    assert not minor


def test_short_minimum_compares_as_patch_zero(capsys):
    original = project("typing-extensions>=4.12")
    updated, changes, minor = updater.update_text(
        original, lambda _: releases("4.12.0", "4.13.0a1", "5.0.0")
    )
    assert capsys.readouterr().out == ""
    assert (updated, changes, minor) == (original, [], False)


def test_project_dependencies_are_supported():
    original = (SCRIPT.parents[2] / "pyproject.toml").read_text()
    assert updater.update_text(original, lambda _: {}) == (original, [], False)


@pytest.mark.parametrize(
    "constraint", [">=0.16.3,<0.17", ">=0.16.", "~=0.16", "==0.16.3"]
)
def test_unsupported_constraint_fails_loudly(constraint):
    with pytest.raises(ValueError, match="Unsupported direct dependency constraint"):
        updater.update_text(project(f"bloqade-analog{constraint}"), lambda _: {})
