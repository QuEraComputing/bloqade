"""Tests for the daily direct-dependency updater."""

import importlib.util
import subprocess
import sys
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


def test_patch_only_bumps_bloqade_once_and_queues_the_next_patch():
    original = project("bloqade-analog==0.16.3")
    updated, changes, minor = updater.update_text(
        original,
        lambda _: releases("0.16.4", "0.16.8", "0.17.0rc1", "1.0.0"),
        base=updater.Snapshot((0, 35, 0), {"bloqade-analog": (0, 16, 3)}),
    )
    assert '"bloqade-analog==0.16.4"' in updated
    assert 'version = "0.35.1-dev"' in updated
    assert changes == [("bloqade-analog", "0.16.3", "0.16.4")]
    assert not minor


def test_multiple_updates_bump_bloqade_once():
    original = project(
        "bloqade-circuit[stim]==0.14.1",
        "bloqade-analog==0.16.3",
        "ppvm @ git+https://github.com/QuEraComputing/ppvm.git@main#subdirectory=ppvm-python",
    )
    available = {
        "bloqade-circuit": releases("0.14.4", "0.15.2", "0.16.0", yanked=("0.14.4",)),
        "bloqade-analog": releases("0.16.8"),
    }
    updated, changes, minor = updater.update_text(
        original,
        available.__getitem__,
        base=updater.Snapshot(
            (0, 35, 0),
            {
                "bloqade-circuit": (0, 14, 1),
                "bloqade-analog": (0, 16, 3),
            },
        ),
    )
    assert '"bloqade-circuit[stim]==0.15.2"' in updated
    assert '"bloqade-analog==0.16.8"' in updated
    assert "ppvm @ git+" in updated
    assert 'version = "0.36.0-dev"' in updated
    assert len(changes) == 2
    assert minor


def test_no_change_is_idempotent():
    original = project("bloqade-analog==0.16.8")
    updated, changes, minor = updater.update_text(
        original,
        lambda _: releases("0.16.8", "0.17.0.dev1", "1.0.0"),
        base=updater.Snapshot((0, 35, 0), {"bloqade-analog": (0, 16, 8)}),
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

    base = updater.Snapshot(
        updater.project_version(original),
        {
            m["name"]: updater.version_tuple(m["version"])
            for m in updater.sdk_pins(original)
        },
    )
    updated, changes, minor = updater.update_text(original, fetch, base=base)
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
        updater.update_text(
            original, pytest.fail, base=updater.Snapshot((0, 35, 0), {})
        )


def test_external_requirements_are_unchanged():
    original = project("numpy>=2.2.6", "scipy~=1.15.3", "other==1.2.3")
    assert updater.update_text(
        original, pytest.fail, base=updater.Snapshot((0, 35, 0), {})
    ) == (original, [], False)


@pytest.mark.parametrize(
    "current,next_pin,expected",
    [
        ("0.39.0", "0.14.1", "0.39.1"),
        ("0.39.2", "0.15.0", "0.40.0"),
        ("0.39.1-dev", "0.14.1", "0.39.1-dev"),
        ("0.40.0-dev", "0.14.1", "0.40.0-dev"),
        ("0.40.0-dev", "0.15.0", "0.40.0-dev"),
        ("0.40.0.dev0", "0.15.0", "0.40.0.dev0"),
    ],
)
def test_reuse_planned_version_if_large_enough(current, next_pin, expected):
    text = project("bloqade-lanes==0.14.0", version=current)
    base = updater.Snapshot((0, 39, 0), {"bloqade-lanes": (0, 14, 0)})
    updated, _, _ = updater.update_text(text, lambda _: releases(next_pin), base=base)
    assert f'version = "{expected}"' in updated


def test_one_unreleased_pin_per_component_then_continue_after_tag():
    text = project("kirin-toolchain==0.23.0", version="0.39.0")
    base = updater.Snapshot((0, 39, 0), {"kirin-toolchain": (0, 23, 0)})
    available = releases("0.23.3", "0.23.1", "0.24.0", "0.23.2", yanked=("0.23.2",))
    first, changes, _ = updater.update_text(text, lambda _: available, base=base)
    assert changes == [("kirin-toolchain", "0.23.0", "0.23.1")]
    assert updater.update_text(first, pytest.fail, base=base) == (first, [], False)

    released = updater.Snapshot((0, 39, 1), {"kirin-toolchain": (0, 23, 1)})
    second, changes, _ = updater.update_text(first, lambda _: available, base=released)
    assert changes == [("kirin-toolchain", "0.23.1", "0.23.3")]
    assert 'version = "0.39.2"' in second


def test_tag_checks_use_previous_release_on_the_same_branch_line(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "--quiet")
    for tag, pin in [
        ("v0.38.1", "0.13.1"),
        ("v0.39.0", "0.14.0"),
        ("v0.40.0rc1", "0.15.0"),
        ("docs-archive-2026", "0.16.0"),
    ]:
        (tmp_path / "uv.lock").write_text(
            f'[[package]]\nname = "bloqade-lanes"\nversion = "{pin}"\n'
        )
        git("add", "uv.lock")
        git(
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-m",
            tag,
        )
        git("tag", tag)

    def check(*args, sdk, pin, error=""):
        (tmp_path / "pyproject.toml").write_text(
            project(f"bloqade-lanes=={pin}", version=sdk)
        )
        result = subprocess.run(
            [sys.executable, SCRIPT, "--check", *args],
            cwd=tmp_path,
            text=True,
            capture_output=True,
        )
        if error:
            assert result.returncode != 0
            assert error in result.stderr
        else:
            assert result.returncode == 0, result.stderr

    check("--base-branch", "main", sdk="0.39.0", pin="0.14.1", error=">= 0.39.1")
    check("--base-branch", "main", sdk="0.39.1", pin="0.15.0", error=">= 0.40.0")
    check("--base-branch", "main", sdk="0.40.0-dev", pin="0.15.0")
    check("--base-branch", "release-0-38", sdk="0.38.2", pin="0.13.2")
    check("--release-tag", "v0.38.2", sdk="0.38.2", pin="0.13.2")
    check("--release-tag", "v0.38.2", sdk="0.38.2", pin="0.14.0", error=">= 0.39.0")
    check("--release-tag", "v0.39.0", sdk="0.39.0", pin="0.14.0")
    check("--release-tag", "v0.39.1", sdk="0.39.0", pin="0.14.1", error="must match")
    check(
        "--release-tag", "v0.39.1", sdk="0.39.1-dev", pin="0.14.1", error="must match"
    )


def test_allow_other_updates_while_a_component_awaits_release():
    base = updater.Snapshot(
        (0, 39, 0),
        {"kirin-toolchain": (0, 23, 0), "bloqade-circuit": (0, 16, 1)},
    )
    text = project(
        "kirin-toolchain==0.23.1",
        "bloqade-circuit==0.16.1",
        version="0.39.1-dev",
    )
    available = {"bloqade-circuit": releases("0.17.0")}
    updated, changes, _ = updater.update_text(text, available.__getitem__, base=base)
    assert changes == [("bloqade-circuit", "0.16.1", "0.17.0")]
    assert 'version = "0.40.0-dev"' in updated


def test_maintenance_patch_can_be_picked_up_on_main():
    text = project("bloqade-lanes==0.14.0", version="0.40.0-dev")
    base = updater.Snapshot((0, 39, 1), {"bloqade-lanes": (0, 14, 1)})
    updated, changes, _ = updater.update_text(
        text, lambda _: releases("0.14.1", "0.14.2"), base=base
    )
    assert changes == [("bloqade-lanes", "0.14.0", "0.14.1")]
    assert 'version = "0.40.0-dev"' in updated
