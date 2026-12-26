"""Validate QuEra SDK pins and queue the next stable release of each package.

The daily updater advances each dependency by at most one published version.
A merged pin waits for an SDK release before the same package advances again.
Major dependency upgrades and publishing an SDK tag remain manual.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import NamedTuple
from urllib.request import Request, urlopen

import tomllib

SDK_NAME = re.compile(r"\s*(?:bloqade[-_.]|kirin[-_.]+toolchain\b)", re.IGNORECASE)
PIN = re.compile(
    r"\s*(?P<name>[A-Za-z0-9_.-]+)(?:\[[^]]+\])?\s*==\s*(?P<version>\d+\.\d+\.\d+)\s*"
)
VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
PROJECT_VERSION = re.compile(
    r'(?m)^(version\s*=\s*")(?P<version>\d+\.\d+\.\d+)(?:[^"\n]*)"$'
)
Version = tuple[int, int, int]


class Snapshot(NamedTuple):
    version: Version
    pins: dict[str, Version]


def version_tuple(value: str) -> Version | None:
    match = VERSION.fullmatch(value)
    if match:
        return int(match[1]), int(match[2]), int(match[3])
    return None


def version_string(version: Version) -> str:
    return ".".join(map(str, version))


def normalized_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def next_compatible_release(
    releases: dict[str, list[dict]], current: Version
) -> Version | None:
    """Return the first newer non-yanked stable version in the same major series."""
    candidates = (
        parsed
        for name, files in releases.items()
        if (parsed := version_tuple(name)) is not None
        and parsed[0] == current[0]
        and parsed > current
        and any(not file.get("yanked", False) for file in files)
    )
    return min(candidates, default=None)


def fetch_releases(name: str) -> dict[str, list[dict]]:
    request = Request(
        f"https://pypi.org/pypi/{normalized_name(name)}/json",
        headers={"User-Agent": "bloqade-dependency-updater/1.0"},
    )
    with urlopen(request, timeout=30) as response:
        return json.load(response)["releases"]


def sdk_pins(text: str) -> list[re.Match[str]]:
    """Validate every SDK pin before looking up any new releases on PyPI."""
    pins = []
    for requirement in tomllib.loads(text)["project"]["dependencies"]:
        if not SDK_NAME.match(requirement):
            continue
        match = PIN.fullmatch(requirement)
        if not match:
            raise ValueError(f"Expected an exact SDK pin (==X.Y.Z) for {requirement!r}")
        pins.append(match)
    return pins


def release_snapshot(
    *, branch: str = "main", before: Version | None = None
) -> Snapshot:
    """Use the highest applicable stable tag, including tags on sibling branches.

    A maintenance PR targets its own release line. A tag build compares with
    the previous stable tag, including a preceding minor for a new line.
    Older SDK releases used ranges, so read their resolved versions from uv.lock.
    """
    match = re.fullmatch(r"release-(\d+)-(\d+)", branch)
    line = (int(match[1]), int(match[2])) if match else None
    tags = subprocess.check_output(["git", "tag", "--list", "v*"], text=True)
    versions = [
        v
        for tag in tags.splitlines()
        if (v := version_tuple(tag[1:])) is not None
        and (before is None or v < before)
        and (line is None or v[:2] <= line)
    ]
    if not versions:
        raise ValueError("No preceding SDK release found. Fetch stable vX.Y.Z tags.")
    version = max(versions)
    tag = f"v{version_string(version)}"
    lock = subprocess.check_output(
        ["git", "show", f"refs/tags/{tag}:uv.lock"], text=True
    )
    pins = {}
    for package in tomllib.loads(lock)["package"]:
        name = normalized_name(package["name"])
        if not SDK_NAME.match(name):
            continue
        resolved = version_tuple(package["version"])
        if resolved is None or (name in pins and pins[name] != resolved):
            raise ValueError(f"Expected one stable version of {name} in {tag}/uv.lock")
        pins[name] = resolved
    return Snapshot(version, pins)


def minimum_sdk(text: str, base: Snapshot) -> Version:
    """Determine the minimum release for all changed pins as a single set."""
    major, minor, patch = base.version
    target = base.version
    for match in sdk_pins(text):
        old = base.pins.get(normalized_name(match["name"]))
        new = version_tuple(match["version"])
        assert new is not None
        if old is None or new <= old:
            continue
        if new[:2] != old[:2]:
            return major, minor + 1, 0
        target = (major, minor, patch + 1)
    return target


def project_version(text: str) -> Version:
    match = PROJECT_VERSION.search(text)
    if not match:
        raise ValueError("Could not find the Bloqade project version")
    version = version_tuple(match["version"])
    assert version is not None
    return version


def validate_target(text: str, base: Snapshot) -> None:
    minimum = minimum_sdk(text, base)
    if project_version(text) < minimum:
        raise ValueError(
            f"SDK pins relative to v{version_string(base.version)} "
            f"require Bloqade >= {version_string(minimum)}"
        )


def update_text(
    text: str, release_fetcher=fetch_releases, *, base: Snapshot
) -> tuple[str, list[tuple[str, str, str]], bool]:
    changes: list[tuple[str, str, str]] = []
    minor_bump = False

    for match in sdk_pins(text):
        requirement = match.string
        name, current_str = match.group("name", "version")
        current = version_tuple(current_str)
        assert current is not None
        published = base.pins.get(normalized_name(name))
        if published is None or current > published:
            print(f"{name} {current_str} is awaiting an SDK release")
            continue
        candidate = next_compatible_release(release_fetcher(name), current)
        if candidate is None:
            continue

        new_str = version_string(candidate)
        start, end = match.span("version")
        replacement = requirement[:start] + new_str + requirement[end:]
        old_toml, new_toml = json.dumps(requirement), json.dumps(replacement)
        if text.count(old_toml) != 1:
            raise ValueError(
                f"Could not uniquely find {requirement!r} in pyproject.toml"
            )
        text = text.replace(old_toml, new_toml, 1)
        changes.append((name, current_str, new_str))
        minor_bump |= candidate[1] > current[1]

    if changes:
        # Main may already target the next minor. Keep its development suffix.
        minimum = minimum_sdk(text, base)
        if project_version(text) < minimum:
            match = PROJECT_VERSION.search(text)
            assert match is not None
            start, end = match.span("version")
            text = text[:start] + version_string(minimum) + text[end:]
    validate_target(text, base)
    return text, changes, minor_bump


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pr-body", type=Path)
    mode.add_argument("--check", action="store_true", help="Validate SDK pins offline")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--base-branch", help="Validate against the latest release on this line"
    )
    comparison.add_argument(
        "--release-tag", help="Check version and pins before publishing vX.Y.Z"
    )
    args = parser.parse_args()
    if (args.base_branch or args.release_tag) and not args.check:
        parser.error("Use --check when validating a branch or tag")

    original = args.pyproject.read_text()
    try:
        sdk_pins(original)
        if args.check:
            if args.release_tag:
                tag = args.release_tag
                version = tomllib.loads(original)["project"]["version"]
                if not version_tuple(version) or tag != f"v{version}":
                    raise ValueError(
                        f"Release tag {tag} must match stable project version {version}"
                    )
                validate_target(
                    original, release_snapshot(before=version_tuple(version))
                )
            elif args.base_branch:
                validate_target(original, release_snapshot(branch=args.base_branch))
            return
        base = release_snapshot()
        updated, changes, minor_bump = update_text(original, base=base)
    except ValueError as error:
        parser.error(str(error))

    if updated != original:
        args.pyproject.write_text(updated)

    for name, old, new in changes:
        print(f"{name}: {old} -> {new}")
    if not changes:
        print("No eligible PyPI patch or minor releases")

    if args.pr_body and changes:
        target = tomllib.loads(updated)["project"]["version"]
        level = "minor" if minor_bump else "patch"
        lines = [
            "## Automated direct-dependency updates",
            "",
            *[f"- `{name}`: `{old}` → `{new}`" for name, old, new in changes],
            "",
            f"These updates require at least a **{level}** increment from "
            f"Bloqade `{version_string(base.version)}`. The planned SDK version is `{target}`.",
            "",
            "The updater takes the next stable release of each package. "
            "Further updates to that package wait until its pin ships in a tagged SDK release.",
            "",
            "The `uv.lock` file and CI checks are included for compatibility review.",
            "Third-party requirements are unchanged.",
        ]
        args.pr_body.write_text("\n".join(lines) + "\n")

    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a") as stream:
            stream.write(f"changed={'true' if changes else 'false'}\n")


if __name__ == "__main__":
    main()
