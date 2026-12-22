#!/usr/bin/env python3
"""file-only version bumper for VERSION (defaults to minor bump: X.Y.Z -> X.(Y+1).0, no git mutations)."""

import argparse
import pathlib
import re
import sys

SEMVER_RE = re.compile(r"^([0-9]+)\.([0-9]+)\.([0-9]+)$")


def compute_next_version(current: str, level: str, explicit: str | None) -> str:
    """compute target X.Y.Z version from current version, level (minor default), or explicit."""
    if explicit:
        clean = explicit.lstrip("v")
        if not SEMVER_RE.match(clean):
            raise ValueError(f"invalid version {explicit!r}; expected X.Y.Z")
        return clean
    m = SEMVER_RE.match(current)
    if not m:
        raise ValueError(f"cannot parse current version {current!r}")
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError(f"unknown level {level!r}; expected patch, minor, or major")


def bump_version_file(root: pathlib.Path, level: str, explicit: str | None) -> tuple[str, str]:
    """bump plain VERSION file in root."""
    path = root / "VERSION"
    old_ver = path.read_text(encoding="utf-8").strip().lstrip("v")
    new_ver = compute_next_version(old_ver, level, explicit)
    path.write_text(f"{new_ver}\n", encoding="utf-8")
    return old_ver, new_ver


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="bump VERSION (file-only, no git mutations).")
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent)
    parser.add_argument("--level", choices=("patch", "minor", "major"), default="minor")
    parser.add_argument("--version", default=None, help="explicit target version X.Y.Z")
    args = parser.parse_args(argv)
    old_v, new_v = bump_version_file(args.root.resolve(), args.level, args.version)
    print(f"bumped version: {old_v} -> {new_v}")
    print("next steps (after reviewing git diff and running make precommit):")
    print(f'  git commit -am "release v{new_v}" && git tag v{new_v} && git push && git push origin v{new_v}')
    return 0


if __name__ == "__main__":
    sys.exit(main())
