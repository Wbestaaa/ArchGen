#!/usr/bin/env python3
"""Verify exact ArchGen dependency profiles without installing packages."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from archgen.dependency_lock import DependencyLockError, load_dependency_lock_manifest, verify_dependency_lock


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root containing dependency-lock.json (default: script parent).",
    )
    parser.add_argument(
        "--manifest",
        default="dependency-lock.json",
        help="Project-relative dependency lock manifest path.",
    )
    parser.add_argument(
        "--profile",
        action="append",
        dest="profiles",
        help="Profile to verify; repeat for multiple profiles. Defaults to manifest default_profiles.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = args.project_root.resolve()
    try:
        manifest = load_dependency_lock_manifest(root, args.manifest)
        profiles = tuple(args.profiles) if args.profiles is not None else manifest.default_profiles
        errors = verify_dependency_lock(root, manifest_path=args.manifest, profiles=profiles)
    except DependencyLockError as lock_error:
        print(f"dependency lock is invalid: {lock_error}", file=sys.stderr)
        return 2
    if errors:
        for violation in errors:
            print(violation, file=sys.stderr)
        return 1
    print(f"dependency lock is valid for profiles: {', '.join(profiles)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
