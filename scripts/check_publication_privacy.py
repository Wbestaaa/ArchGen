#!/usr/bin/env python3
"""Reject machine-specific home-directory paths in tracked text files.

The replication archive is built from Git-tracked files only.  This check is
therefore intentionally scoped to the tracked publication surface; ignored
datasets, model trees, virtual environments, credentials, and raw runs are not
opened.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Finding:
    path: str
    line: int
    kind: str


_SLASH = "/"
_LINUX_HOME_PREFIX = _SLASH + "home" + _SLASH
_MACOS_HOME_PREFIX = _SLASH + "Users" + _SLASH
_ROOT_HOME_PREFIX = _SLASH + "root" + _SLASH
_PATH_COMPONENT = r"[^\\/<>{}\s]+"
_PATTERNS = (
    (
        "Linux home path",
        re.compile(re.escape(_LINUX_HOME_PREFIX) + _PATH_COMPONENT + _SLASH),
    ),
    (
        "macOS home path",
        re.compile(re.escape(_MACOS_HOME_PREFIX) + _PATH_COMPONENT + _SLASH),
    ),
    ("root home path", re.compile(re.escape(_ROOT_HOME_PREFIX))),
    (
        "Windows user path",
        re.compile(r"[A-Za-z]:[\\/]Users[\\/]" + _PATH_COMPONENT + r"[\\/]"),
    ),
    (
        "local file URI",
        re.compile(
            "file:"
            + _SLASH * 2
            + r"(?:localhost)?/"
            + r"(?:home|Users)/"
            + _PATH_COMPONENT
            + _SLASH
        ),
    ),
)


def tracked_files(root: Path) -> tuple[Path, ...]:
    completed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    return tuple(root / raw.decode("utf-8") for raw in completed.stdout.split(b"\0") if raw)


def scan_tracked_files(root: Path) -> tuple[Finding, ...]:
    findings: list[Finding] = []
    for path in tracked_files(root):
        if not path.is_file() or path.is_symlink():
            continue
        raw = path.read_bytes()
        if b"\0" in raw:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        relative = path.relative_to(root).as_posix()
        for line_number, line in enumerate(text.splitlines(), start=1):
            for kind, pattern in _PATTERNS:
                if pattern.search(line):
                    findings.append(Finding(relative, line_number, kind))
    return tuple(findings)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scan Git-tracked text files for machine-specific home paths."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Git worktree root")
    args = parser.parse_args()
    root = args.root.resolve()
    findings = scan_tracked_files(root)
    for finding in findings:
        print(f"{finding.path}:{finding.line}: {finding.kind}")
    if findings:
        print(f"publication privacy scan failed with {len(findings)} finding(s)")
        return 1
    print("publication privacy scan passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
