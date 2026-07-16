#!/usr/bin/env python3
"""Scan versioned/untracked source and nested Git remotes without echoing secrets.

Findings intentionally contain only ``path:line:category``.  In particular,
neither the matching line nor the matched value is ever written to stdout or
stderr.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path

EXCLUDED_DIRECTORY_NAMES = {
    ".cache",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "checkpoints",
    "data",
    "dataset",
    "datasets",
    "model",
    "models",
    "results",
    "runs",
    "venv",
}
EXCLUDED_MODEL_SUFFIXES = {
    ".bin",
    ".ckpt",
    ".gguf",
    ".h5",
    ".onnx",
    ".pt",
    ".pth",
    ".safetensors",
}

# These expressions are deliberately kept separate from reporting.  Callers
# receive only a category; the matching group is used solely to recognize
# environment placeholders which are safe to keep in source.
LITERAL_API_KEY = re.compile(
    r"""(?ix)
    ["']? api[_-]?key ["']?
    \s* [:=] \s*
    ["'] (?P<value>[^"'\r\n]+) ["']
    """
)
SK_TOKEN = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}")
GITHUB_TOKEN = re.compile(r"(?<![A-Za-z0-9])(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")
CREDENTIALED_HTTP_URL = re.compile(r"https?://[^\s/@:]+(?::[^\s/@]+)?@[^\s/]+", re.IGNORECASE)

SAFE_LITERAL_VALUES = {
    "change-me",
    "changeme",
    "dummy",
    "example",
    "placeholder",
    "redacted",
    "test",
}


def _is_excluded(relative_path: Path) -> bool:
    parts = relative_path.parts
    if not parts:
        return False
    if relative_path.name == ".env" or relative_path.name.startswith(".env."):
        return True
    if any(part.lower() in EXCLUDED_DIRECTORY_NAMES for part in parts[:-1]):
        return True
    return relative_path.suffix.lower() in EXCLUDED_MODEL_SUFFIXES


def _worktree_files(root: Path) -> list[Path]:
    completed = subprocess.run(
        [
            "git",
            "-C",
            os.fspath(root),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if completed.returncode != 0:
        raise RuntimeError("git-ls-files-failed")

    files: list[Path] = []
    for raw_name in completed.stdout.split(b"\0"):
        if not raw_name:
            continue
        name = os.fsdecode(raw_name)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or _is_excluded(relative):
            continue
        candidate = root / relative
        if candidate.is_file():
            files.append(candidate)
    return files


def _nested_git_configs(root: Path) -> Iterator[Path]:
    """Yield root and nested ``.git/config`` files without walking .git data."""

    for directory, child_directories, _ in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        try:
            relative_directory = directory_path.relative_to(root)
        except ValueError:
            child_directories[:] = []
            continue

        child_directories[:] = sorted(
            child
            for child in child_directories
            if child != ".git"
            and child.lower() not in EXCLUDED_DIRECTORY_NAMES
            and not _is_excluded(relative_directory / child / "sentinel")
        )

        git_config = directory_path / ".git" / "config"
        if git_config.is_file():
            yield git_config


def _safe_literal(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in SAFE_LITERAL_VALUES:
        return True
    return (
        not normalized
        or normalized.startswith(("$", "${", "<"))
        or normalized.endswith(">")
        or "your_" in normalized
        or "your-" in normalized
    )


def _categories(line: str) -> Iterator[str]:
    for match in LITERAL_API_KEY.finditer(line):
        if not _safe_literal(match.group("value")):
            yield "literal-api-key"
            break
    if SK_TOKEN.search(line):
        yield "token-sk"
    if GITHUB_TOKEN.search(line):
        yield "token-github"
    if CREDENTIALED_HTTP_URL.search(line):
        yield "credentialed-remote"


def scan_file(path: Path, root: Path) -> Iterator[tuple[str, int, str]]:
    try:
        content = path.read_bytes()
    except OSError:
        return
    if b"\0" in content:
        return

    relative = path.relative_to(root).as_posix()
    for line_number, line in enumerate(content.decode("utf-8", errors="replace").splitlines(), 1):
        for category in _categories(line):
            yield relative, line_number, category


def scan(root: Path) -> list[tuple[str, int, str]]:
    tracked = _worktree_files(root)
    configs = list(_nested_git_configs(root))
    unique_paths = sorted({*tracked, *configs}, key=lambda path: path.relative_to(root).as_posix())
    findings = {finding for path in unique_paths for finding in scan_file(path, root)}
    return sorted(findings, key=lambda item: (item[0], item[1], item[2]))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scan tracked files and nested Git remotes for credentials.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Git worktree root (default: current directory)",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        print(".:0:scan-error")
        return 2
    try:
        findings = scan(root)
    except RuntimeError:
        print(".:0:scan-error")
        return 2

    for path, line_number, category in findings:
        print(f"{path}:{line_number}:{category}")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
