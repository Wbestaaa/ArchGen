"""Fail-closed classification for ignored files that can change execution.

Git deliberately omits ignored files from ordinary worktree status.  That is
useful for checkpoints and caches, but an ignored source file, native module,
or executable can shadow the reviewed checkout.  The helpers in this module
classify only execution-bearing files so normal model/data resources remain
usable without weakening the source provenance gate.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path, PurePosixPath

_NON_SOURCE_ENVIRONMENT_PARTS = frozenset(
    {
        ".mypy_cache",
        ".nox",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "node_modules",
        "venv",
    }
)
_EXECUTABLE_SUFFIXES = frozenset(
    {
        ".bash",
        ".bat",
        ".c",
        ".cc",
        ".class",
        ".cmd",
        ".com",
        ".cpp",
        ".csh",
        ".cxx",
        ".dll",
        ".dylib",
        ".exe",
        ".fish",
        ".go",
        ".groovy",
        ".h",
        ".hpp",
        ".jar",
        ".java",
        ".js",
        ".kt",
        ".kts",
        ".mjs",
        ".phtml",
        ".pl",
        ".ps1",
        ".py",
        ".pyc",
        ".pyd",
        ".pyi",
        ".pyo",
        ".pyw",
        ".rb",
        ".rs",
        ".scala",
        ".sh",
        ".so",
        ".zsh",
    }
)
_EXECUTION_CONTROL_FILES = frozenset(
    {
        "pyproject.toml",
        "setup.cfg",
        "setup.py",
        "sitecustomize.py",
        "usercustomize.py",
    }
)


def execution_affecting_ignored_paths(
    checkout: Path,
    relative_paths: Iterable[str],
    *,
    excluded_top_levels: Iterable[str] = (),
    source_top_levels: Iterable[str] = (),
    allowed_paths: Iterable[str] = (),
) -> tuple[str, ...]:
    """Return stable ignored paths capable of changing reviewed execution.

    ``relative_paths`` must be the NUL-delimited results of ``git ls-files``
    decoded by the caller.  Known external-resource roots can be excluded for
    the main repository, while source roots are treated strictly even when an
    unusual file extension is used.  Cache and virtual-environment trees are
    never treated as checkout source; their package identities are verified by
    the separate dependency lock.
    """

    excluded = frozenset(excluded_top_levels)
    source_roots = frozenset(source_top_levels)
    allowed = frozenset(allowed_paths)
    polluted: list[str] = []
    for raw in relative_paths:
        if not raw:
            continue
        if "\x00" in raw or "\\" in raw:
            raise ValueError("Git returned a non-normalized ignored path")
        relative = PurePosixPath(raw)
        if (
            relative.is_absolute()
            or not relative.parts
            or any(part in {"", ".", ".."} for part in relative.parts)
        ):
            raise ValueError("Git returned a non-normalized ignored path")
        normalized = relative.as_posix()
        if normalized in allowed or relative.parts[0] in excluded:
            continue
        if _NON_SOURCE_ENVIRONMENT_PARTS.intersection(relative.parts) or any(
            part.endswith((".dist-info", ".egg-info")) for part in relative.parts
        ):
            continue

        candidate = checkout.joinpath(*relative.parts)
        try:
            metadata = candidate.lstat()
        except OSError as error:
            raise ValueError("an ignored checkout path changed during verification") from error
        suffix = candidate.suffix.lower()
        if (
            relative.parts[0] in source_roots
            or candidate.is_symlink()
            or suffix in _EXECUTABLE_SUFFIXES
            or candidate.name.lower() in _EXECUTION_CONTROL_FILES
            or metadata.st_mode & 0o111
        ):
            polluted.append(normalized)
    return tuple(sorted(polluted))
