"""Task-visible repository views and target-file masking.

Architecture artifacts use :class:`SharedSafeRepository`, where every benchmark
target is an opaque path-only node.  Per-task fine retrieval uses
:class:`TaskVisibleRepository`, where the current target is replaced by its
prefix and every other file is read from the repository.  No suffix is stored in
either object.
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .types import CompletionTask

_DEFAULT_EXCLUDED_DIRECTORIES = frozenset(
    {".git", ".venv", "venv", "node_modules", "vendor", "dist", "build", "target"}
)


class OpaqueTargetError(PermissionError):
    """Raised when shared offline code attempts to inspect a benchmark target."""


def normalize_repository_path(value: str) -> str:
    value = value.replace("\\", "/")
    path = PurePosixPath(value)
    if path.is_absolute() or value.startswith("/") or ".." in path.parts:
        raise ValueError(f"unsafe repository path: {value!r}")
    while value.startswith("./"):
        value = value[2:]
    path = PurePosixPath(value)
    if (
        not value
        or path.parts[0].endswith(":")
        or path.as_posix() != value
        or any(ord(character) < 32 for character in value)
    ):
        raise ValueError(f"unsafe repository path: {value!r}")
    return path.as_posix()


def _source_suffix(language: str) -> str:
    return ".py" if language == "python" else ".java"


@dataclass(frozen=True, slots=True)
class RepositoryRevision:
    repository: str
    revision: str
    dirty: bool


def repository_revision(
    root: Path,
    repository: str,
    *,
    opaque_paths: Iterable[str] = (),
) -> RepositoryRevision:
    """Return an exact source snapshot key plus auditable Git state.

    Dirty repositories need more than a boolean in cache keys: two different
    worktree edits at the same commit must never share artifacts.  The digest is
    therefore computed from the source files actually consumed by ArchGen.  It
    is retained only as a one-way revision fingerprint; source bytes do not
    cross the task-view boundary.
    """

    head = "unversioned"
    dirty = False
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=normal"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        pass

    opaque = frozenset(normalize_repository_path(path) for path in opaque_paths)
    digest = hashlib.sha256()
    for path in sorted(
        candidate
        for candidate in root.rglob("*")
        if candidate.is_file()
        and not candidate.is_symlink()
        and candidate.suffix.lower() in {".py", ".pyi", ".java"}
        and not _DEFAULT_EXCLUDED_DIRECTORIES.intersection(candidate.relative_to(root).parts)
    ):
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        if relative in opaque:
            # Benchmark targets are path-only in the shared safety base.  A
            # cache fingerprint must not become a hidden full-file read path.
            digest.update(b"archgen:opaque-target:path-only")
            digest.update(b"\0")
            continue
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    revision = f"git:{head}:source-sha256:{digest.hexdigest()}"
    return RepositoryRevision(repository=repository, revision=revision, dirty=dirty)


class SharedSafeRepository:
    """Repository view used by reusable architecture recovery artifacts."""

    def __init__(
        self,
        root: Path,
        *,
        repository: str,
        language: str,
        opaque_paths: Iterable[str],
        excluded_directories: Iterable[str] = _DEFAULT_EXCLUDED_DIRECTORIES,
    ) -> None:
        if root.is_symlink():
            raise ValueError("repository root cannot be a symbolic link")
        self.root = root.resolve()
        self.repository = repository
        self.language = language.lower()
        self._opaque = frozenset(normalize_repository_path(p) for p in opaque_paths)
        self._excluded = frozenset(excluded_directories)
        if not self.root.is_dir():
            raise FileNotFoundError(self.root)

    @property
    def opaque_paths(self) -> frozenset[str]:
        return self._opaque

    def paths(self) -> tuple[str, ...]:
        suffix = _source_suffix(self.language)
        paths: list[str] = []
        for path in self.root.rglob(f"*{suffix}"):
            rel = path.relative_to(self.root)
            if any(part in self._excluded for part in rel.parts):
                continue
            if path.is_symlink() or not path.is_file():
                continue
            paths.append(rel.as_posix())
        return tuple(sorted(paths))

    def is_opaque(self, path: str) -> bool:
        return normalize_repository_path(path) in self._opaque

    def read_text(self, path: str) -> str:
        rel = normalize_repository_path(path)
        if rel not in self.paths():
            raise FileNotFoundError(rel)
        if rel in self._opaque:
            raise OpaqueTargetError(f"benchmark target is path-only in shared view: {rel}")
        full = (self.root / rel).resolve()
        if self.root not in full.parents:
            raise ValueError(f"path escapes repository: {rel}")
        return full.read_text(encoding="utf-8", errors="replace")

    def path_only_description(self, path: str) -> str:
        rel = normalize_repository_path(path)
        if rel not in self.paths():
            raise FileNotFoundError(rel)
        return f"Benchmark target path (content intentionally withheld): {rel}"

    def revision(self) -> RepositoryRevision:
        return repository_revision(self.root, self.repository, opaque_paths=self._opaque)


class TaskVisibleRepository:
    """Per-task view exposing the current target as prefix-only content."""

    def __init__(self, base: SharedSafeRepository, task: CompletionTask) -> None:
        if task.repository != base.repository:
            raise ValueError("task and repository do not match")
        if task.language != base.language:
            raise ValueError("task and repository language do not match")
        self._base = base
        self._task = task
        self.root = base.root
        self.repository = base.repository
        self.language = base.language
        self._revision: RepositoryRevision | None = None

    @property
    def target_path(self) -> str:
        return self._task.file_path

    def paths(self) -> tuple[str, ...]:
        paths = set(self._base.paths())
        paths.add(self.target_path)
        return tuple(sorted(paths))

    def read_text(self, path: str) -> str:
        rel = normalize_repository_path(path)
        if rel not in self.paths():
            raise FileNotFoundError(rel)
        if rel == self.target_path:
            return self._task.cursor_prefix if self._task.cursor_prefix is not None else self._task.prefix
        # Fine-grained indexes are file-sharded.  Other files may be reused;
        # only the current target shard is replaced with the prefix overlay.
        full = (self.root / rel).resolve()
        if self.root not in full.parents:
            raise ValueError(f"path escapes repository: {rel}")
        return full.read_text(encoding="utf-8", errors="replace")

    def non_target_paths(self) -> tuple[str, ...]:
        return tuple(path for path in self.paths() if path != self.target_path)

    def revision(self) -> RepositoryRevision:
        """Fingerprint exactly the source capability visible to this task.

        Unlike shared architecture recovery, fine retrieval may inspect other
        benchmark targets when they are ordinary non-current files.  Only the
        current target remains path-only, so a task revision must include all
        those other files while still never opening the current suffix.
        """

        if self._revision is None:
            self._revision = repository_revision(
                self.root,
                self.repository,
                opaque_paths=(self.target_path,),
            )
        return self._revision

    def view_hash(self) -> str:
        digest = hashlib.sha256()
        revision = self.revision()
        digest.update(revision.revision.encode())
        digest.update(self._task.task_id.encode())
        digest.update(self.target_path.encode())
        visible_prefix = self._task.cursor_prefix if self._task.cursor_prefix is not None else self._task.prefix
        digest.update(visible_prefix.encode())
        return digest.hexdigest()

    def shard_key(self, path: str, *, tool_version: str, config_hash: str) -> str:
        rel = normalize_repository_path(path)
        digest = hashlib.sha256()
        digest.update(self.revision().revision.encode())
        digest.update(rel.encode())
        digest.update(tool_version.encode())
        digest.update(config_hash.encode())
        if rel == self.target_path:
            digest.update(self.view_hash().encode())
        return digest.hexdigest()
