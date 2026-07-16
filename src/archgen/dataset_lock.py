"""Content-addressed locks for external CrossCodeEval snapshots.

The task JSONL and repository trees are external inputs, so a Git commit alone
cannot identify the dataset used by an experiment.  This module builds a
canonical, language-specific manifest from exactly the repositories referenced
by the task file.  File mtimes, owners and permission bits are deliberately
excluded; regular-file bytes, relative paths and symbolic-link targets are
included.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .datasets import DatasetRecord, load_crosscodeeval

DATASET_LOCK_SCHEMA = "archgen.dataset-source-lock/v1"
DATASET_SOURCE_REVISION_PREFIX = "crosscodeeval-content-sha256:"
DEFAULT_DATASET_LOCK_PATH = "dataset-lock.json"


class DatasetLockError(ValueError):
    """The external dataset is unsafe, incomplete, changed or incorrectly locked."""


@dataclass(frozen=True, slots=True)
class VerifiedDatasetSource:
    """Evidence returned after the lock and every referenced byte are checked."""

    source_revision: str
    lock_path: str
    lock_sha256: str
    task_sha256: str
    task_count: int
    repository_count: int
    entry: Mapping[str, Any]


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_file(path: Path) -> tuple[str, int]:
    """Hash one stable regular file without following a last-component link."""

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise DatasetLockError(f"cannot safely open dataset file: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise DatasetLockError(f"dataset input is not a regular file: {path}")
        digest = hashlib.sha256()
        size = 0
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
        after = os.fstat(descriptor)
        identity_before = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        if identity_before != identity_after or size != before.st_size:
            raise DatasetLockError(f"dataset file changed while it was being hashed: {path}")
        return digest.hexdigest(), size
    finally:
        os.close(descriptor)


def _safe_project_path(project_root: Path, value: str, *, directory: bool) -> Path:
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise DatasetLockError(f"dataset path must be a normalized project-relative POSIX path: {value!r}")
    root = project_root.resolve()
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise DatasetLockError(f"dataset path cannot traverse a symbolic link: {value!r}")
    if directory and not current.is_dir():
        raise DatasetLockError(f"dataset directory does not exist: {value}")
    if not directory and not current.is_file():
        raise DatasetLockError(f"dataset file does not exist: {value}")
    try:
        current.resolve(strict=True).relative_to(root)
    except (OSError, ValueError) as error:
        raise DatasetLockError(f"dataset path escapes the project root: {value!r}") from error
    return current


def _repository_name(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or len(path.parts) != 1
        or path.as_posix() != value
        or value in {".", ".."}
        or any(ord(character) < 32 for character in value)
    ):
        raise DatasetLockError(f"unsafe repository name in task data: {value!r}")
    return value


def _tree_rows(root: Path) -> tuple[list[dict[str, Any]], int, int, int]:
    rows: list[dict[str, Any]] = []
    regular_files = 0
    symbolic_links = 0
    total_bytes = 0

    def visit(directory: Path, prefix: PurePosixPath | None = None) -> None:
        nonlocal regular_files, symbolic_links, total_bytes
        try:
            with os.scandir(directory) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name)
        except OSError as error:
            raise DatasetLockError(f"cannot scan repository directory: {directory}") from error
        for entry in entries:
            relative = PurePosixPath(entry.name) if prefix is None else prefix / entry.name
            relative_text = relative.as_posix()
            try:
                metadata = entry.stat(follow_symlinks=False)
            except OSError as error:
                raise DatasetLockError(f"cannot inspect repository entry: {relative_text}") from error
            mode = metadata.st_mode
            entry_path = Path(entry.path)
            if stat.S_ISDIR(mode):
                visit(entry_path, relative)
            elif stat.S_ISREG(mode):
                digest, size = _sha256_file(entry_path)
                rows.append(
                    {
                        "path": relative_text,
                        "sha256": digest,
                        "size": size,
                        "type": "file",
                    }
                )
                regular_files += 1
                total_bytes += size
            elif stat.S_ISLNK(mode):
                try:
                    target = os.readlink(entry_path)
                except OSError as error:
                    raise DatasetLockError(f"cannot read repository symbolic link: {relative_text}") from error
                rows.append({"path": relative_text, "target": target, "type": "symlink"})
                symbolic_links += 1
            else:
                raise DatasetLockError(f"repository contains a special filesystem entry: {relative_text}")

    visit(root)
    rows.sort(key=lambda row: str(row["path"]))
    return rows, regular_files, symbolic_links, total_bytes


def repository_tree_lock(root: Path, name: str) -> dict[str, Any]:
    if root.is_symlink() or not root.is_dir():
        raise DatasetLockError(f"referenced repository is missing or is a symbolic link: {name}")
    rows, regular_files, symbolic_links, total_bytes = _tree_rows(root)
    digest = hashlib.sha256()
    digest.update(b"archgen.dataset-repository-tree.v1\n")
    for row in rows:
        digest.update(canonical_json_bytes(row))
        digest.update(b"\n")
    return {
        "bytes": total_bytes,
        "name": name,
        "regular_files": regular_files,
        "symbolic_links": symbolic_links,
        "tree_sha256": digest.hexdigest(),
    }


def _entry_without_revision(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in entry.items() if key != "source_revision"}


def source_revision_for_entry(entry: Mapping[str, Any]) -> str:
    digest = hashlib.sha256(canonical_json_bytes(_entry_without_revision(entry))).hexdigest()
    return f"{DATASET_SOURCE_REVISION_PREFIX}{digest}"


def _nonnegative_integer(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise DatasetLockError(f"{label} must be a non-negative integer")
    return value


def _normalized_relative_path(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise DatasetLockError(f"{label} must be text")
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise DatasetLockError(f"{label} must be a normalized project-relative POSIX path")
    return value


def validate_dataset_source_entry(entry: Mapping[str, Any]) -> str:
    """Validate one embedded lock entry and return its canonical revision."""

    required = {
        "language",
        "name",
        "repositories",
        "repositories_root",
        "repository_count",
        "source_revision",
        "task_bytes",
        "task_count",
        "task_file",
        "task_sha256",
    }
    if set(entry) != required:
        raise DatasetLockError("dataset source-lock entry has an invalid shape")
    if entry["language"] not in {"python", "java"} or entry["name"] != "crosscodeeval":
        raise DatasetLockError("dataset source-lock entry has an unsupported identity")
    _normalized_relative_path(entry["task_file"], "task_file")
    _normalized_relative_path(entry["repositories_root"], "repositories_root")
    _nonnegative_integer(entry["task_bytes"], "task_bytes")
    task_count = _nonnegative_integer(entry["task_count"], "task_count")
    if task_count <= 0:
        raise DatasetLockError("task_count must be positive")
    if not isinstance(entry["task_sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", entry["task_sha256"]) is None:
        raise DatasetLockError("task_sha256 must be a lowercase SHA-256 digest")
    repositories = entry["repositories"]
    if not isinstance(repositories, list):
        raise DatasetLockError("repositories must be a list")
    repository_count = _nonnegative_integer(entry["repository_count"], "repository_count")
    if repository_count != len(repositories):
        raise DatasetLockError("repository_count does not match repositories")
    names: list[str] = []
    repository_keys = {"bytes", "name", "regular_files", "symbolic_links", "tree_sha256"}
    for row in repositories:
        if not isinstance(row, Mapping) or set(row) != repository_keys:
            raise DatasetLockError("repository tree lock has an invalid shape")
        name = _repository_name(row["name"]) if isinstance(row["name"], str) else ""
        if not name:
            raise DatasetLockError("repository tree lock has an invalid name")
        names.append(name)
        _nonnegative_integer(row["bytes"], f"{name}:bytes")
        _nonnegative_integer(row["regular_files"], f"{name}:regular_files")
        _nonnegative_integer(row["symbolic_links"], f"{name}:symbolic_links")
        if not isinstance(row["tree_sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", row["tree_sha256"]) is None:
            raise DatasetLockError(f"{name}:tree_sha256 must be a lowercase SHA-256 digest")
    if names != sorted(set(names)):
        raise DatasetLockError("repository tree locks must have unique names in sorted order")
    observed_revision = source_revision_for_entry(entry)
    if entry["source_revision"] != observed_revision:
        raise DatasetLockError("dataset source_revision does not match its canonical manifest")
    return observed_revision


def build_dataset_source_entry(
    *,
    project_root: Path,
    language: str,
    task_file: str,
    repositories_root: str,
    expected_tasks: int,
    records: Sequence[DatasetRecord] | None = None,
) -> dict[str, Any]:
    if language not in {"python", "java"}:
        raise DatasetLockError(f"unsupported dataset language: {language!r}")
    if not isinstance(expected_tasks, int) or isinstance(expected_tasks, bool) or expected_tasks <= 0:
        raise DatasetLockError("expected_tasks must be a positive integer")
    task_path = _safe_project_path(project_root, task_file, directory=False)
    repository_root = _safe_project_path(project_root, repositories_root, directory=True)
    materialized = list(records) if records is not None else load_crosscodeeval(task_path, language=language)
    if len(materialized) != expected_tasks:
        raise DatasetLockError(
            f"{language} task count does not match the declared protocol: "
            f"{len(materialized)} != {expected_tasks}"
        )
    repositories = sorted({_repository_name(record.task.repository) for record in materialized})
    task_sha256, task_bytes = _sha256_file(task_path)
    repository_locks = [
        repository_tree_lock(repository_root / repository, repository) for repository in repositories
    ]
    entry: dict[str, Any] = {
        "language": language,
        "name": "crosscodeeval",
        "repositories": repository_locks,
        "repositories_root": repositories_root,
        "repository_count": len(repository_locks),
        "task_bytes": task_bytes,
        "task_count": len(materialized),
        "task_file": task_file,
        "task_sha256": task_sha256,
    }
    entry["source_revision"] = source_revision_for_entry(entry)
    validate_dataset_source_entry(entry)
    return entry


def dataset_lock_document(entries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    if set(entries) != {"python", "java"}:
        raise DatasetLockError("dataset lock must contain exactly the python and java snapshots")
    for language in ("java", "python"):
        if entries[language].get("language") != language:
            raise DatasetLockError(f"dataset lock key does not match its {language} entry")
        validate_dataset_source_entry(entries[language])
    return {
        "datasets": {language: dict(entries[language]) for language in ("java", "python")},
        "schema_version": DATASET_LOCK_SCHEMA,
    }


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DatasetLockError(f"dataset lock contains duplicate key: {key!r}")
        result[key] = value
    return result


def load_dataset_lock(path: Path) -> tuple[dict[str, Any], str]:
    if path.is_symlink() or not path.is_file():
        raise DatasetLockError(f"dataset lock is missing or is a symbolic link: {path}")
    digest, size = _sha256_file(path)
    if size > 2 * 1024 * 1024:
        raise DatasetLockError("dataset lock exceeds the 2 MiB safety limit")
    try:
        raw = path.read_bytes()
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
            raise DatasetLockError("dataset lock changed while it was being read")
        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DatasetLockError("dataset lock is not valid UTF-8 JSON") from error
    if not isinstance(payload, dict) or set(payload) != {"datasets", "schema_version"}:
        raise DatasetLockError("dataset lock has an invalid root shape")
    if payload["schema_version"] != DATASET_LOCK_SCHEMA:
        raise DatasetLockError("dataset lock schema version is unsupported")
    datasets = payload["datasets"]
    if not isinstance(datasets, dict) or set(datasets) != {"python", "java"}:
        raise DatasetLockError("dataset lock must contain exactly python and java entries")
    for language in ("java", "python"):
        entry = datasets[language]
        if not isinstance(entry, Mapping) or entry.get("language") != language:
            raise DatasetLockError(f"dataset lock key does not match its {language} entry")
        validate_dataset_source_entry(entry)
    return payload, digest


def verify_dataset_source(
    *,
    project_root: Path,
    language: str,
    task_file: str,
    repositories_root: str,
    expected_tasks: int,
    expected_source_revision: str,
    lock_path: str = DEFAULT_DATASET_LOCK_PATH,
    records: Sequence[DatasetRecord] | None = None,
) -> VerifiedDatasetSource:
    lock = _safe_project_path(project_root, lock_path, directory=False)
    payload, lock_sha256 = load_dataset_lock(lock)
    configured = payload["datasets"].get(language)
    if not isinstance(configured, dict):
        raise DatasetLockError(f"dataset lock has no {language} object")
    observed = build_dataset_source_entry(
        project_root=project_root,
        language=language,
        task_file=task_file,
        repositories_root=repositories_root,
        expected_tasks=expected_tasks,
        records=records,
    )
    if configured != observed:
        raise DatasetLockError(f"{language} dataset bytes do not match dataset-lock.json")
    observed_revision = str(observed["source_revision"])
    if expected_source_revision != observed_revision:
        raise DatasetLockError(
            f"configured {language} dataset source_revision does not match dataset-lock.json"
        )
    return VerifiedDatasetSource(
        source_revision=observed_revision,
        lock_path=lock_path,
        lock_sha256=lock_sha256,
        task_sha256=str(observed["task_sha256"]),
        task_count=int(observed["task_count"]),
        repository_count=int(observed["repository_count"]),
        entry=observed,
    )


__all__ = [
    "DATASET_LOCK_SCHEMA",
    "DATASET_SOURCE_REVISION_PREFIX",
    "DEFAULT_DATASET_LOCK_PATH",
    "DatasetLockError",
    "VerifiedDatasetSource",
    "build_dataset_source_entry",
    "canonical_json_bytes",
    "dataset_lock_document",
    "load_dataset_lock",
    "repository_tree_lock",
    "source_revision_for_entry",
    "validate_dataset_source_entry",
    "verify_dataset_source",
]
