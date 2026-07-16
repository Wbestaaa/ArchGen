#!/usr/bin/env python3
"""Build or verify the content-addressed CrossCodeEval dataset lock."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from archgen.dataset_lock import (  # noqa: E402
    DEFAULT_DATASET_LOCK_PATH,
    DatasetLockError,
    build_dataset_source_entry,
    dataset_lock_document,
    load_dataset_lock,
    verify_dataset_source,
)

DEFAULT_CONFIGS = (
    "configs/datasets/crosscodeeval_python.yaml",
    "configs/datasets/crosscodeeval_java.yaml",
)


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DatasetLockError(f"{label} must be a YAML mapping")
    return value


def _load_dataset_config(project_root: Path, relative_path: str) -> dict[str, Any]:
    config_path = project_root / relative_path
    if config_path.is_symlink() or not config_path.is_file():
        raise DatasetLockError(f"dataset config is missing or is a symbolic link: {relative_path}")
    try:
        root = _mapping(yaml.safe_load(config_path.read_text(encoding="utf-8")), relative_path)
        dataset = _mapping(root.get("dataset"), f"{relative_path}:dataset")
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise DatasetLockError(f"cannot parse dataset config: {relative_path}") from error
    required = {
        "expected_tasks",
        "language",
        "name",
        "repositories_root",
        "source_revision",
        "task_file",
    }
    if set(dataset) != required:
        raise DatasetLockError(f"{relative_path}:dataset must contain exactly {sorted(required)}")
    if dataset["name"] != "crosscodeeval" or dataset["language"] not in {"python", "java"}:
        raise DatasetLockError(f"unsupported dataset identity in {relative_path}")
    for key in ("repositories_root", "source_revision", "task_file"):
        if not isinstance(dataset[key], str) or not dataset[key]:
            raise DatasetLockError(f"{relative_path}:dataset.{key} must be non-empty text")
    if (
        not isinstance(dataset["expected_tasks"], int)
        or isinstance(dataset["expected_tasks"], bool)
        or dataset["expected_tasks"] <= 0
    ):
        raise DatasetLockError(f"{relative_path}:dataset.expected_tasks must be a positive integer")
    return dict(dataset)


def _render_lock(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _write_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--config", action="append", dest="configs")
    parser.add_argument("--lock", default=DEFAULT_DATASET_LOCK_PATH)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true", help="Rebuild the lock from current external bytes.")
    action.add_argument("--verify", action="store_true", help="Hash current bytes and compare with the lock/configs.")
    return parser.parse_args()


def main() -> int:
    args = _args()
    project_root = args.project_root.resolve()
    config_paths = tuple(args.configs or DEFAULT_CONFIGS)
    try:
        configs = [_load_dataset_config(project_root, path) for path in config_paths]
        by_language = {str(config["language"]): config for config in configs}
        if set(by_language) != {"python", "java"} or len(configs) != 2:
            raise DatasetLockError("exactly one Python and one Java dataset config are required")
        lock_path = project_root / args.lock
        if args.write:
            entries = {
                language: build_dataset_source_entry(
                    project_root=project_root,
                    language=language,
                    task_file=str(config["task_file"]),
                    repositories_root=str(config["repositories_root"]),
                    expected_tasks=config["expected_tasks"],
                )
                for language, config in sorted(by_language.items())
            }
            payload = dataset_lock_document(entries)
            content = _render_lock(payload)
            _write_atomic(lock_path, content)
            lock_sha256 = hashlib.sha256(content).hexdigest()
        else:
            payload, lock_sha256 = load_dataset_lock(lock_path)
            entries = {}
            for language, config in sorted(by_language.items()):
                verified = verify_dataset_source(
                    project_root=project_root,
                    language=language,
                    task_file=str(config["task_file"]),
                    repositories_root=str(config["repositories_root"]),
                    expected_tasks=config["expected_tasks"],
                    expected_source_revision=str(config["source_revision"]),
                    lock_path=args.lock,
                )
                entries[language] = dict(verified.entry)
        summary = {
            "lock_path": args.lock,
            "lock_sha256": lock_sha256,
            "snapshots": {
                language: {
                    "repository_count": entry["repository_count"],
                    "source_revision": entry["source_revision"],
                    "task_count": entry["task_count"],
                    "task_sha256": entry["task_sha256"],
                }
                for language, entry in sorted(entries.items())
            },
            "verified": bool(args.verify),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (DatasetLockError, OSError, ValueError) as error:
        print(f"dataset lock failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
