#!/usr/bin/env python3
"""Export immutable, target-excluded input packs for official ReACC tooling.

This command never imports ReACC, contacts a provider, or reads ``.env``.  The
``--no-api`` flag is mandatory to make that preparation-only contract explicit.
When ``ReACC+ArchGen`` is configured, an exact candidate-scope replay and its
whole-file SHA-256 are also mandatory; no mock scope is synthesized.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archgen.config import ExperimentConfig  # noqa: E402
from archgen.datasets import benchmark_targets, load_crosscodeeval  # noqa: E402
from archgen.leakage import LeakageGuard  # noqa: E402
from archgen.reacc_input_pack import (  # noqa: E402
    ReACCInputPackError,
    build_reacc_input_pack,
    canonical_reacc_input_pack_bytes,
    load_reacc_candidate_scope_manifest,
    reacc_scope_protocol_fingerprint,
)
from archgen.task_view import SharedSafeRepository, TaskVisibleRepository  # noqa: E402

_SAFE_COMPONENT_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_CONFIG_BYTES = 4 * 1024 * 1024


class _UniqueSafeLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueSafeLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ReACCInputPackError("config contains a duplicate YAML mapping key")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="ArchGen experiment YAML under the project root.")
    parser.add_argument("--output-dir", required=True, type=Path, help="New project-relative output directory.")
    parser.add_argument("--task-id", action="append", default=[], help="Export only this task; repeat as needed.")
    parser.add_argument("--no-api", action="store_true", help="Required: assert cache/provider-free export semantics.")
    parser.add_argument("--scope-manifest", type=Path, help="Exact ReACC+ArchGen candidate-scope replay JSON.")
    parser.add_argument(
        "--scope-manifest-sha256",
        help="Required whole-file SHA-256 when --scope-manifest is used.",
    )
    return parser


def _safe_project_path(path: Path, *, label: str, suffixes: frozenset[str] | None = None) -> Path:
    candidate = path if path.is_absolute() else ROOT / path
    if any(part.lower() == ".env" or part.lower().startswith(".env.") for part in candidate.parts):
        raise ReACCInputPackError(f"{label} cannot be an environment file")
    # ``abspath`` normalizes ``..`` but deliberately does not resolve links,
    # allowing every lexical component to be rejected before ``resolve``.
    absolute = Path(os.path.abspath(candidate))
    if absolute == ROOT or ROOT not in absolute.parents:
        raise ReACCInputPackError(f"{label} must remain under the project root")
    current = ROOT
    for part in absolute.relative_to(ROOT).parts:
        current = current / part
        if current.is_symlink():
            raise ReACCInputPackError(f"{label} cannot use symbolic links")
    resolved = absolute.resolve(strict=False)
    if resolved == ROOT or ROOT not in resolved.parents:
        raise ReACCInputPackError(f"{label} must remain under the project root")
    if suffixes is not None and resolved.suffix.lower() not in suffixes:
        raise ReACCInputPackError(f"{label} has an unsupported suffix")
    return resolved


def _merge(left: dict[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(left)
    for key, value in right.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _load_config_mapping(path: Path, seen: set[Path]) -> dict[str, Any]:
    safe_path = _safe_project_path(path, label="config", suffixes=frozenset({".yaml", ".yml"}))
    if safe_path in seen:
        raise ReACCInputPackError("config include graph contains a cycle")
    if not safe_path.is_file() or safe_path.stat().st_size > _MAX_CONFIG_BYTES:
        raise ReACCInputPackError("config is missing or exceeds the size limit")
    seen.add(safe_path)
    try:
        raw = yaml.load(safe_path.read_text(encoding="utf-8"), Loader=_UniqueSafeLoader) or {}
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise ReACCInputPackError("config is not strict readable YAML") from error
    if not isinstance(raw, dict) or any(not isinstance(key, str) for key in raw):
        raise ReACCInputPackError("config root must be a string-keyed mapping")
    includes = raw.pop("include", [])
    if isinstance(includes, str):
        includes = [includes]
    if not isinstance(includes, list) or any(not isinstance(item, str) for item in includes):
        raise ReACCInputPackError("config include must be a string or string array")
    merged: dict[str, Any] = {}
    for include in includes:
        merged = _merge(merged, _load_config_mapping(safe_path.parent / include, seen))
    seen.remove(safe_path)
    return _merge(merged, raw)


def _safe_config(path: Path) -> tuple[ExperimentConfig, str]:
    safe_path = _safe_project_path(path, label="config entry", suffixes=frozenset({".yaml", ".yml"}))
    raw = safe_path.read_bytes()
    config = ExperimentConfig.model_validate(_load_config_mapping(safe_path, set()))
    return config, hashlib.sha256(raw).hexdigest()


def _safe_component(value: str) -> str:
    stem = _SAFE_COMPONENT_RE.sub("-", value).strip(".-") or "item"
    stem = stem[:80]
    return f"{stem}-{hashlib.sha256(value.encode('utf-8')).hexdigest()[:12]}"


def _output_path(output_dir: Path, repository: str, task_id: str) -> Path:
    return output_dir / f"{_safe_component(repository)}--{_safe_component(task_id)}.json"


def _publish_exclusive(path: Path, raw: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise ReACCInputPackError("refusing to overwrite an existing input pack")
    path.parent.mkdir(parents=True, exist_ok=True)
    current = ROOT
    for part in path.parent.resolve().relative_to(ROOT).parts:
        current = current / part
        if current.is_symlink():
            raise ReACCInputPackError("input pack output cannot use symbolic links")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    except FileExistsError as error:
        raise ReACCInputPackError("refusing a concurrent input pack overwrite") from error
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if not args.no_api:
            raise ReACCInputPackError("--no-api is required for ReACC input-pack export")
        config, config_entry_sha256 = _safe_config(args.config)
        if config.dataset.language != "python":
            raise ReACCInputPackError("official ReACC input-pack export is Python-only")
        reacc_methods = tuple(
            method for method in config.methods if method.name in {"reacc", "reacc_archgen"}
        )
        if not reacc_methods:
            raise ReACCInputPackError("config contains no ReACC methods")

        task_file = _safe_project_path(
            Path(config.dataset.task_file),
            label="dataset",
            suffixes=frozenset({".jsonl", ".json"}),
        )
        if not task_file.is_file():
            raise ReACCInputPackError("dataset is not a regular file")
        dataset_raw = task_file.read_bytes()
        dataset_sha256 = hashlib.sha256(dataset_raw).hexdigest()
        all_records = load_crosscodeeval(task_file, language="python")
        selected_ids = tuple(str(value) for value in args.task_id)
        if len(selected_ids) != len(set(selected_ids)):
            raise ReACCInputPackError("--task-id values must be unique")
        selected = [
            record for record in all_records if not selected_ids or record.task.task_id in selected_ids
        ]
        if set(selected_ids) != {record.task.task_id for record in selected}:
            raise ReACCInputPackError("one or more selected task IDs are unknown")
        if not selected:
            raise ReACCInputPackError("no tasks were selected")

        needs_scope = any(method.name == "reacc_archgen" for method in reacc_methods)
        if needs_scope and (args.scope_manifest is None or args.scope_manifest_sha256 is None):
            raise ReACCInputPackError(
                "ReACC+ArchGen export requires --scope-manifest and --scope-manifest-sha256"
            )
        if not needs_scope and (args.scope_manifest is not None or args.scope_manifest_sha256 is not None):
            raise ReACCInputPackError("candidate scope input was provided but ReACC+ArchGen is not configured")
        scope_manifest = None
        if needs_scope:
            assert args.scope_manifest is not None
            assert args.scope_manifest_sha256 is not None
            scope_manifest = load_reacc_candidate_scope_manifest(
                args.scope_manifest,
                expected_sha256=args.scope_manifest_sha256,
                expected_scope_protocol_fingerprint=reacc_scope_protocol_fingerprint(config),
                expected_dataset_sha256=dataset_sha256,
            )

        repositories_root = _safe_project_path(
            Path(config.dataset.repositories_root),
            label="repositories root",
        )
        if not repositories_root.is_dir():
            raise ReACCInputPackError("repositories root is unavailable")
        output_dir = _safe_project_path(args.output_dir, label="output directory")
        if output_dir.exists() and not output_dir.is_dir():
            raise ReACCInputPackError("output directory path is not a directory")
        output_paths = [
            _output_path(output_dir, record.task.repository, record.task.task_id)
            for record in selected
        ]
        if len(output_paths) != len(set(output_paths)):
            raise ReACCInputPackError("deterministic input-pack filenames collide")
        if any(path.exists() or path.is_symlink() for path in output_paths):
            raise ReACCInputPackError("refusing to overwrite an existing input pack")

        targets = benchmark_targets(all_records)
        receipts: list[dict[str, str]] = []
        for record, output_path in zip(selected, output_paths, strict=True):
            repository_root = _safe_project_path(
                repositories_root.relative_to(ROOT) / record.task.repository,
                label="task repository",
            )
            if not repository_root.is_dir():
                raise ReACCInputPackError("a selected task repository is unavailable")
            base = SharedSafeRepository(
                repository_root,
                repository=record.task.repository,
                language="python",
                opaque_paths=targets.get(record.task.repository, ()),
            )
            view = TaskVisibleRepository(base, record.task)
            scope = None
            if scope_manifest is not None:
                scope = scope_manifest.entry(
                    repository=record.task.repository,
                    task_id=record.task.task_id,
                    repository_revision=view.revision().revision,
                    view_hash=view.view_hash(),
                    mode=config.archgen_mode,
                )
            pack = build_reacc_input_pack(
                config,
                record.task,
                view,
                dataset_sha256=dataset_sha256,
                config_entry_sha256=config_entry_sha256,
                candidate_scope=scope,
                candidate_scope_manifest_sha256=(
                    None if scope_manifest is None else scope_manifest.artifact_sha256
                ),
            )
            # ``task_id`` is legitimate provenance but is also one of the
            # guard's synthetic canaries.  Audit the exact method inputs, not
            # the provenance envelope, so an ID field cannot create a false
            # positive while query/intent/corpus leakage still fails closed.
            LeakageGuard.for_task(record.task, record.label).audit_object(
                {
                    "chunk_contents": [row["content"] for row in pack["chunks"]],
                    "queries": [row["query"] for row in pack["scopes"]],
                    "scope_intents": [
                        row["candidate_scope"]["intent"]
                        for row in pack["scopes"]
                        if row["candidate_scope"] is not None
                    ],
                },
                location="reacc_upstream_method_inputs",
            )
            raw = canonical_reacc_input_pack_bytes(pack)
            _publish_exclusive(output_path, raw)
            receipts.append(
                {
                    "artifact_sha256": hashlib.sha256(raw).hexdigest(),
                    "task_fingerprint": hashlib.sha256(record.task.task_id.encode("utf-8")).hexdigest(),
                }
            )
    except Exception as error:
        print(
            json.dumps(
                {"error_type": type(error).__name__, "status": "invalid"},
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                "artifacts": receipts,
                "no_api": True,
                "official_code_invoked": False,
                "status": "valid",
                "tasks": len(receipts),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
