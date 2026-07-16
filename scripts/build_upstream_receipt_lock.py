#!/usr/bin/env python3
"""Build an exact full-dataset lock for ReACC producer/conversion receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archgen.artifacts import sha256_file  # noqa: E402
from archgen.baseline_artifacts import BaselineArtifactError  # noqa: E402
from archgen.config import ExperimentConfig, load_config  # noqa: E402
from archgen.datasets import load_crosscodeeval  # noqa: E402
from archgen.reacc_official_results import (  # noqa: E402
    ReACCOfficialResultError,
    load_reacc_conversion_receipt,
    load_reacc_input_pack_file,
)
from archgen.runner import (  # noqa: E402
    UPSTREAM_PRODUCER_RECEIPT_LOCK_SCHEMA,
    _artifact_template_path,
    _load_verified_producer_receipt,
    _producer_identity_matches_method,
    _upstream_family_spec,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--family", required=True, choices=("reacc",))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--no-api", action="store_true")
    return parser


def _safe_output(path: Path, *, expected_relative: str) -> Path:
    candidate = path if path.is_absolute() else ROOT / path
    absolute = Path(os.path.abspath(candidate))
    if absolute == ROOT or ROOT not in absolute.parents:
        raise BaselineArtifactError("receipt lock output must remain under the project root")
    if absolute.relative_to(ROOT).as_posix() != expected_relative:
        raise BaselineArtifactError("receipt lock output differs from the configured path")
    if absolute.suffix.lower() != ".json":
        raise BaselineArtifactError("receipt lock output must use the .json suffix")
    current = ROOT
    for part in absolute.relative_to(ROOT).parts:
        current = current / part
        if current.is_symlink():
            raise BaselineArtifactError("receipt lock output cannot use symbolic links")
    if absolute.exists() or absolute.is_symlink():
        raise BaselineArtifactError("refusing to overwrite an existing receipt lock")
    return absolute


def _relative_member(path: str) -> str:
    absolute = Path(path)
    if not absolute.is_absolute():
        raise BaselineArtifactError("producer receipt member path is not absolute")
    try:
        return absolute.relative_to(ROOT).as_posix()
    except ValueError as error:
        raise BaselineArtifactError("producer receipt member escapes the project root") from error


def _entry(
    config: ExperimentConfig,
    repository: str,
    task_id: str,
) -> dict[str, str]:
    family = config.upstream_producer_receipts.reacc
    if family is None:
        raise BaselineArtifactError("config has no ReACC producer receipt protocol")
    spec = _upstream_family_spec(config, "reacc")
    producer_path = _artifact_template_path(
        ROOT,
        family.producer_receipt,
        repository=repository,
        task_id=task_id,
    )
    conversion_path = _artifact_template_path(
        ROOT,
        family.conversion_receipt,
        repository=repository,
        task_id=task_id,
    )
    if producer_path.is_symlink() or not producer_path.is_file():
        raise BaselineArtifactError("configured ReACC producer receipt is unavailable")
    if conversion_path.is_symlink() or not conversion_path.is_file():
        raise BaselineArtifactError("configured ReACC conversion receipt is unavailable")
    producer_sha = sha256_file(producer_path)
    conversion_sha = sha256_file(conversion_path)
    producer, _ = _load_verified_producer_receipt(
        config=config,
        project_root=ROOT,
        family="reacc",
        relative_path=producer_path.relative_to(ROOT).as_posix(),
        expected_sha256=producer_sha,
    )
    _producer_identity_matches_method("reacc", producer, spec)
    converted = load_reacc_conversion_receipt(
        conversion_path,
        project_root=ROOT,
        expected_sha256=conversion_sha,
    ).payload
    producer_input = producer["input_pack"]
    producer_outputs = {str(row["role"]): row for row in producer["outputs"]}
    if (
        set(producer_outputs) != {"dense", "sparse"}
        or _relative_member(str(producer_input["path"])) != converted["input_pack"]["path"]
        or producer_input["expected_sha256"] != converted["input_pack"]["sha256"]
    ):
        raise BaselineArtifactError("ReACC producer input does not match its conversion receipt")
    for role in ("dense", "sparse"):
        if (
            _relative_member(str(producer_outputs[role]["path"]))
            != converted["raw_results"][role]["path"]
            or producer_outputs[role]["sha256"] != converted["raw_results"][role]["sha256"]
        ):
            raise BaselineArtifactError("ReACC producer output does not match its conversion receipt")
    pack = load_reacc_input_pack_file(
        ROOT / str(converted["input_pack"]["path"]),
        expected_sha256=str(converted["input_pack"]["sha256"]),
    ).payload
    task = pack["task"]
    if task["repository"] != repository or task["task_id"] != task_id or task["repository_dirty"] is not False:
        raise BaselineArtifactError("ReACC receipt task identity does not match the dataset row")
    for role, option in (("dense", "dense_artifact"), ("sparse", "sparse_artifact")):
        expected = _artifact_template_path(
            ROOT,
            str(spec.options[option]),
            repository=repository,
            task_id=task_id,
        ).relative_to(ROOT).as_posix()
        if converted["v2_artifacts"][role]["path"] != expected:
            raise BaselineArtifactError("ReACC conversion receipt does not point to the configured v2 artifact")
    return {
        "repository": repository,
        "task_id": task_id,
        "producer_receipt_path": producer_path.relative_to(ROOT).as_posix(),
        "producer_receipt_sha256": producer_sha,
        "conversion_receipt_path": conversion_path.relative_to(ROOT).as_posix(),
        "conversion_receipt_sha256": conversion_sha,
    }


def _canonical_bytes(payload: Mapping[str, object]) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), indent=2) + "\n"
    ).encode("utf-8")


def _publish_exclusive(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    except FileExistsError as error:
        raise BaselineArtifactError("refusing a concurrent receipt-lock overwrite") from error
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if not args.no_api:
            raise BaselineArtifactError("--no-api is required for receipt-lock construction")
        config_path = args.config if args.config.is_absolute() else ROOT / args.config
        config = load_config(config_path)
        if config.dataset.language != "python":
            raise BaselineArtifactError("ReACC upstream receipt locks are Python-only")
        family = config.upstream_producer_receipts.reacc
        if family is None:
            raise BaselineArtifactError("config has no ReACC producer receipt protocol")
        task_file = _artifact_template_path(
            ROOT,
            config.dataset.task_file,
            repository="",
            task_id="",
        )
        records = load_crosscodeeval(task_file, language="python")
        if len(records) != config.dataset.expected_tasks:
            raise BaselineArtifactError("refusing to build a receipt lock for a partial dataset")
        identities = [(record.task.repository, record.task.task_id) for record in records]
        if len(identities) != len(set(identities)):
            raise BaselineArtifactError("dataset repository/task identities are not unique")
        entries = [_entry(config, repository, task_id) for repository, task_id in sorted(identities)]
        payload: dict[str, object] = {
            "schema": UPSTREAM_PRODUCER_RECEIPT_LOCK_SCHEMA,
            "producer_kind": args.family,
            "entries": entries,
        }
        raw = _canonical_bytes(payload)
        digest = hashlib.sha256(raw).hexdigest()
        if family.receipt_lock_manifest_sha256 is not None and family.receipt_lock_manifest_sha256 != digest:
            raise BaselineArtifactError("rebuilt receipt lock differs from the configured SHA-256")
        output = _safe_output(args.output, expected_relative=family.receipt_lock_manifest)
        _publish_exclusive(output, raw)
        print(json.dumps({"path": output.relative_to(ROOT).as_posix(), "sha256": digest}, sort_keys=True))
        return 0
    except (BaselineArtifactError, ReACCOfficialResultError, OSError, ValueError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
