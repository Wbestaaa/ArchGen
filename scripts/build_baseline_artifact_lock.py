#!/usr/bin/env python3
"""Validate every task artifact and create its immutable SHA-256 lock table.

This command never loads pickle, credentials, or model providers.  It accepts
only the strict JSON interchange artifacts validated by ``archgen`` and refuses
partial datasets, missing repositories, symbolic links, and overwrites.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archgen.baseline_artifacts import (  # noqa: E402
    BASELINE_ARTIFACT_LOCK_SCHEMA,
    INFERCOM_SUMMARY_LOCK_KIND,
    REACC_DENSE_LOCK_KIND,
    REACC_SPARSE_LOCK_KIND,
    BaselineArtifactError,
    load_baseline_artifact_lock_manifest,
    load_infercom_summary_artifact,
    load_reacc_dense_score_artifact,
    load_reacc_sparse_score_artifact,
)
from archgen.config import ExperimentConfig, MethodSpec, load_config  # noqa: E402
from archgen.datasets import benchmark_targets, load_crosscodeeval  # noqa: E402
from archgen.fine_retrieval import _infercom_queries  # noqa: E402
from archgen.infercom_drafts import (  # noqa: E402
    draft_prompt_sha256,
    load_infercom_draft_replay_artifact,
)
from archgen.leakage import LeakageGuard  # noqa: E402
from archgen.prompts import build_draft_prompt  # noqa: E402
from archgen.runner import (  # noqa: E402
    _artifact_template_path,
    _infercom_draft_generation_parameters,
    _infercom_task_hash,
)
from archgen.task_view import SharedSafeRepository, TaskVisibleRepository  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Resolved experiment YAML entry point.")
    parser.add_argument("--family", choices=("reacc", "infercom"), required=True)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate that the configured manifest already equals the computed canonical bytes.",
    )
    return parser


def _baseline_spec(config: ExperimentConfig, family: str) -> MethodSpec:
    matches = [spec for spec in config.methods if spec.name == family]
    if len(matches) != 1:
        raise BaselineArtifactError(f"config must contain exactly one {family} baseline method")
    spec = matches[0]
    if spec.fidelity != "upstream":
        raise BaselineArtifactError("artifact locks are only built for an upstream Python profile")
    required_identity = (
        {
            "dense_backend_version",
            "dense_model_revision",
            "dense_model_checksum_sha256",
            "sparse_backend_version",
            "sparse_backend_config_sha256",
        }
        if family == "reacc"
        else {
            "draft_artifact_sha256",
            "draft_provider_id",
            "summary_model_id",
            "summary_model_revision",
            "summary_model_checksum_sha256",
        }
    )
    missing = sorted(required_identity - spec.options.keys())
    if missing:
        raise BaselineArtifactError(
            "artifact lock requires reviewed model/backend identity fields: " + ", ".join(missing)
        )
    return spec


def _canonical_bytes(entries: list[dict[str, str]]) -> bytes:
    entries.sort(key=lambda row: (row["kind"], row["repository"], row["task_id"], row["path"]))
    payload = {"entries": entries, "schema": BASELINE_ARTIFACT_LOCK_SCHEMA}
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _entry(
    *,
    kind: str,
    repository: str,
    task_id: str,
    repository_revision: str,
    path: Path,
    artifact_sha256: str,
) -> dict[str, str]:
    return {
        "artifact_sha256": artifact_sha256,
        "kind": kind,
        "path": path.relative_to(ROOT).as_posix(),
        "repository": repository,
        "repository_revision": repository_revision,
        "task_id": task_id,
    }


def _build_entries(config: ExperimentConfig, spec: MethodSpec, family: str) -> list[dict[str, str]]:
    dataset = config.dataset
    if dataset.language != "python":
        raise BaselineArtifactError("upstream baseline artifacts are defined only for Python")
    task_file = (ROOT / dataset.task_file).resolve()
    records = load_crosscodeeval(task_file, language="python")
    if len(records) != dataset.expected_tasks:
        raise BaselineArtifactError("refusing to lock a partial formal dataset")
    targets = benchmark_targets(records)
    repositories_root = (ROOT / dataset.repositories_root).resolve()
    revisions: dict[tuple[str, str], str] = {}
    draft_artifact = None
    if family == "infercom":
        draft_path = _artifact_template_path(
            ROOT,
            str(spec.options["draft_artifact"]),
            repository="",
            task_id="",
        )
        draft_artifact = load_infercom_draft_replay_artifact(
            draft_path,
            expected_artifact_sha256=str(spec.options["draft_artifact_sha256"]),
        )
    entries: list[dict[str, str]] = []
    for record in records:
        repository = record.task.repository
        repository_root = repositories_root / repository
        if not repository_root.is_dir():
            raise BaselineArtifactError("refusing to lock artifacts with a missing repository")
        revision_key = (repository, record.task.task_id)
        base = SharedSafeRepository(
            repository_root,
            repository=repository,
            language="python",
            opaque_paths=targets.get(repository, ()),
        )
        task_view = TaskVisibleRepository(base, record.task)
        revision = revisions.get(revision_key)
        if revision is None:
            revision = task_view.revision().revision
            revisions[revision_key] = revision
        common = {
            "repository": repository,
            "task_id": record.task.task_id,
            "repository_revision": revision,
        }
        if family == "reacc":
            dense_path = _artifact_template_path(
                ROOT,
                str(spec.options["dense_artifact"]),
                repository=repository,
                task_id=record.task.task_id,
            )
            sparse_path = _artifact_template_path(
                ROOT,
                str(spec.options["sparse_artifact"]),
                repository=repository,
                task_id=record.task.task_id,
            )
            dense = load_reacc_dense_score_artifact(
                dense_path,
                expected_repository_revision=revision,
                expected_backend_version=spec.options.get("dense_backend_version"),
                expected_model_revision=spec.options.get("dense_model_revision"),
                expected_model_checksum_sha256=spec.options.get("dense_model_checksum_sha256"),
            )
            sparse = load_reacc_sparse_score_artifact(
                sparse_path,
                expected_repository_revision=revision,
                expected_backend_version=spec.options.get("sparse_backend_version"),
                expected_backend_config_sha256=spec.options.get("sparse_backend_config_sha256"),
            )
            entries.extend(
                (
                    _entry(
                        kind=REACC_DENSE_LOCK_KIND,
                        path=dense_path,
                        artifact_sha256=dense.artifact_sha256,
                        **common,
                    ),
                    _entry(
                        kind=REACC_SPARSE_LOCK_KIND,
                        path=sparse_path,
                        artifact_sha256=sparse.artifact_sha256,
                        **common,
                    ),
                )
            )
        else:
            summary_path = _artifact_template_path(
                ROOT,
                str(spec.options["summary_artifact"]),
                repository=repository,
                task_id=record.task.task_id,
            )
            summary = load_infercom_summary_artifact(
                summary_path,
                expected_repository_revision=revision,
                expected_model_id=spec.options.get("summary_model_id"),
                expected_model_revision=spec.options.get("summary_model_revision"),
                expected_model_checksum_sha256=spec.options.get("summary_model_checksum_sha256"),
            )
            assert draft_artifact is not None
            prompt = build_draft_prompt(record.task)
            draft_entry = draft_artifact.entry(
                task_id=record.task.task_id,
                repository=repository,
                repository_revision=revision,
                task_hash=_infercom_task_hash(record.task),
                view_hash=task_view.view_hash(),
                draft_prompt_sha256=draft_prompt_sha256(prompt),
                expected_provider_id=str(spec.options["draft_provider_id"]),
                expected_model_id=config.llm.model_id,
                expected_generation_parameters=_infercom_draft_generation_parameters(config),
            )
            guard = LeakageGuard.for_task(record.task, record.label)
            guard.audit_text(draft_entry.postprocessed_draft, location="sealed_infercom_draft")
            _uer_query, fsr_query = _infercom_queries(
                record.task.prefix,
                draft_entry.postprocessed_draft,
            )
            query_summary = summary.summarize_query(record.task.task_id, fsr_query)
            guard.audit_text(query_summary, location="sealed_infercom_query_summary")
            entries.append(
                _entry(
                    kind=INFERCOM_SUMMARY_LOCK_KIND,
                    path=summary_path,
                    artifact_sha256=summary.artifact_sha256,
                    **common,
                )
            )
    return entries


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        spec = _baseline_spec(config, args.family)
        output = _artifact_template_path(
            ROOT,
            str(spec.options["artifact_lock_manifest"]),
            repository="",
            task_id="",
        )
        raw = _canonical_bytes(_build_entries(config, spec, args.family))
        if output.is_symlink():
            raise BaselineArtifactError("artifact lock output cannot be a symbolic link")
        if output.exists():
            if output.read_bytes() != raw:
                raise BaselineArtifactError("refusing to overwrite a different artifact lock manifest")
        elif args.check:
            raise BaselineArtifactError("configured artifact lock manifest does not exist")
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.parent.is_symlink():
                raise BaselineArtifactError("artifact lock output parent cannot be a symbolic link")
            temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
            try:
                with temporary.open("xb") as handle:
                    handle.write(raw)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.link(temporary, output)
            except FileExistsError as error:
                raise BaselineArtifactError("refusing a concurrent artifact lock overwrite") from error
            finally:
                temporary.unlink(missing_ok=True)
        digest = hashlib.sha256(raw).hexdigest()
        manifest = load_baseline_artifact_lock_manifest(
            output,
            project_root=ROOT,
            expected_sha256=digest,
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
                "artifact_lock_manifest_sha256": manifest.artifact_sha256,
                "entries": len(manifest.entries),
                "family": args.family,
                "status": "valid",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
