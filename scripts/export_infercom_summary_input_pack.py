#!/usr/bin/env python3
"""Export sealed, target-excluded JSON inputs for InferCom summarization.

This preparation command never imports the InferCom runtime, opens pickle, or
contacts a provider.  A complete dataset export is the default; partial data is
accepted only when ``--fixture-mode`` is explicit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archgen.datasets import benchmark_targets, load_crosscodeeval  # noqa: E402
from archgen.infercom_drafts import (  # noqa: E402
    draft_prompt_sha256,
    load_infercom_draft_replay_artifact,
)
from archgen.infercom_summary_pipeline import (  # noqa: E402
    INFERCOM_PYTHON_PROMPT_SHA256,
    INFERCOM_QUERY_IMPLEMENTATION_SHA256,
    INFERCOM_SUMMARY_IMPLEMENTATION_SHA256,
    InferComSummaryPipelineError,
    build_infercom_summary_input_pack,
    build_infercom_summary_task_input,
    canonical_json_bytes,
    infercom_task_hash,
    safe_artifact_relative_path,
)
from archgen.leakage import LeakageGuard  # noqa: E402
from archgen.prompts import build_draft_prompt  # noqa: E402
from archgen.reacc_input_pack import load_reacc_candidate_scope_manifest  # noqa: E402
from archgen.task_view import SharedSafeRepository, TaskVisibleRepository  # noqa: E402

_MAX_DATASET_BYTES = 512 * 1024 * 1024


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--repositories-root", required=True, type=Path)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--dataset-source-revision", required=True)
    parser.add_argument("--expected-tasks", required=True, type=int)
    parser.add_argument("--draft-artifact", required=True, type=Path)
    parser.add_argument("--draft-artifact-sha256", required=True)
    parser.add_argument("--official-checkout", type=Path, default=ROOT / "utils" / "InferCom-official")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument("--fixture-mode", action="store_true")
    parser.add_argument("--candidate-scope-manifest", type=Path)
    parser.add_argument("--candidate-scope-manifest-sha256")
    parser.add_argument("--candidate-scope-protocol-fingerprint")
    parser.add_argument("--no-api", action="store_true", help="Required provider-free preparation assertion.")
    return parser


def _safe_path(path: Path, *, label: str, must_exist: bool = True) -> Path:
    if any(part.lower() == ".env" or part.lower().startswith(".env.") for part in path.parts):
        raise InferComSummaryPipelineError(f"{label} cannot be an environment file")
    absolute = Path(os.path.abspath(path))
    for candidate in (absolute, *absolute.parents):
        if candidate.is_symlink():
            raise InferComSummaryPipelineError(f"{label} cannot use symbolic links")
    if must_exist and not absolute.exists():
        raise InferComSummaryPipelineError(f"{label} is unavailable")
    return absolute


def _strict_dataset(path: Path) -> tuple[bytes, list[dict[str, Any]]]:
    if path.suffix.lower() != ".jsonl" or not path.is_file():
        raise InferComSummaryPipelineError("dataset must be a regular JSONL file")
    raw = path.read_bytes()
    if len(raw) > _MAX_DATASET_BYTES:
        raise InferComSummaryPipelineError("dataset exceeds the size limit")
    rows: list[dict[str, Any]] = []
    try:
        text = raw.decode("utf-8")
        for line in text.splitlines():
            if not line.strip():
                continue
            value = json.loads(
                line,
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )
            if not isinstance(value, dict):
                raise InferComSummaryPipelineError("dataset row must be an object")
            rows.append(value)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise InferComSummaryPipelineError("dataset is not strict UTF-8 JSONL") from error
    return raw, rows


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise InferComSummaryPipelineError("dataset contains a duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    del value
    raise InferComSummaryPipelineError("dataset contains a non-finite JSON number")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _official_prompt(checkout: Path) -> str:
    if not checkout.is_dir():
        raise InferComSummaryPipelineError("pinned InferCom checkout is unavailable")
    try:
        revision = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=normal"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise InferComSummaryPipelineError("pinned InferCom checkout cannot be verified") from error
    from archgen.baseline_artifacts import INFERCOM_SOURCE_REVISION

    if revision != INFERCOM_SOURCE_REVISION or dirty:
        raise InferComSummaryPipelineError("InferCom checkout revision or cleanliness does not match")
    files = {
        checkout / "utils" / "python.prompt": INFERCOM_PYTHON_PROMPT_SHA256,
        checkout / "utils" / "summarize_code.py": INFERCOM_SUMMARY_IMPLEMENTATION_SHA256,
        checkout / "build_func_prompt.py": INFERCOM_QUERY_IMPLEMENTATION_SHA256,
    }
    for path, expected in files.items():
        safe = _safe_path(path, label="pinned InferCom source")
        if not safe.is_file() or _sha256_file(safe) != expected:
            raise InferComSummaryPipelineError("pinned InferCom source checksum does not match")
    try:
        return (checkout / "utils" / "python.prompt").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise InferComSummaryPipelineError("InferCom prompt is not readable UTF-8") from error


def _publish_exclusive(path: Path, raw: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise InferComSummaryPipelineError("refusing to overwrite the summary input pack")
    path.parent.mkdir(parents=True, exist_ok=True)
    _safe_path(path.parent, label="output parent")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    except FileExistsError as error:
        raise InferComSummaryPipelineError("refusing a concurrent output overwrite") from error
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if not args.no_api:
            raise InferComSummaryPipelineError("--no-api is required for summary input export")
        if args.expected_tasks < 1:
            raise InferComSummaryPipelineError("--expected-tasks must be positive")
        selected_ids = tuple(str(value) for value in args.task_id)
        if len(selected_ids) != len(set(selected_ids)):
            raise InferComSummaryPipelineError("--task-id values must be unique")
        if not args.fixture_mode and selected_ids:
            raise InferComSummaryPipelineError("partial selection requires --fixture-mode")

        dataset_path = _safe_path(args.dataset, label="dataset")
        dataset_raw, strict_rows = _strict_dataset(dataset_path)
        records = load_crosscodeeval(dataset_path, language="python")
        if len(strict_rows) != len(records):
            raise InferComSummaryPipelineError("strict dataset parsing and loader counts differ")
        if not args.fixture_mode and len(records) != args.expected_tasks:
            raise InferComSummaryPipelineError("full export requires the complete configured dataset")
        selected = [record for record in records if not selected_ids or record.task.task_id in selected_ids]
        if set(selected_ids) != {record.task.task_id for record in selected}:
            raise InferComSummaryPipelineError("one or more selected task IDs are unknown")
        if not selected:
            raise InferComSummaryPipelineError("no tasks were selected")
        # Validate identities before joining them to repository paths.
        for record in selected:
            safe_artifact_relative_path(record.task.repository, record.task.task_id)

        draft_path = _safe_path(args.draft_artifact, label="draft artifact")
        draft_artifact = load_infercom_draft_replay_artifact(
            draft_path,
            expected_artifact_sha256=args.draft_artifact_sha256,
        )
        dataset_sha256 = hashlib.sha256(dataset_raw).hexdigest()

        scope_arguments = (
            args.candidate_scope_manifest,
            args.candidate_scope_manifest_sha256,
            args.candidate_scope_protocol_fingerprint,
        )
        if any(value is not None for value in scope_arguments) and not all(
            value is not None for value in scope_arguments
        ):
            raise InferComSummaryPipelineError("all candidate-scope arguments must be provided together")
        scope_manifest = None
        if args.candidate_scope_manifest is not None:
            scope_manifest = load_reacc_candidate_scope_manifest(
                _safe_path(args.candidate_scope_manifest, label="candidate scope manifest"),
                expected_sha256=str(args.candidate_scope_manifest_sha256),
                expected_scope_protocol_fingerprint=str(args.candidate_scope_protocol_fingerprint),
                expected_dataset_sha256=dataset_sha256,
            )

        checkout = _safe_path(args.official_checkout, label="official checkout")
        prompt_template = _official_prompt(checkout)
        repositories_root = _safe_path(args.repositories_root, label="repositories root")
        if not repositories_root.is_dir():
            raise InferComSummaryPipelineError("repositories root is not a directory")
        targets = benchmark_targets(records)
        draft_by_identity = {entry.identity: entry for entry in draft_artifact.entries}
        scope_by_task = (
            {}
            if scope_manifest is None
            else {(entry.repository, entry.task_id): entry for entry in scope_manifest.entries}
        )
        task_rows: list[dict[str, Any]] = []
        for record in sorted(selected, key=lambda item: (item.task.repository, item.task.task_id)):
            repository_root = _safe_path(
                repositories_root / record.task.repository,
                label="task repository",
            )
            if not repository_root.is_dir():
                raise InferComSummaryPipelineError("task repository is unavailable")
            base = SharedSafeRepository(
                repository_root,
                repository=record.task.repository,
                language="python",
                opaque_paths=targets.get(record.task.repository, ()),
            )
            view = TaskVisibleRepository(base, record.task)
            prompt_sha = draft_prompt_sha256(build_draft_prompt(record.task))
            identity = (
                record.task.repository,
                record.task.task_id,
                view.revision().revision,
                infercom_task_hash(record.task),
                view.view_hash(),
                prompt_sha,
            )
            try:
                draft = draft_by_identity[identity]
            except KeyError as error:
                raise InferComSummaryPipelineError("draft artifact has no exact task/view entry") from error
            scope = scope_by_task.get((record.task.repository, record.task.task_id))
            if scope_manifest is not None and scope is None:
                raise InferComSummaryPipelineError("candidate scope manifest does not cover a selected task")
            task_row = build_infercom_summary_task_input(
                record.task,
                view,
                draft,
                candidate_scope=scope,
            )
            LeakageGuard.for_task(record.task, record.label).audit_object(
                {
                    "draft": task_row["draft"]["postprocessed_draft"],
                    "function_bodies": [row["body"] for row in task_row["functions"]],
                    "retrieval_queries": [row["retrieval_query"] for row in task_row["queries"]],
                    "fsr_queries": [row["code"] for row in task_row["queries"]],
                },
                location="infercom_summary_external_inputs",
            )
            task_rows.append(task_row)

        if not args.fixture_mode:
            selected_pairs = {(record.task.repository, record.task.task_id) for record in selected}
            draft_pairs = {(entry.repository, entry.task_id) for entry in draft_artifact.entries}
            if selected_pairs != draft_pairs or len(draft_artifact.entries) != len(selected_pairs):
                raise InferComSummaryPipelineError("full export draft coverage is not exact")
            if scope_manifest is not None:
                scope_pairs = {(entry.repository, entry.task_id) for entry in scope_manifest.entries}
                if scope_pairs != selected_pairs or len(scope_manifest.entries) != len(selected_pairs):
                    raise InferComSummaryPipelineError("full export candidate-scope coverage is not exact")
        mode = "fixture" if args.fixture_mode else "full_dataset"
        pack = build_infercom_summary_input_pack(
            task_rows,
            mode=mode,
            dataset_name=args.dataset_name,
            dataset_source_revision=args.dataset_source_revision,
            dataset_sha256=dataset_sha256,
            expected_task_count=(len(task_rows) if args.fixture_mode else args.expected_tasks),
            draft_artifact_sha256=draft_artifact.artifact_sha256,
            prompt_template=prompt_template,
            candidate_scope_manifest_sha256=(None if scope_manifest is None else scope_manifest.artifact_sha256),
        )
        raw = canonical_json_bytes(pack)
        output = _safe_path(args.output, label="output", must_exist=False)
        if output.suffix.lower() != ".json":
            raise InferComSummaryPipelineError("output must use a .json suffix")
        _publish_exclusive(output, raw)
    except Exception as error:
        print(json.dumps({"error_type": type(error).__name__, "status": "invalid"}), file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "artifact_sha256": hashlib.sha256(raw).hexdigest(),
                "mode": mode,
                "no_api": True,
                "official_runtime_invoked": False,
                "status": "valid",
                "tasks": len(task_rows),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
