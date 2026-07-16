"""Safe JSON interchange for InferCom's offline summary preparation.

The pinned InferCom checkout uses pickle for its intermediate databases.  This
module deliberately does not import that checkout and never loads executable
formats.  Instead it exports the exact target-excluded function bodies and
sealed-draft FSR queries, validates a small raw JSON response format, and
converts it to :data:`archgen.infercom.summaries/v1`.

The whole input pack and raw result file must be pinned out of band.  Semantic
validation then binds every response to its repository, task view, function
body or FSR query, original order, model, backend, and pinned upstream source.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn

from .artifacts import fingerprint
from .baseline_artifacts import (
    INFERCOM_SOURCE_REVISION,
    INFERCOM_SUMMARY_SCHEMA,
)
from .fine_retrieval import FineIndex, FunctionRecord, _infercom_queries, function_records
from .infercom_drafts import InferComDraftEntry
from .prompts import build_draft_prompt
from .reacc_input_pack import ReACCCandidateScopeEntry
from .task_view import TaskVisibleRepository, normalize_repository_path
from .types import ArchGenMode, CompletionTask

INFERCOM_SUMMARY_INPUT_PACK_SCHEMA = "archgen.infercom.summary-input-pack/v1"
INFERCOM_SUMMARY_RAW_RESULTS_SCHEMA = "archgen.infercom.summary-raw-results/v1"
INFERCOM_SUMMARY_CONVERSION_MANIFEST_SCHEMA = "archgen.infercom.summary-conversion-manifest/v1"
INFERCOM_SUMMARY_EXPORTER_VERSION = "archgen-infercom-summary-export-v1"
INFERCOM_SUMMARY_CONVERTER_VERSION = "archgen-infercom-summary-converter-v1"

INFERCOM_PYTHON_PROMPT_SHA256 = "7bc114cdbabb058e8c8a3af3f9107f191f696bc969d1ca45f033a9fb7eca2d50"
INFERCOM_PYTHON_PROMPT_TEMPLATE_SHA256 = "1f3540d8361664b52e3d5c3daa678bdab8ad569b18fbba62d14a5c0341020060"
INFERCOM_SUMMARY_IMPLEMENTATION_SHA256 = "a211de170f7c278dc5cfadca39e64ef4e4de74159a677012c02cf95a4729ef0b"
INFERCOM_QUERY_IMPLEMENTATION_SHA256 = "4bd47db4dea8e16a755c9866bcbddd788f84eae4a86b7870cdc5612dafd004cf"

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_FUNCTION_ID_RE = re.compile(r"[0-9a-f]{20}\Z")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_CANONICAL_COMPONENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_MAX_JSON_BYTES = 512 * 1024 * 1024


class InferComSummaryPipelineError(ValueError):
    """Raised when summary preparation cannot be reproduced exactly."""


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_json(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":") if indent is None else None,
        indent=indent,
        allow_nan=False,
    )


def canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return (canonical_json(value, indent=2) + "\n").encode("utf-8")


def infercom_task_hash(task: CompletionTask) -> str:
    """Match the runner's method-visible task hash without importing it."""

    return fingerprint(
        {
            "task_id": task.task_id,
            "repository": task.repository,
            "language": task.language,
            "file_path": task.file_path,
            "prefix": task.prefix,
            "cursor_prefix": task.cursor_prefix,
            "cursor_line": task.cursor_line,
            "metadata": dict(task.metadata),
        }
    )


def input_id(kind: str, identity: Mapping[str, Any]) -> str:
    """Return an opaque stable ID for one external summary request."""

    if kind not in {"function", "query"}:
        raise InferComSummaryPipelineError("summary input kind is unsupported")
    return sha256_text(canonical_json({"kind": kind, **dict(identity)}))


def build_infercom_summary_task_input(
    task: CompletionTask,
    repository: TaskVisibleRepository,
    draft: InferComDraftEntry,
    *,
    candidate_scope: ReACCCandidateScopeEntry | None = None,
) -> dict[str, Any]:
    """Export one task's exact non-target functions and sealed FSR queries."""

    if task.language != "python" or repository.language != "python":
        raise InferComSummaryPipelineError("upstream InferCom summary export is Python-only")
    if repository.target_path != task.file_path:
        raise InferComSummaryPipelineError("task-visible repository target does not match")
    if repository.repository != task.repository:
        raise InferComSummaryPipelineError("task-visible repository identity does not match")
    if task.file_path not in repository._base.paths():  # noqa: SLF001 - path-only presence check
        raise InferComSummaryPipelineError("current target is absent or unsafe in the repository snapshot")

    revision = repository.revision()
    view_hash = repository.view_hash()
    task_hash = infercom_task_hash(task)
    expected_prompt_sha256 = sha256_text(build_draft_prompt(task))
    expected_identity = (
        task.repository,
        task.task_id,
        revision.revision,
        task_hash,
        view_hash,
        expected_prompt_sha256,
    )
    if draft.identity != expected_identity:
        raise InferComSummaryPipelineError("sealed draft does not match the exact task view")
    if sha256_text(draft.postprocessed_draft) != draft.postprocessed_draft_sha256:
        raise InferComSummaryPipelineError("sealed draft content checksum does not match")

    non_target_paths = repository.non_target_paths()
    if task.file_path in non_target_paths:
        raise InferComSummaryPipelineError("current target reached the function candidate set")
    index = FineIndex.from_repository(repository)
    records = function_records(
        index,
        language="python",
        target_path=task.file_path,
        allowed_paths=non_target_paths,
    )
    if any(path == task.file_path for _language, path in index.loaded_function_shards):
        raise InferComSummaryPipelineError("current target entered the parsed function shards")
    function_keys = [(record.path, record.start_line, record.end_line, record.qualified_name) for record in records]
    if function_keys != sorted(function_keys):
        raise InferComSummaryPipelineError("function inputs do not use stable source order")

    functions = [_function_input_row(ordinal, record) for ordinal, record in enumerate(records)]
    function_ids = [row["input_id"] for row in functions]
    if len(function_ids) != len(set(function_ids)):
        raise InferComSummaryPipelineError("function summary inputs contain duplicate identities")

    retrieval_queries: list[tuple[str, str]] = [("baseline", task.prefix)]
    scope_row: dict[str, Any] | None = None
    if candidate_scope is not None:
        if (
            candidate_scope.repository != task.repository
            or candidate_scope.task_id != task.task_id
            or candidate_scope.repository_revision != revision.revision
            or candidate_scope.view_hash != view_hash
        ):
            raise InferComSummaryPipelineError("candidate scope does not match the exact task view")
        unknown_paths = tuple(path for path in candidate_scope.allowed_files if path not in repository.paths())
        if unknown_paths:
            raise InferComSummaryPipelineError("candidate scope contains an unknown repository path")
        archgen_query = task.prefix
        if candidate_scope.mode in {ArchGenMode.SCOPE_INTENT, ArchGenMode.FULL_ARCHGEN} and candidate_scope.intent:
            archgen_query = f"{archgen_query}\n{candidate_scope.intent}"
        retrieval_queries.append(("archgen", archgen_query))
        scope_row = {
            "allowed_files_sha256": sha256_text(canonical_json(list(candidate_scope.allowed_files))),
            "external_budget": candidate_scope.external_budget,
            "intent_sha256": sha256_text(candidate_scope.intent),
            "mode": candidate_scope.mode.value,
        }

    query_rows: list[dict[str, Any]] = []
    by_code: dict[str, dict[str, Any]] = {}
    for role, retrieval_query in retrieval_queries:
        _uer_query, fsr_code = _infercom_queries(retrieval_query, draft.postprocessed_draft)
        if not fsr_code:
            raise InferComSummaryPipelineError("sealed draft produced an empty FSR query")
        code_sha256 = sha256_text(fsr_code)
        existing = by_code.get(code_sha256)
        if existing is not None:
            existing["roles"].append(role)
            continue
        identity = {
            "code_sha256": code_sha256,
            "repository": task.repository,
            "repository_revision": revision.revision,
            "task_id": task.task_id,
            "view_hash": view_hash,
        }
        row = {
            "ordinal": len(query_rows),
            "input_id": input_id("query", identity),
            "task_id": task.task_id,
            "roles": [role],
            "retrieval_query": retrieval_query,
            "retrieval_query_sha256": sha256_text(retrieval_query),
            "code": fsr_code,
            "code_sha256": code_sha256,
        }
        by_code[code_sha256] = row
        query_rows.append(row)

    loaded_paths = tuple(path for _language, path in index.loaded_function_shards)
    payload = {
        "repository": task.repository,
        "task_id": task.task_id,
        "file_path": task.file_path,
        "language": task.language,
        "repository_revision": revision.revision,
        "repository_dirty": revision.dirty,
        "task_hash": task_hash,
        "view_hash": view_hash,
        "draft": {
            "draft_prompt_sha256": draft.draft_prompt_sha256,
            "generation_parameters_sha256": sha256_text(canonical_json(dict(draft.generation_parameters))),
            "model_id": draft.model_id,
            "postprocessed_draft": draft.postprocessed_draft,
            "postprocessed_draft_sha256": draft.postprocessed_draft_sha256,
            "provider_id": draft.provider_id,
            "request_fingerprint": draft.request_fingerprint,
        },
        "candidate_scope": scope_row,
        "functions": functions,
        "queries": query_rows,
        "target_exclusion_audit": {
            "candidate_paths_before_load": list(non_target_paths),
            "current_target_in_candidate_paths": False,
            "current_target_in_loaded_function_shards": False,
            "exclude_before_read": True,
            "loaded_function_paths": list(loaded_paths),
            "loaded_function_paths_sha256": sha256_text(canonical_json(list(loaded_paths))),
            "passed": True,
            "target_path": task.file_path,
        },
    }
    _validate_task_input(payload)
    return payload


def build_infercom_summary_input_pack(
    tasks: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    dataset_name: str,
    dataset_source_revision: str,
    dataset_sha256: str,
    expected_task_count: int,
    draft_artifact_sha256: str,
    prompt_template: str,
    candidate_scope_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Assemble task rows into a deterministic dataset or explicit fixture pack."""

    if mode not in {"full_dataset", "fixture"}:
        raise InferComSummaryPipelineError("input-pack mode must be full_dataset or fixture")
    if not tasks:
        raise InferComSummaryPipelineError("summary input pack must contain at least one task")
    if mode == "full_dataset" and len(tasks) != expected_task_count:
        raise InferComSummaryPipelineError("full-dataset pack does not cover the expected task count")
    if mode == "fixture" and expected_task_count != len(tasks):
        raise InferComSummaryPipelineError("fixture expected_task_count must equal its selected task count")
    canonical_tasks = sorted((dict(task) for task in tasks), key=lambda row: (row["repository"], row["task_id"]))
    if list(tasks) != canonical_tasks:
        raise InferComSummaryPipelineError("summary tasks must use repository/task order")
    task_ids = [f"{task['repository']}\0{task['task_id']}" for task in canonical_tasks]
    payload: dict[str, Any] = {
        "schema": INFERCOM_SUMMARY_INPUT_PACK_SCHEMA,
        "source_revision": INFERCOM_SOURCE_REVISION,
        "exporter_version": INFERCOM_SUMMARY_EXPORTER_VERSION,
        "mode": mode,
        "dataset": {
            "language": "python",
            "name": dataset_name,
            "sha256": dataset_sha256,
            "source_revision": dataset_source_revision,
            "expected_task_count": expected_task_count,
            "selected_task_count": len(canonical_tasks),
            "task_order_sha256": sha256_text(canonical_json(task_ids)),
        },
        "draft_artifact_sha256": draft_artifact_sha256,
        "candidate_scope_manifest_sha256": candidate_scope_manifest_sha256,
        "upstream_contract": {
            "prompt_template": prompt_template,
            "prompt_template_path": "utils/python.prompt",
            "prompt_template_sha256": INFERCOM_PYTHON_PROMPT_TEMPLATE_SHA256,
            "prompt_template_source_sha256": INFERCOM_PYTHON_PROMPT_SHA256,
            "query_implementation_path": "build_func_prompt.py",
            "query_implementation_sha256": INFERCOM_QUERY_IMPLEMENTATION_SHA256,
            "summary_implementation_path": "utils/summarize_code.py",
            "summary_implementation_sha256": INFERCOM_SUMMARY_IMPLEMENTATION_SHA256,
            "postprocess": "lowercase/remove-known-summary-prefixes/strip",
        },
        "tasks": canonical_tasks,
    }
    validate_infercom_summary_input_pack(payload)
    return payload


def validate_infercom_summary_input_pack(payload: Mapping[str, Any]) -> None:
    """Validate all task, ordering, content, and protocol hashes in a pack."""

    _expect_keys(
        payload,
        {
            "schema",
            "source_revision",
            "exporter_version",
            "mode",
            "dataset",
            "draft_artifact_sha256",
            "candidate_scope_manifest_sha256",
            "upstream_contract",
            "tasks",
        },
        "InferCom summary input pack",
    )
    _literal(payload["schema"], INFERCOM_SUMMARY_INPUT_PACK_SCHEMA, "input-pack schema")
    _literal(payload["source_revision"], INFERCOM_SOURCE_REVISION, "InferCom source revision")
    _literal(payload["exporter_version"], INFERCOM_SUMMARY_EXPORTER_VERSION, "exporter version")
    mode = _canonical_string(payload["mode"], "mode")
    if mode not in {"full_dataset", "fixture"}:
        raise InferComSummaryPipelineError("input-pack mode is unsupported")
    _sha256(payload["draft_artifact_sha256"], "draft artifact SHA-256")
    scope_sha = payload["candidate_scope_manifest_sha256"]
    if scope_sha is not None:
        _sha256(scope_sha, "candidate scope manifest SHA-256")

    contract = _object(payload["upstream_contract"], "upstream contract")
    _expect_keys(
        contract,
        {
            "prompt_template",
            "prompt_template_path",
            "prompt_template_sha256",
            "prompt_template_source_sha256",
            "query_implementation_path",
            "query_implementation_sha256",
            "summary_implementation_path",
            "summary_implementation_sha256",
            "postprocess",
        },
        "upstream contract",
    )
    template = _text(contract["prompt_template"], "prompt template", allow_empty=False)
    if template.count("@{}@") != 1 or sha256_text(template) != INFERCOM_PYTHON_PROMPT_TEMPLATE_SHA256:
        raise InferComSummaryPipelineError("official InferCom Python prompt does not match")
    literals = {
        "prompt_template_path": "utils/python.prompt",
        "prompt_template_sha256": INFERCOM_PYTHON_PROMPT_TEMPLATE_SHA256,
        "prompt_template_source_sha256": INFERCOM_PYTHON_PROMPT_SHA256,
        "query_implementation_path": "build_func_prompt.py",
        "query_implementation_sha256": INFERCOM_QUERY_IMPLEMENTATION_SHA256,
        "summary_implementation_path": "utils/summarize_code.py",
        "summary_implementation_sha256": INFERCOM_SUMMARY_IMPLEMENTATION_SHA256,
        "postprocess": "lowercase/remove-known-summary-prefixes/strip",
    }
    for key, expected in literals.items():
        _literal(contract[key], expected, key)

    dataset = _object(payload["dataset"], "dataset")
    _expect_keys(
        dataset,
        {
            "language",
            "name",
            "sha256",
            "source_revision",
            "expected_task_count",
            "selected_task_count",
            "task_order_sha256",
        },
        "dataset",
    )
    _literal(dataset["language"], "python", "dataset language")
    _canonical_string(dataset["name"], "dataset name")
    _canonical_string(dataset["source_revision"], "dataset source revision")
    _sha256(dataset["sha256"], "dataset SHA-256")
    expected_count = _positive_integer(dataset["expected_task_count"], "expected task count")
    selected_count = _positive_integer(dataset["selected_task_count"], "selected task count")

    tasks = _array(payload["tasks"], "tasks")
    if len(tasks) != selected_count:
        raise InferComSummaryPipelineError("selected task count does not match the task rows")
    if mode == "full_dataset" and selected_count != expected_count:
        raise InferComSummaryPipelineError("full-dataset pack is incomplete")
    if mode == "fixture" and selected_count != expected_count:
        raise InferComSummaryPipelineError("fixture task count is inconsistent")
    identities: list[tuple[str, str]] = []
    task_order: list[str] = []
    for raw in tasks:
        row = _object(raw, "task input")
        _validate_task_input(row)
        identity = (str(row["repository"]), str(row["task_id"]))
        if identity in identities:
            raise InferComSummaryPipelineError("input pack contains a duplicate task")
        identities.append(identity)
        task_order.append(f"{identity[0]}\0{identity[1]}")
        if row["candidate_scope"] is not None and scope_sha is None:
            raise InferComSummaryPipelineError("task scope is present without a sealed scope manifest")
    if identities != sorted(identities):
        raise InferComSummaryPipelineError("tasks must use repository/task order")
    if sha256_text(canonical_json(task_order)) != _sha256(dataset["task_order_sha256"], "task order SHA-256"):
        raise InferComSummaryPipelineError("task order checksum does not match")


def validate_infercom_summary_raw_results(
    payload: Mapping[str, Any],
    input_pack: Mapping[str, Any],
    *,
    input_pack_sha256: str,
) -> None:
    """Require a one-for-one, in-order response for every packed input."""

    validate_infercom_summary_input_pack(input_pack)
    _expect_keys(
        payload,
        {
            "schema",
            "source_revision",
            "input_pack_sha256",
            "mode",
            "model",
            "backend",
            "tasks",
        },
        "InferCom raw results",
    )
    _literal(payload["schema"], INFERCOM_SUMMARY_RAW_RESULTS_SCHEMA, "raw-results schema")
    _literal(payload["source_revision"], INFERCOM_SOURCE_REVISION, "InferCom source revision")
    _literal(payload["mode"], input_pack["mode"], "raw-results mode")
    if _sha256(payload["input_pack_sha256"], "input pack SHA-256") != _sha256(
        input_pack_sha256, "expected input pack SHA-256"
    ):
        raise InferComSummaryPipelineError("raw results bind a different input pack")
    _validate_model(_object(payload["model"], "model"))
    _validate_backend(_object(payload["backend"], "backend"))

    packed_tasks = _array(input_pack["tasks"], "packed tasks")
    raw_tasks = _array(payload["tasks"], "raw-result tasks")
    if len(raw_tasks) != len(packed_tasks):
        raise InferComSummaryPipelineError("raw results do not cover every packed task")
    for packed, raw in zip(packed_tasks, raw_tasks, strict=True):
        packed_task = _object(packed, "packed task")
        raw_task = _object(raw, "raw-result task")
        _expect_keys(
            raw_task,
            {
                "repository",
                "task_id",
                "repository_revision",
                "task_hash",
                "view_hash",
                "functions",
                "queries",
            },
            "raw-result task",
        )
        for key in ("repository", "task_id", "repository_revision", "task_hash", "view_hash"):
            _literal(raw_task[key], packed_task[key], f"raw-result task {key}")
        _validate_raw_rows(
            _array(raw_task["functions"], "raw function results"),
            _array(packed_task["functions"], "packed functions"),
            kind="function",
        )
        _validate_raw_rows(
            _array(raw_task["queries"], "raw query results"),
            _array(packed_task["queries"], "packed queries"),
            kind="query",
        )


def convert_infercom_summary_results(
    input_pack: Mapping[str, Any],
    raw_results: Mapping[str, Any],
    *,
    input_pack_sha256: str,
    raw_results_sha256: str,
) -> tuple[tuple[dict[str, Any], ...], dict[str, Any]]:
    """Convert controlled raw responses into v1 summary payloads and receipt."""

    validate_infercom_summary_raw_results(
        raw_results,
        input_pack,
        input_pack_sha256=input_pack_sha256,
    )
    raw_digest = _sha256(raw_results_sha256, "raw results SHA-256")
    artifacts: list[dict[str, Any]] = []
    receipt_tasks: list[dict[str, Any]] = []
    model = dict(_object(raw_results["model"], "model"))
    backend = dict(_object(raw_results["backend"], "backend"))
    for packed_raw, result_raw in zip(
        _array(input_pack["tasks"], "packed tasks"),
        _array(raw_results["tasks"], "result tasks"),
        strict=True,
    ):
        packed = _object(packed_raw, "packed task")
        results = _object(result_raw, "result task")
        functions = [
            {
                "function_id": source["function_id"],
                "body_sha256": source["body_sha256"],
                "summary": _official_postprocess(result["response"]),
            }
            for source, result in zip(packed["functions"], results["functions"], strict=True)
        ]
        queries = [
            {
                "task_id": packed["task_id"],
                "code_sha256": source["code_sha256"],
                "summary": _official_postprocess(result["response"]),
            }
            for source, result in zip(packed["queries"], results["queries"], strict=True)
        ]
        artifact = {
            "schema": INFERCOM_SUMMARY_SCHEMA,
            "source_revision": INFERCOM_SOURCE_REVISION,
            "repository_revision": packed["repository_revision"],
            "model_id": model["model_id"],
            "model_revision": model["model_revision"],
            "model_checksum_sha256": model["model_checksum_sha256"],
            "functions": functions,
            "queries": queries,
        }
        artifact_bytes = canonical_json_bytes(artifact)
        artifacts.append(artifact)
        receipt_tasks.append(
            {
                "repository": packed["repository"],
                "task_id": packed["task_id"],
                "repository_revision": packed["repository_revision"],
                "task_hash": packed["task_hash"],
                "view_hash": packed["view_hash"],
                "path": safe_artifact_relative_path(str(packed["repository"]), str(packed["task_id"])).as_posix(),
                "function_count": len(functions),
                "query_count": len(queries),
                "artifact_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
            }
        )
    manifest = {
        "schema": INFERCOM_SUMMARY_CONVERSION_MANIFEST_SCHEMA,
        "source_revision": INFERCOM_SOURCE_REVISION,
        "converter_version": INFERCOM_SUMMARY_CONVERTER_VERSION,
        "mode": input_pack["mode"],
        "input_pack_sha256": _sha256(input_pack_sha256, "input pack SHA-256"),
        "raw_results_sha256": raw_digest,
        "model": model,
        "backend": backend,
        "tasks": receipt_tasks,
    }
    validate_infercom_summary_conversion_manifest(manifest)
    return tuple(artifacts), manifest


def validate_infercom_summary_conversion_manifest(payload: Mapping[str, Any]) -> None:
    _expect_keys(
        payload,
        {
            "schema",
            "source_revision",
            "converter_version",
            "mode",
            "input_pack_sha256",
            "raw_results_sha256",
            "model",
            "backend",
            "tasks",
        },
        "conversion manifest",
    )
    _literal(payload["schema"], INFERCOM_SUMMARY_CONVERSION_MANIFEST_SCHEMA, "manifest schema")
    _literal(payload["source_revision"], INFERCOM_SOURCE_REVISION, "InferCom source revision")
    _literal(payload["converter_version"], INFERCOM_SUMMARY_CONVERTER_VERSION, "converter version")
    if payload["mode"] not in {"full_dataset", "fixture"}:
        raise InferComSummaryPipelineError("conversion manifest mode is unsupported")
    _sha256(payload["input_pack_sha256"], "input pack SHA-256")
    _sha256(payload["raw_results_sha256"], "raw results SHA-256")
    _validate_model(_object(payload["model"], "model"))
    _validate_backend(_object(payload["backend"], "backend"))
    identities: list[tuple[str, str]] = []
    for raw in _array(payload["tasks"], "manifest tasks"):
        row = _object(raw, "manifest task")
        _expect_keys(
            row,
            {
                "repository",
                "task_id",
                "repository_revision",
                "task_hash",
                "view_hash",
                "path",
                "function_count",
                "query_count",
                "artifact_sha256",
            },
            "manifest task",
        )
        identity = (
            _canonical_string(row["repository"], "repository"),
            _canonical_string(row["task_id"], "task ID"),
        )
        identities.append(identity)
        _canonical_string(row["repository_revision"], "repository revision")
        _sha256(row["task_hash"], "task hash")
        _sha256(row["view_hash"], "view hash")
        expected_path = safe_artifact_relative_path(identity[0], identity[1]).as_posix()
        _literal(row["path"], expected_path, "summary artifact path")
        _nonnegative_integer(row["function_count"], "function count")
        _positive_integer(row["query_count"], "query count")
        _sha256(row["artifact_sha256"], "artifact SHA-256")
    if not identities or identities != sorted(set(identities)):
        raise InferComSummaryPipelineError("manifest tasks must be non-empty, sorted, and unique")


def load_strict_json_object(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    max_bytes: int = _MAX_JSON_BYTES,
) -> tuple[dict[str, Any], str]:
    """Load a sealed UTF-8 JSON object without links, env files, or constants."""

    artifact = Path(path)
    if any(part.lower() == ".env" or part.lower().startswith(".env.") for part in artifact.parts):
        raise InferComSummaryPipelineError("environment files cannot be summary interchange")
    if artifact.suffix.lower() != ".json":
        raise InferComSummaryPipelineError("summary interchange must use a .json suffix")
    if artifact.is_symlink() or any(parent.is_symlink() for parent in artifact.parents):
        raise InferComSummaryPipelineError("summary interchange cannot use symbolic links")
    if not artifact.is_file():
        raise InferComSummaryPipelineError("summary interchange is not a regular file")
    try:
        if artifact.stat().st_size > max_bytes:
            raise InferComSummaryPipelineError("summary interchange exceeds the size limit")
        raw = artifact.read_bytes()
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise InferComSummaryPipelineError("summary interchange is not strict UTF-8 JSON") from error
    if not isinstance(payload, dict):
        raise InferComSummaryPipelineError("summary interchange root must be an object")
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and not hmac.compare_digest(
        digest, _sha256(expected_sha256, "expected artifact SHA-256")
    ):
        raise InferComSummaryPipelineError("summary interchange checksum does not match")
    return payload, digest


def safe_artifact_relative_path(repository: str, task_id: str) -> Path:
    """Map canonical CrossCodeEval identities to the configured artifact layout."""

    repository = _canonical_string(repository, "repository")
    task_id = _canonical_string(task_id, "task ID")
    if _CANONICAL_COMPONENT_RE.fullmatch(repository) is None:
        raise InferComSummaryPipelineError("repository is unsafe as an artifact path component")
    if _CANONICAL_COMPONENT_RE.fullmatch(task_id) is None:
        raise InferComSummaryPipelineError("task ID is unsafe as an artifact path component")
    return Path(repository) / f"{task_id}.summaries.json"


def _function_input_row(ordinal: int, record: FunctionRecord) -> dict[str, Any]:
    path = normalize_repository_path(record.path)
    body = _text(record.body, "function body", allow_empty=False)
    body_sha256 = sha256_text(body)
    identity = {
        "body_sha256": body_sha256,
        "function_id": record.function_id,
        "path": path,
    }
    return {
        "ordinal": ordinal,
        "input_id": input_id("function", identity),
        "function_id": record.function_id,
        "path": path,
        "qualified_name": _canonical_string(record.qualified_name, "qualified name"),
        "start_line": record.start_line,
        "end_line": record.end_line,
        "parser_backend": _canonical_string(record.parser_backend, "parser backend"),
        "body": body,
        "body_sha256": body_sha256,
    }


def _validate_task_input(payload: Mapping[str, Any]) -> None:
    _expect_keys(
        payload,
        {
            "repository",
            "task_id",
            "file_path",
            "language",
            "repository_revision",
            "repository_dirty",
            "task_hash",
            "view_hash",
            "draft",
            "candidate_scope",
            "functions",
            "queries",
            "target_exclusion_audit",
        },
        "task input",
    )
    repository = _canonical_string(payload["repository"], "repository")
    task_id = _canonical_string(payload["task_id"], "task ID")
    target_path = normalize_repository_path(_canonical_string(payload["file_path"], "target path"))
    _literal(payload["language"], "python", "task language")
    revision = _canonical_string(payload["repository_revision"], "repository revision")
    if not isinstance(payload["repository_dirty"], bool):
        raise InferComSummaryPipelineError("repository_dirty must be boolean")
    task_hash = _sha256(payload["task_hash"], "task hash")
    view_hash = _sha256(payload["view_hash"], "view hash")

    draft = _object(payload["draft"], "draft")
    _expect_keys(
        draft,
        {
            "draft_prompt_sha256",
            "generation_parameters_sha256",
            "model_id",
            "postprocessed_draft",
            "postprocessed_draft_sha256",
            "provider_id",
            "request_fingerprint",
        },
        "draft",
    )
    _sha256(draft["draft_prompt_sha256"], "draft prompt SHA-256")
    _sha256(draft["generation_parameters_sha256"], "generation parameters SHA-256")
    _canonical_string(draft["model_id"], "draft model ID")
    _canonical_string(draft["provider_id"], "draft provider ID")
    _sha256(draft["request_fingerprint"], "draft request fingerprint")
    draft_text = _text(draft["postprocessed_draft"], "postprocessed draft", allow_empty=True)
    if sha256_text(draft_text) != _sha256(draft["postprocessed_draft_sha256"], "postprocessed draft SHA-256"):
        raise InferComSummaryPipelineError("postprocessed draft checksum does not match")

    scope = payload["candidate_scope"]
    if scope is not None:
        scope_row = _object(scope, "candidate scope")
        _expect_keys(
            scope_row,
            {"allowed_files_sha256", "external_budget", "intent_sha256", "mode"},
            "candidate scope",
        )
        _sha256(scope_row["allowed_files_sha256"], "allowed-files SHA-256")
        _nonnegative_integer(scope_row["external_budget"], "external budget")
        _sha256(scope_row["intent_sha256"], "intent SHA-256")
        if scope_row["mode"] not in {mode.value for mode in ArchGenMode}:
            raise InferComSummaryPipelineError("candidate scope mode is unsupported")

    functions = _array(payload["functions"], "functions")
    function_order: list[tuple[str, int, int, str]] = []
    function_ids: set[str] = set()
    for expected_ordinal, raw in enumerate(functions):
        row = _object(raw, "function input")
        _expect_keys(
            row,
            {
                "ordinal",
                "input_id",
                "function_id",
                "path",
                "qualified_name",
                "start_line",
                "end_line",
                "parser_backend",
                "body",
                "body_sha256",
            },
            "function input",
        )
        _literal(row["ordinal"], expected_ordinal, "function ordinal")
        function_id = _canonical_string(row["function_id"], "function ID")
        if _FUNCTION_ID_RE.fullmatch(function_id) is None:
            raise InferComSummaryPipelineError("function ID is not canonical")
        path = normalize_repository_path(_canonical_string(row["path"], "function path"))
        if path == target_path:
            raise InferComSummaryPipelineError("current target appears in function inputs")
        qualified_name = _canonical_string(row["qualified_name"], "qualified name")
        start_line = _positive_integer(row["start_line"], "start line")
        end_line = _positive_integer(row["end_line"], "end line")
        if end_line < start_line:
            raise InferComSummaryPipelineError("function line interval is invalid")
        _canonical_string(row["parser_backend"], "parser backend")
        body = _text(row["body"], "function body", allow_empty=False)
        body_sha256 = _sha256(row["body_sha256"], "function body SHA-256")
        if sha256_text(body) != body_sha256:
            raise InferComSummaryPipelineError("function body checksum does not match")
        expected_id = input_id(
            "function",
            {"body_sha256": body_sha256, "function_id": function_id, "path": path},
        )
        if _sha256(row["input_id"], "function input ID") != expected_id:
            raise InferComSummaryPipelineError("function input ID does not match its content")
        if expected_id in function_ids:
            raise InferComSummaryPipelineError("duplicate function input ID")
        function_ids.add(expected_id)
        function_order.append((path, start_line, end_line, qualified_name))
    if function_order != sorted(function_order):
        raise InferComSummaryPipelineError("function inputs do not use source order")

    queries = _array(payload["queries"], "queries")
    if not queries:
        raise InferComSummaryPipelineError("task input has no FSR query")
    query_ids: set[str] = set()
    code_hashes: set[str] = set()
    for expected_ordinal, raw in enumerate(queries):
        row = _object(raw, "query input")
        _expect_keys(
            row,
            {
                "ordinal",
                "input_id",
                "task_id",
                "roles",
                "retrieval_query",
                "retrieval_query_sha256",
                "code",
                "code_sha256",
            },
            "query input",
        )
        _literal(row["ordinal"], expected_ordinal, "query ordinal")
        _literal(row["task_id"], task_id, "query task ID")
        roles = _array(row["roles"], "query roles")
        if not roles or roles != [role for role in ("baseline", "archgen") if role in roles]:
            raise InferComSummaryPipelineError("query roles must be unique and use baseline/archgen order")
        retrieval_query = _text(row["retrieval_query"], "retrieval query", allow_empty=True)
        if sha256_text(retrieval_query) != _sha256(row["retrieval_query_sha256"], "retrieval query SHA-256"):
            raise InferComSummaryPipelineError("retrieval query checksum does not match")
        code = _text(row["code"], "FSR query code", allow_empty=False)
        code_sha256 = _sha256(row["code_sha256"], "FSR query code SHA-256")
        if sha256_text(code) != code_sha256:
            raise InferComSummaryPipelineError("FSR query code checksum does not match")
        _uer, expected_code = _infercom_queries(retrieval_query, draft_text)
        if code != expected_code:
            raise InferComSummaryPipelineError("FSR query is not derived from the sealed draft")
        expected_id = input_id(
            "query",
            {
                "code_sha256": code_sha256,
                "repository": repository,
                "repository_revision": revision,
                "task_id": task_id,
                "view_hash": view_hash,
            },
        )
        if _sha256(row["input_id"], "query input ID") != expected_id:
            raise InferComSummaryPipelineError("query input ID does not match its content")
        if expected_id in query_ids or code_sha256 in code_hashes:
            raise InferComSummaryPipelineError("duplicate FSR query input")
        query_ids.add(expected_id)
        code_hashes.add(code_sha256)

    audit = _object(payload["target_exclusion_audit"], "target exclusion audit")
    _expect_keys(
        audit,
        {
            "candidate_paths_before_load",
            "current_target_in_candidate_paths",
            "current_target_in_loaded_function_shards",
            "exclude_before_read",
            "loaded_function_paths",
            "loaded_function_paths_sha256",
            "passed",
            "target_path",
        },
        "target exclusion audit",
    )
    candidate_paths = tuple(
        normalize_repository_path(_canonical_string(value, "candidate path"))
        for value in _array(audit["candidate_paths_before_load"], "candidate paths")
    )
    loaded_paths = tuple(
        normalize_repository_path(_canonical_string(value, "loaded path"))
        for value in _array(audit["loaded_function_paths"], "loaded paths")
    )
    if candidate_paths != tuple(sorted(set(candidate_paths))) or target_path in candidate_paths:
        raise InferComSummaryPipelineError("candidate paths are not sorted, unique, and target-free")
    if loaded_paths != tuple(sorted(set(loaded_paths))) or target_path in loaded_paths:
        raise InferComSummaryPipelineError("loaded function paths are not sorted, unique, and target-free")
    if not set(loaded_paths).issubset(candidate_paths):
        raise InferComSummaryPipelineError("loaded function paths escape the candidate paths")
    if sha256_text(canonical_json(list(loaded_paths))) != _sha256(
        audit["loaded_function_paths_sha256"], "loaded paths SHA-256"
    ):
        raise InferComSummaryPipelineError("loaded function path checksum does not match")
    _literal(audit["target_path"], target_path, "audit target path")
    for flag in (
        "current_target_in_candidate_paths",
        "current_target_in_loaded_function_shards",
    ):
        _literal(audit[flag], False, flag)
    _literal(audit["exclude_before_read"], True, "exclude_before_read")
    _literal(audit["passed"], True, "audit passed")
    del task_hash


def _validate_raw_rows(raw_rows: Sequence[Any], packed_rows: Sequence[Any], *, kind: str) -> None:
    if len(raw_rows) != len(packed_rows):
        raise InferComSummaryPipelineError(f"raw {kind} results do not cover every input")
    seen: set[str] = set()
    content_key = "body_sha256" if kind == "function" else "code_sha256"
    identity_key = "function_id" if kind == "function" else "task_id"
    for expected_ordinal, (raw_value, packed_value) in enumerate(zip(raw_rows, packed_rows, strict=True)):
        raw = _object(raw_value, f"raw {kind} result")
        packed = _object(packed_value, f"packed {kind} input")
        _expect_keys(
            raw,
            {"ordinal", "input_id", identity_key, content_key, "response", "response_sha256"},
            f"raw {kind} result",
        )
        _literal(raw["ordinal"], expected_ordinal, f"raw {kind} ordinal")
        for key in ("input_id", identity_key, content_key):
            _literal(raw[key], packed.get(key, packed.get("task_id")), f"raw {kind} {key}")
        input_digest = _sha256(raw["input_id"], f"raw {kind} input ID")
        if input_digest in seen:
            raise InferComSummaryPipelineError(f"raw {kind} results contain a duplicate input ID")
        seen.add(input_digest)
        response = _text(raw["response"], f"raw {kind} response", allow_empty=False)
        if sha256_text(response) != _sha256(raw["response_sha256"], "response SHA-256"):
            raise InferComSummaryPipelineError(f"raw {kind} response checksum does not match")
        _official_postprocess(response)


def _validate_model(payload: Mapping[str, Any]) -> None:
    _expect_keys(
        payload,
        {"model_id", "model_revision", "model_checksum_sha256"},
        "summary model",
    )
    _canonical_string(payload["model_id"], "model ID")
    _canonical_string(payload["model_revision"], "model revision")
    _sha256(payload["model_checksum_sha256"], "model checksum")


def _validate_backend(payload: Mapping[str, Any]) -> None:
    _expect_keys(
        payload,
        {"backend_id", "backend_version", "backend_config_sha256"},
        "summary backend",
    )
    _canonical_string(payload["backend_id"], "backend ID")
    _canonical_string(payload["backend_version"], "backend version")
    _sha256(payload["backend_config_sha256"], "backend configuration checksum")


def _official_postprocess(value: Any) -> str:
    response = _text(value, "summary response", allow_empty=False)
    summary = (
        response.lower()
        .replace("here is the summary:", "")
        .replace("summary:", "")
        .replace("summarize the code:", "")
        .strip()
    )
    return _canonical_string(summary, "postprocessed summary")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise InferComSummaryPipelineError("JSON contains a duplicate object key")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> NoReturn:
    del value
    raise InferComSummaryPipelineError("JSON contains a non-finite number")


def _expect_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise InferComSummaryPipelineError(f"{label} has missing or unknown fields")


def _literal(value: Any, expected: Any, label: str) -> None:
    if type(value) is not type(expected) or value != expected:
        raise InferComSummaryPipelineError(f"{label} does not match the sealed identity")


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InferComSummaryPipelineError(f"{label} must be an object")
    return value


def _array(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise InferComSummaryPipelineError(f"{label} must be an array")
    return value


def _canonical_string(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or _CONTROL_RE.search(value)
        or "\n" in value
        or "\t" in value
    ):
        raise InferComSummaryPipelineError(f"{label} must be a non-empty canonical string")
    return value


def _text(value: Any, label: str, *, allow_empty: bool) -> str:
    if not isinstance(value, str) or _CONTROL_RE.search(value):
        raise InferComSummaryPipelineError(f"{label} must be canonical text")
    if not allow_empty and not value.strip():
        raise InferComSummaryPipelineError(f"{label} must not be empty")
    return value


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise InferComSummaryPipelineError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InferComSummaryPipelineError(f"{label} must be a positive integer")
    return value


def _nonnegative_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InferComSummaryPipelineError(f"{label} must be a non-negative integer")
    return value


def finite_number(value: Any, label: str) -> float:
    """Public helper used by external producers validating numeric metadata."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InferComSummaryPipelineError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise InferComSummaryPipelineError(f"{label} must be finite")
    return result


__all__ = [
    "INFERCOM_PYTHON_PROMPT_SHA256",
    "INFERCOM_PYTHON_PROMPT_TEMPLATE_SHA256",
    "INFERCOM_QUERY_IMPLEMENTATION_SHA256",
    "INFERCOM_SUMMARY_CONVERSION_MANIFEST_SCHEMA",
    "INFERCOM_SUMMARY_IMPLEMENTATION_SHA256",
    "INFERCOM_SUMMARY_INPUT_PACK_SCHEMA",
    "INFERCOM_SUMMARY_RAW_RESULTS_SCHEMA",
    "InferComSummaryPipelineError",
    "build_infercom_summary_input_pack",
    "build_infercom_summary_task_input",
    "canonical_json_bytes",
    "convert_infercom_summary_results",
    "infercom_task_hash",
    "load_strict_json_object",
    "safe_artifact_relative_path",
    "sha256_text",
    "validate_infercom_summary_conversion_manifest",
    "validate_infercom_summary_input_pack",
    "validate_infercom_summary_raw_results",
]
