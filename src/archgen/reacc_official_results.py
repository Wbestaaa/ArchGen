"""Safe interchange and conversion for pinned official ReACC results.

The upstream ReACC environments use integer document IDs and may emit Python
``pickle`` files.  This module deliberately accepts neither executable formats
nor arbitrary upstream objects.  It consumes only strict UTF-8 JSON whose
integer IDs are bound to a checksum-pinned :mod:`archgen.reacc_input_pack`, and
converts the reviewed responses into the runtime ReACC v2 artifacts.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from .baseline_artifacts import (
    REACC_DENSE_BACKEND_ID,
    REACC_DENSE_MODEL_ID,
    REACC_DENSE_SCHEMA,
    REACC_DENSE_VECTOR_CANDIDATE_DEPTH,
    REACC_DENSE_VECTOR_COUNT,
    REACC_SOURCE_REVISION,
    REACC_SPARSE_BACKEND_ID,
    REACC_SPARSE_CANDIDATE_DEPTH,
    REACC_SPARSE_SCHEMA,
    BaselineArtifactError,
    load_reacc_dense_score_artifact,
    load_reacc_sparse_score_artifact,
)
from .reacc_input_pack import validate_reacc_input_pack

REACC_OFFICIAL_DENSE_RESULT_SCHEMA = "archgen.reacc.official-dense-result/v1"
REACC_OFFICIAL_SPARSE_RESULT_SCHEMA = "archgen.reacc.official-sparse-result/v1"
REACC_CONVERSION_RECEIPT_SCHEMA = "archgen.reacc.official-result-conversion-receipt/v1"
REACC_OFFICIAL_CONVERTER_VERSION = "archgen-reacc-official-result-converter-v1"

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_MAX_JSON_BYTES = 512 * 1024 * 1024


class ReACCOfficialResultError(ValueError):
    """Raised when an official result cannot be bound to its exact input."""


@dataclass(frozen=True, slots=True)
class LoadedJSONArtifact:
    """Strict JSON payload paired with the digest of the bytes that were read."""

    payload: dict[str, Any]
    artifact_sha256: str


@dataclass(frozen=True, slots=True)
class ConvertedReACCArtifacts:
    """Canonical runtime payloads generated from one reviewed result pair."""

    dense: dict[str, Any]
    sparse: dict[str, Any]


def load_reacc_input_pack_file(
    path: str | Path,
    *,
    expected_sha256: str,
) -> LoadedJSONArtifact:
    """Load and checksum-bind a deterministic ReACC input pack."""

    loaded = _load_strict_json(path, label="ReACC input pack")
    _expect_digest(loaded.artifact_sha256, expected_sha256, "ReACC input pack")
    try:
        validate_reacc_input_pack(loaded.payload)
    except ValueError as error:
        raise ReACCOfficialResultError("ReACC input pack failed its protocol validation") from error
    return loaded


def load_reacc_official_dense_result(
    path: str | Path,
    *,
    expected_sha256: str,
    input_pack: Mapping[str, Any],
    input_pack_sha256: str,
    expected_backend_version: str,
    expected_model_revision: str,
    expected_model_checksum_sha256: str,
) -> LoadedJSONArtifact:
    """Load a controlled dense response and verify every pack identity."""

    loaded = _load_strict_json(path, label="official ReACC dense result")
    _expect_digest(loaded.artifact_sha256, expected_sha256, "official ReACC dense result")
    _validate_dense_result(
        loaded.payload,
        input_pack=input_pack,
        input_pack_sha256=input_pack_sha256,
        expected_backend_version=expected_backend_version,
        expected_model_revision=expected_model_revision,
        expected_model_checksum_sha256=expected_model_checksum_sha256,
    )
    return loaded


def load_reacc_official_sparse_result(
    path: str | Path,
    *,
    expected_sha256: str,
    input_pack: Mapping[str, Any],
    input_pack_sha256: str,
    expected_backend_version: str,
    expected_backend_config_sha256: str,
) -> LoadedJSONArtifact:
    """Load a controlled sparse response and verify every pack identity."""

    loaded = _load_strict_json(path, label="official ReACC sparse result")
    _expect_digest(loaded.artifact_sha256, expected_sha256, "official ReACC sparse result")
    _validate_sparse_result(
        loaded.payload,
        input_pack=input_pack,
        input_pack_sha256=input_pack_sha256,
        expected_backend_version=expected_backend_version,
        expected_backend_config_sha256=expected_backend_config_sha256,
    )
    return loaded


def convert_reacc_official_results(
    *,
    input_pack: Mapping[str, Any],
    input_pack_sha256: str,
    dense_result: Mapping[str, Any],
    sparse_result: Mapping[str, Any],
    expected_dense_backend_version: str,
    expected_dense_model_revision: str,
    expected_dense_model_checksum_sha256: str,
    expected_sparse_backend_version: str,
    expected_sparse_backend_config_sha256: str,
) -> ConvertedReACCArtifacts:
    """Validate a result pair and convert its integer IDs to ReACC v2 rows."""

    try:
        validate_reacc_input_pack(input_pack)
    except ValueError as error:
        raise ReACCOfficialResultError("ReACC input pack failed its protocol validation") from error
    pack_digest = _sha256(input_pack_sha256, "input pack SHA-256")
    _validate_dense_result(
        dense_result,
        input_pack=input_pack,
        input_pack_sha256=pack_digest,
        expected_backend_version=expected_dense_backend_version,
        expected_model_revision=expected_dense_model_revision,
        expected_model_checksum_sha256=expected_dense_model_checksum_sha256,
    )
    _validate_sparse_result(
        sparse_result,
        input_pack=input_pack,
        input_pack_sha256=pack_digest,
        expected_backend_version=expected_sparse_backend_version,
        expected_backend_config_sha256=expected_sparse_backend_config_sha256,
    )

    task = _object(input_pack["task"], "input pack task")
    chunks = [
        {
            "path": row["path"],
            "index": row["index"],
            "content_sha256": row["content_sha256"],
        }
        for raw in _array(input_pack["chunks"], "input pack chunks")
        for row in [_object(raw, "input pack chunk")]
    ]
    dense_queries = []
    for raw in _array(dense_result["queries"], "dense queries"):
        row = _object(raw, "dense query")
        dense_queries.append(
            {
                "query_sha256": row["query_sha256"],
                "corpus_sha256": row["corpus_sha256"],
                "corpus_ordinals": list(row["corpus_chunk_ids"]),
                "vector_candidate_depth": row["vector_candidate_depth"],
                "actual_vector_hit_count": row["actual_vector_hit_count"],
                "scores": [
                    list(_object(score, "dense score row")["vector_scores"])
                    for score in _array(row["scores"], "dense scores")
                ],
                "vector_hits": [
                    {
                        "rank": hit["rank"],
                        "chunk_ordinal": hit["chunk_id"],
                        "score": hit["score"],
                    }
                    for raw_hit in _array(row["vector_hits"], "dense vector hits")
                    for hit in [_object(raw_hit, "dense vector hit")]
                ],
            }
        )
    sparse_queries = []
    for raw in _array(sparse_result["queries"], "sparse queries"):
        row = _object(raw, "sparse query")
        returned = [_object(item, "sparse returned row") for item in _array(row["returned"], "returned")]
        sparse_queries.append(
            {
                "query_sha256": row["query_sha256"],
                "corpus_sha256": row["corpus_sha256"],
                "corpus_ordinals": list(row["corpus_chunk_ids"]),
                "candidate_depth": row["candidate_depth"],
                "actual_returned_count": row["actual_returned_count"],
                "missing_score_floor": min((float(item["score"]) for item in returned), default=0.0),
                "returned": [
                    {
                        "rank": item["rank"],
                        "chunk_ordinal": item["chunk_id"],
                        "score": item["score"],
                    }
                    for item in returned
                ],
            }
        )

    return ConvertedReACCArtifacts(
        dense={
            "schema": REACC_DENSE_SCHEMA,
            "source_revision": REACC_SOURCE_REVISION,
            "repository_revision": task["repository_revision"],
            "backend_id": REACC_DENSE_BACKEND_ID,
            "backend_version": dense_result["backend_version"],
            "model_id": REACC_DENSE_MODEL_ID,
            "model_revision": dense_result["model_revision"],
            "model_checksum_sha256": dense_result["model_checksum_sha256"],
            "vector_count": REACC_DENSE_VECTOR_COUNT,
            "chunks": chunks,
            "queries": dense_queries,
        },
        sparse={
            "schema": REACC_SPARSE_SCHEMA,
            "source_revision": REACC_SOURCE_REVISION,
            "repository_revision": task["repository_revision"],
            "backend_id": REACC_SPARSE_BACKEND_ID,
            "backend_version": sparse_result["backend_version"],
            "backend_config_sha256": sparse_result["backend_config_sha256"],
            "chunks": chunks,
            "queries": sparse_queries,
        },
    )


def canonical_reacc_v2_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize a converted payload without permitting non-finite values."""

    _validate_json_value(payload, "converted ReACC artifact")
    return (json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), indent=2) + "\n").encode(
        "utf-8"
    )


def canonical_reacc_conversion_receipt_bytes(payload: Mapping[str, Any]) -> bytes:
    """Validate and canonically serialize one ReACC conversion receipt."""

    validate_reacc_conversion_receipt(payload)
    return (json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), indent=2) + "\n").encode(
        "utf-8"
    )


def load_reacc_conversion_receipt(
    path: str | Path,
    *,
    project_root: str | Path,
    expected_sha256: str | None = None,
) -> LoadedJSONArtifact:
    """Load a receipt and verify its complete raw-to-v2 provenance chain.

    Every referenced path is a normalized project-relative JSON path.  The
    loader rejects symbolic links and verifies the exact bytes of the input
    pack, both controlled raw results, and both runtime v2 artifacts.  It then
    repeats the deterministic conversion and compares its canonical bytes with
    the published v2 files, so a self-consistent but false receipt is rejected.
    """

    root = _canonical_project_root(project_root)
    receipt_path = _resolve_receipt_path(path, project_root=root, label="ReACC conversion receipt")
    loaded = _load_strict_json(receipt_path, label="ReACC conversion receipt")
    if expected_sha256 is not None:
        _expect_digest(loaded.artifact_sha256, expected_sha256, "ReACC conversion receipt")
    validate_reacc_conversion_receipt(loaded.payload)

    input_row = _object(loaded.payload["input_pack"], "conversion receipt input pack")
    raw_rows = _object(loaded.payload["raw_results"], "conversion receipt raw results")
    v2_rows = _object(loaded.payload["v2_artifacts"], "conversion receipt v2 artifacts")
    identities = _object(loaded.payload["identities"], "conversion receipt identities")
    dense_identity = _object(identities["dense"], "conversion receipt dense identity")
    sparse_identity = _object(identities["sparse"], "conversion receipt sparse identity")

    input_path = _receipt_artifact_path(input_row, project_root=root, label="receipt input pack")
    dense_raw_path = _receipt_artifact_path(
        _object(raw_rows["dense"], "receipt dense raw result"),
        project_root=root,
        label="receipt dense raw result",
    )
    sparse_raw_path = _receipt_artifact_path(
        _object(raw_rows["sparse"], "receipt sparse raw result"),
        project_root=root,
        label="receipt sparse raw result",
    )
    dense_v2_path = _receipt_artifact_path(
        _object(v2_rows["dense"], "receipt dense v2 artifact"),
        project_root=root,
        label="receipt dense v2 artifact",
    )
    sparse_v2_path = _receipt_artifact_path(
        _object(v2_rows["sparse"], "receipt sparse v2 artifact"),
        project_root=root,
        label="receipt sparse v2 artifact",
    )
    all_paths = {receipt_path, input_path, dense_raw_path, sparse_raw_path, dense_v2_path, sparse_v2_path}
    if len(all_paths) != 6:
        raise ReACCOfficialResultError("ReACC conversion receipt paths must be pairwise distinct")

    pack = load_reacc_input_pack_file(input_path, expected_sha256=input_row["sha256"])
    dense_raw_row = _object(raw_rows["dense"], "receipt dense raw result")
    sparse_raw_row = _object(raw_rows["sparse"], "receipt sparse raw result")
    dense = load_reacc_official_dense_result(
        dense_raw_path,
        expected_sha256=dense_raw_row["sha256"],
        input_pack=pack.payload,
        input_pack_sha256=pack.artifact_sha256,
        expected_backend_version=dense_identity["backend_version"],
        expected_model_revision=dense_identity["model_revision"],
        expected_model_checksum_sha256=dense_identity["model_checksum_sha256"],
    )
    sparse = load_reacc_official_sparse_result(
        sparse_raw_path,
        expected_sha256=sparse_raw_row["sha256"],
        input_pack=pack.payload,
        input_pack_sha256=pack.artifact_sha256,
        expected_backend_version=sparse_identity["backend_version"],
        expected_backend_config_sha256=sparse_identity["backend_config_sha256"],
    )
    converted = convert_reacc_official_results(
        input_pack=pack.payload,
        input_pack_sha256=pack.artifact_sha256,
        dense_result=dense.payload,
        sparse_result=sparse.payload,
        expected_dense_backend_version=dense_identity["backend_version"],
        expected_dense_model_revision=dense_identity["model_revision"],
        expected_dense_model_checksum_sha256=dense_identity["model_checksum_sha256"],
        expected_sparse_backend_version=sparse_identity["backend_version"],
        expected_sparse_backend_config_sha256=sparse_identity["backend_config_sha256"],
    )
    _verify_exact_v2_artifact(
        dense_v2_path,
        expected_sha256=_object(v2_rows["dense"], "receipt dense v2 artifact")["sha256"],
        expected_bytes=canonical_reacc_v2_bytes(converted.dense),
        label="receipt dense v2 artifact",
    )
    _verify_exact_v2_artifact(
        sparse_v2_path,
        expected_sha256=_object(v2_rows["sparse"], "receipt sparse v2 artifact")["sha256"],
        expected_bytes=canonical_reacc_v2_bytes(converted.sparse),
        label="receipt sparse v2 artifact",
    )
    repository_revision = str(_object(pack.payload["task"], "input pack task")["repository_revision"])
    try:
        load_reacc_dense_score_artifact(
            dense_v2_path,
            expected_repository_revision=repository_revision,
            expected_backend_version=dense_identity["backend_version"],
            expected_model_revision=dense_identity["model_revision"],
            expected_model_checksum_sha256=dense_identity["model_checksum_sha256"],
        )
        load_reacc_sparse_score_artifact(
            sparse_v2_path,
            expected_repository_revision=repository_revision,
            expected_backend_version=sparse_identity["backend_version"],
            expected_backend_config_sha256=sparse_identity["backend_config_sha256"],
        )
    except BaselineArtifactError as error:
        raise ReACCOfficialResultError("ReACC conversion receipt references an invalid runtime artifact") from error
    return loaded


def validate_reacc_conversion_receipt(payload: Mapping[str, Any]) -> None:
    """Validate the closed, exact-field receipt structure and identities.

    Filesystem binding, including symbolic-link and whole-file digest checks,
    is performed by :func:`load_reacc_conversion_receipt`.
    """

    _validate_json_value(payload, "ReACC conversion receipt")
    _expect_keys(
        payload,
        {
            "schema",
            "source_revision",
            "converter_version",
            "input_pack",
            "raw_results",
            "v2_artifacts",
            "identities",
        },
        "ReACC conversion receipt",
    )
    if payload["schema"] != REACC_CONVERSION_RECEIPT_SCHEMA:
        raise ReACCOfficialResultError("ReACC conversion receipt schema is unsupported")
    if payload["source_revision"] != REACC_SOURCE_REVISION:
        raise ReACCOfficialResultError("ReACC conversion receipt source revision does not match")
    if payload["converter_version"] != REACC_OFFICIAL_CONVERTER_VERSION:
        raise ReACCOfficialResultError("ReACC conversion receipt converter version does not match")

    _validate_receipt_file_row(
        _object(payload["input_pack"], "conversion receipt input pack"),
        "conversion receipt input pack",
    )
    for group_name in ("raw_results", "v2_artifacts"):
        group = _object(payload[group_name], f"conversion receipt {group_name}")
        _expect_keys(group, {"dense", "sparse"}, f"conversion receipt {group_name}")
        for role in ("dense", "sparse"):
            _validate_receipt_file_row(
                _object(group[role], f"conversion receipt {group_name} {role}"),
                f"conversion receipt {group_name} {role}",
            )

    identities = _object(payload["identities"], "conversion receipt identities")
    _expect_keys(identities, {"dense", "sparse"}, "conversion receipt identities")
    dense = _object(identities["dense"], "conversion receipt dense identity")
    _expect_keys(
        dense,
        {"backend_id", "backend_version", "model_id", "model_revision", "model_checksum_sha256"},
        "conversion receipt dense identity",
    )
    if dense["backend_id"] != REACC_DENSE_BACKEND_ID or dense["model_id"] != REACC_DENSE_MODEL_ID:
        raise ReACCOfficialResultError("ReACC conversion receipt dense identity does not match the protocol")
    _canonical_string(dense["backend_version"], "receipt dense backend version")
    _canonical_string(dense["model_revision"], "receipt dense model revision")
    _sha256(dense["model_checksum_sha256"], "receipt dense model checksum")

    sparse = _object(identities["sparse"], "conversion receipt sparse identity")
    _expect_keys(
        sparse,
        {"backend_id", "backend_version", "backend_config_sha256"},
        "conversion receipt sparse identity",
    )
    if sparse["backend_id"] != REACC_SPARSE_BACKEND_ID:
        raise ReACCOfficialResultError("ReACC conversion receipt sparse identity does not match the protocol")
    _canonical_string(sparse["backend_version"], "receipt sparse backend version")
    _sha256(sparse["backend_config_sha256"], "receipt sparse backend configuration checksum")


def _validate_receipt_file_row(row: Mapping[str, Any], label: str) -> None:
    _expect_keys(row, {"path", "sha256"}, label)
    _project_relative_json_path(row["path"], label)
    _sha256(row["sha256"], f"{label} SHA-256")


def _canonical_project_root(project_root: str | Path) -> Path:
    root = Path(project_root)
    if root.is_symlink() or any(parent.is_symlink() for parent in root.parents):
        raise ReACCOfficialResultError("project root cannot use symbolic links")
    try:
        resolved = root.resolve(strict=True)
    except OSError as error:
        raise ReACCOfficialResultError("project root must be an existing directory") from error
    if not resolved.is_dir():
        raise ReACCOfficialResultError("project root must be an existing directory")
    return resolved


def _resolve_receipt_path(path: str | Path, *, project_root: Path, label: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        try:
            relative = candidate.relative_to(project_root)
        except ValueError as error:
            raise ReACCOfficialResultError(f"{label} must remain under the project root") from error
    else:
        relative = candidate
    relative_text = relative.as_posix()
    _project_relative_json_path(relative_text, label)
    absolute = project_root.joinpath(*relative.parts)
    _reject_symlink_path(absolute, project_root=project_root, label=label)
    return absolute


def _receipt_artifact_path(row: Mapping[str, Any], *, project_root: Path, label: str) -> Path:
    path = _resolve_receipt_path(row["path"], project_root=project_root, label=label)
    if not path.is_file():
        raise ReACCOfficialResultError(f"{label} is not a regular file")
    return path


def _project_relative_json_path(value: Any, label: str) -> str:
    path = _canonical_string(value, f"{label} path")
    if "\\" in path:
        raise ReACCOfficialResultError(f"{label} path must use normalized POSIX separators")
    pure = Path(path)
    if pure.is_absolute() or path != pure.as_posix() or any(part in {"", ".", ".."} for part in pure.parts):
        raise ReACCOfficialResultError(f"{label} path must be normalized and project-relative")
    if any(part.lower() == ".env" or part.lower().startswith(".env.") for part in pure.parts):
        raise ReACCOfficialResultError(f"{label} path cannot name an environment file")
    if pure.suffix.lower() != ".json":
        raise ReACCOfficialResultError(f"{label} path must use the .json suffix")
    return path


def _reject_symlink_path(path: Path, *, project_root: Path, label: str) -> None:
    current = project_root
    for part in path.relative_to(project_root).parts:
        current = current / part
        if current.is_symlink():
            raise ReACCOfficialResultError(f"{label} cannot use symbolic links")


def _verify_exact_v2_artifact(path: Path, *, expected_sha256: Any, expected_bytes: bytes, label: str) -> None:
    expected_digest = _sha256(expected_sha256, f"{label} SHA-256")
    try:
        if path.stat().st_size > _MAX_JSON_BYTES:
            raise ReACCOfficialResultError(f"{label} exceeds the size limit")
        raw = path.read_bytes()
    except OSError as error:
        raise ReACCOfficialResultError(f"{label} cannot be read") from error
    if len(raw) > _MAX_JSON_BYTES:
        raise ReACCOfficialResultError(f"{label} exceeds the size limit")
    actual_digest = hashlib.sha256(raw).hexdigest()
    if not hmac.compare_digest(actual_digest, expected_digest):
        raise ReACCOfficialResultError(f"{label} SHA-256 does not match the receipt")
    if raw != expected_bytes:
        raise ReACCOfficialResultError(f"{label} is not the exact deterministic conversion")


def _validate_common_result(
    payload: Mapping[str, Any],
    *,
    expected_schema: str,
    expected_keys: set[str],
    input_pack: Mapping[str, Any],
    input_pack_sha256: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    try:
        validate_reacc_input_pack(input_pack)
    except ValueError as error:
        raise ReACCOfficialResultError("ReACC input pack failed its protocol validation") from error
    _validate_json_value(payload, "official ReACC result")
    _expect_keys(payload, expected_keys, "official ReACC result")
    if payload["schema"] != expected_schema:
        raise ReACCOfficialResultError("official ReACC result schema is unsupported")
    if payload["source_revision"] != REACC_SOURCE_REVISION:
        raise ReACCOfficialResultError("official ReACC source revision does not match")
    if not hmac.compare_digest(
        _sha256(payload["input_pack_sha256"], "result input pack SHA-256"),
        _sha256(input_pack_sha256, "expected input pack SHA-256"),
    ):
        raise ReACCOfficialResultError("official ReACC result belongs to a different input pack")

    pack_task = _object(input_pack["task"], "input pack task")
    result_task = _object(payload["task"], "official ReACC result task")
    task_keys = {"repository", "task_id", "repository_revision", "task_hash", "view_hash"}
    _expect_keys(result_task, task_keys, "official ReACC result task")
    expected_task = {key: pack_task[key] for key in task_keys}
    if result_task != expected_task:
        raise ReACCOfficialResultError("official ReACC result task identity does not match its input pack")

    pack_scopes = [_object(item, "input pack scope") for item in _array(input_pack["scopes"], "scopes")]
    result_queries = [_object(item, "official result query") for item in _array(payload["queries"], "queries")]
    if len(result_queries) != len(pack_scopes):
        raise ReACCOfficialResultError("official ReACC result does not cover every input-pack scope exactly once")
    return pack_scopes, result_queries


def _validate_query_identity(
    row: Mapping[str, Any],
    scope: Mapping[str, Any],
    *,
    expected_keys: set[str],
    label: str,
) -> tuple[int, ...]:
    _expect_keys(row, expected_keys, label)
    for key in ("method", "scope_sha256", "query_sha256", "corpus_sha256"):
        if row[key] != scope[key]:
            raise ReACCOfficialResultError(f"{label} identity does not match the input-pack scope")
    corpus_ids = tuple(_nonnegative_integer(value, "corpus chunk ID") for value in _array(row["corpus_chunk_ids"], "corpus chunk IDs"))
    expected_ids = tuple(scope["corpus_ordinals"])
    if corpus_ids != expected_ids or corpus_ids != tuple(sorted(set(corpus_ids))):
        raise ReACCOfficialResultError(f"{label} corpus IDs do not exactly match the input-pack scope")
    return corpus_ids


def _validate_dense_result(
    payload: Mapping[str, Any],
    *,
    input_pack: Mapping[str, Any],
    input_pack_sha256: str,
    expected_backend_version: str,
    expected_model_revision: str,
    expected_model_checksum_sha256: str,
) -> None:
    common_keys = {
        "schema",
        "source_revision",
        "input_pack_sha256",
        "task",
        "backend_id",
        "backend_version",
        "model_id",
        "model_revision",
        "model_checksum_sha256",
        "vector_count",
        "queries",
    }
    scopes, queries = _validate_common_result(
        payload,
        expected_schema=REACC_OFFICIAL_DENSE_RESULT_SCHEMA,
        expected_keys=common_keys,
        input_pack=input_pack,
        input_pack_sha256=input_pack_sha256,
    )
    if payload["backend_id"] != REACC_DENSE_BACKEND_ID:
        raise ReACCOfficialResultError("official ReACC dense backend ID does not match")
    if payload["model_id"] != REACC_DENSE_MODEL_ID:
        raise ReACCOfficialResultError("official ReACC dense model ID does not match")
    if payload["vector_count"] != REACC_DENSE_VECTOR_COUNT or isinstance(payload["vector_count"], bool):
        raise ReACCOfficialResultError("official ReACC dense vector count does not match")
    _expect_string_identity(payload["backend_version"], expected_backend_version, "dense backend version")
    _expect_string_identity(payload["model_revision"], expected_model_revision, "dense model revision")
    _expect_digest(payload["model_checksum_sha256"], expected_model_checksum_sha256, "dense model checksum")

    query_keys = {
        "method",
        "scope_sha256",
        "query_sha256",
        "corpus_sha256",
        "corpus_chunk_ids",
        "vector_candidate_depth",
        "actual_vector_hit_count",
        "scores",
        "vector_hits",
    }
    for scope, row in zip(scopes, queries, strict=True):
        corpus_ids = _validate_query_identity(row, scope, expected_keys=query_keys, label="dense query")
        if row["vector_candidate_depth"] != REACC_DENSE_VECTOR_CANDIDATE_DEPTH or isinstance(
            row["vector_candidate_depth"], bool
        ):
            raise ReACCOfficialResultError("dense vector candidate depth does not match the locked protocol")
        score_rows = [_object(item, "dense score row") for item in _array(row["scores"], "dense scores")]
        if len(score_rows) != len(corpus_ids):
            raise ReACCOfficialResultError("dense scores do not cover the exact scoped corpus")
        scores_by_id: dict[int, list[float]] = {}
        for expected_id, score_row in zip(corpus_ids, score_rows, strict=True):
            _expect_keys(score_row, {"chunk_id", "vector_scores"}, "dense score row")
            chunk_id = _nonnegative_integer(score_row["chunk_id"], "dense score chunk ID")
            if chunk_id != expected_id:
                raise ReACCOfficialResultError("dense score rows are not in exact scoped-corpus order")
            vector_scores = [_finite_number(value, "dense vector score") for value in _array(score_row["vector_scores"], "vector scores")]
            if len(vector_scores) != REACC_DENSE_VECTOR_COUNT:
                raise ReACCOfficialResultError("dense score row must contain exactly eight vector scores")
            scores_by_id[chunk_id] = vector_scores

        hits = [_object(item, "dense vector hit") for item in _array(row["vector_hits"], "vector hits")]
        actual_count = _nonnegative_integer(row["actual_vector_hit_count"], "actual dense hit count")
        expected_count = min(REACC_DENSE_VECTOR_CANDIDATE_DEPTH, len(corpus_ids) * REACC_DENSE_VECTOR_COUNT)
        if actual_count != len(hits) or actual_count != expected_count:
            raise ReACCOfficialResultError("dense vector-hit count is incomplete or inconsistent")
        remaining = {chunk_id: list(values) for chunk_id, values in scores_by_id.items()}
        previous_score: float | None = None
        for expected_rank, hit in enumerate(hits, start=1):
            _expect_keys(hit, {"rank", "chunk_id", "score"}, "dense vector hit")
            if _positive_integer(hit["rank"], "dense hit rank") != expected_rank:
                raise ReACCOfficialResultError("dense vector-hit ranks must be contiguous and ordered")
            chunk_id = _nonnegative_integer(hit["chunk_id"], "dense hit chunk ID")
            if chunk_id not in remaining:
                raise ReACCOfficialResultError("dense vector hit is outside its exact scoped corpus")
            score = _finite_number(hit["score"], "dense vector-hit score")
            try:
                remaining[chunk_id].remove(score)
            except ValueError as error:
                raise ReACCOfficialResultError("dense vector-hit score is absent from its chunk score multiset") from error
            if previous_score is not None and score > previous_score:
                raise ReACCOfficialResultError("dense vector hits contradict descending score order")
            previous_score = score
        if hits:
            floor = _finite_number(hits[-1]["score"], "last dense hit score")
            if any(score > floor for values in remaining.values() for score in values):
                raise ReACCOfficialResultError("dense vector hits omit a strictly higher score")


def _validate_sparse_result(
    payload: Mapping[str, Any],
    *,
    input_pack: Mapping[str, Any],
    input_pack_sha256: str,
    expected_backend_version: str,
    expected_backend_config_sha256: str,
) -> None:
    common_keys = {
        "schema",
        "source_revision",
        "input_pack_sha256",
        "task",
        "backend_id",
        "backend_version",
        "backend_config_sha256",
        "queries",
    }
    scopes, queries = _validate_common_result(
        payload,
        expected_schema=REACC_OFFICIAL_SPARSE_RESULT_SCHEMA,
        expected_keys=common_keys,
        input_pack=input_pack,
        input_pack_sha256=input_pack_sha256,
    )
    if payload["backend_id"] != REACC_SPARSE_BACKEND_ID:
        raise ReACCOfficialResultError("official ReACC sparse backend ID does not match")
    _expect_string_identity(payload["backend_version"], expected_backend_version, "sparse backend version")
    _expect_digest(
        payload["backend_config_sha256"],
        expected_backend_config_sha256,
        "sparse backend configuration checksum",
    )

    query_keys = {
        "method",
        "scope_sha256",
        "query_sha256",
        "corpus_sha256",
        "corpus_chunk_ids",
        "candidate_depth",
        "actual_returned_count",
        "returned",
    }
    for scope, row in zip(scopes, queries, strict=True):
        corpus_ids = _validate_query_identity(row, scope, expected_keys=query_keys, label="sparse query")
        if row["candidate_depth"] != REACC_SPARSE_CANDIDATE_DEPTH or isinstance(row["candidate_depth"], bool):
            raise ReACCOfficialResultError("sparse candidate depth does not match the locked protocol")
        returned = [_object(item, "sparse returned row") for item in _array(row["returned"], "returned")]
        actual_count = _nonnegative_integer(row["actual_returned_count"], "actual sparse returned count")
        if actual_count != len(returned) or actual_count > min(REACC_SPARSE_CANDIDATE_DEPTH, len(corpus_ids)):
            raise ReACCOfficialResultError("sparse returned count is incomplete or inconsistent")
        if corpus_ids and not returned:
            raise ReACCOfficialResultError("sparse result cannot be empty for a non-empty scoped corpus")
        seen: set[int] = set()
        previous_score: float | None = None
        for expected_rank, item in enumerate(returned, start=1):
            _expect_keys(item, {"rank", "chunk_id", "score"}, "sparse returned row")
            if _positive_integer(item["rank"], "sparse rank") != expected_rank:
                raise ReACCOfficialResultError("sparse ranks must be contiguous and ordered")
            chunk_id = _nonnegative_integer(item["chunk_id"], "sparse returned chunk ID")
            if chunk_id not in corpus_ids or chunk_id in seen:
                raise ReACCOfficialResultError("sparse returned IDs must be unique members of the exact corpus")
            seen.add(chunk_id)
            score = _finite_number(item["score"], "sparse score")
            if previous_score is not None and score > previous_score:
                raise ReACCOfficialResultError("sparse returned rows contradict descending score order")
            previous_score = score


def _load_strict_json(path: str | Path, *, label: str) -> LoadedJSONArtifact:
    artifact = Path(path)
    if any(part.lower() == ".env" or part.lower().startswith(".env.") for part in artifact.parts):
        raise ReACCOfficialResultError(f"{label} cannot be an environment file")
    if artifact.suffix.lower() != ".json":
        raise ReACCOfficialResultError(f"{label} must use the .json suffix")
    if artifact.is_symlink() or any(parent.is_symlink() for parent in artifact.parents):
        raise ReACCOfficialResultError(f"{label} cannot be loaded through symbolic links")
    if not artifact.is_file():
        raise ReACCOfficialResultError(f"{label} is not a regular file")
    try:
        if artifact.stat().st_size > _MAX_JSON_BYTES:
            raise ReACCOfficialResultError(f"{label} exceeds the size limit")
        raw = artifact.read_bytes()
        if len(raw) > _MAX_JSON_BYTES:
            raise ReACCOfficialResultError(f"{label} exceeds the size limit")
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReACCOfficialResultError(f"{label} is not strict UTF-8 JSON") from error
    if not isinstance(payload, dict):
        raise ReACCOfficialResultError(f"{label} root must be an object")
    _validate_json_value(payload, label)
    return LoadedJSONArtifact(payload=payload, artifact_sha256=hashlib.sha256(raw).hexdigest())


def _validate_json_value(value: Any, label: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ReACCOfficialResultError(f"{label} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json_value(item, label)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ReACCOfficialResultError(f"{label} contains a non-string key")
            _validate_json_value(item, label)
        return
    raise ReACCOfficialResultError(f"{label} contains a non-JSON value")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ReACCOfficialResultError("official ReACC JSON contains a duplicate object key")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> NoReturn:
    del value
    raise ReACCOfficialResultError("official ReACC JSON contains a non-finite number")


def _expect_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise ReACCOfficialResultError(f"{label} has missing or unknown fields")


def _expect_digest(actual: Any, expected: Any, label: str) -> None:
    actual_digest = _sha256(actual, label)
    expected_digest = _sha256(expected, f"expected {label}")
    if not hmac.compare_digest(actual_digest, expected_digest):
        raise ReACCOfficialResultError(f"{label} does not match its external lock")


def _expect_string_identity(actual: Any, expected: Any, label: str) -> None:
    actual_value = _canonical_string(actual, label)
    expected_value = _canonical_string(expected, f"expected {label}")
    if actual_value != expected_value:
        raise ReACCOfficialResultError(f"{label} does not match its external lock")


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ReACCOfficialResultError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _canonical_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip() or _CONTROL_RE.search(value):
        raise ReACCOfficialResultError(f"{label} must be a non-empty canonical string")
    return value


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReACCOfficialResultError(f"{label} must be numeric")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ReACCOfficialResultError(f"{label} must be finite") from error
    if not math.isfinite(result):
        raise ReACCOfficialResultError(f"{label} must be finite")
    return result


def _nonnegative_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ReACCOfficialResultError(f"{label} must be a non-negative integer")
    return value


def _positive_integer(value: Any, label: str) -> int:
    result = _nonnegative_integer(value, label)
    if result == 0:
        raise ReACCOfficialResultError(f"{label} must be positive")
    return result


def _array(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ReACCOfficialResultError(f"{label} must be an array")
    return value


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ReACCOfficialResultError(f"{label} must be an object")
    return value


__all__ = [
    "ConvertedReACCArtifacts",
    "LoadedJSONArtifact",
    "REACC_CONVERSION_RECEIPT_SCHEMA",
    "REACC_OFFICIAL_DENSE_RESULT_SCHEMA",
    "REACC_OFFICIAL_CONVERTER_VERSION",
    "REACC_OFFICIAL_SPARSE_RESULT_SCHEMA",
    "ReACCOfficialResultError",
    "canonical_reacc_conversion_receipt_bytes",
    "canonical_reacc_v2_bytes",
    "convert_reacc_official_results",
    "load_reacc_conversion_receipt",
    "load_reacc_input_pack_file",
    "load_reacc_official_dense_result",
    "load_reacc_official_sparse_result",
    "validate_reacc_conversion_receipt",
]
