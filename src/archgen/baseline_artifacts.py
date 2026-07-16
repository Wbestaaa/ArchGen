"""Strict, read-only adapters for upstream baseline artifacts.

The upstream ReACC and InferCom repositories serialize intermediate data with
``pickle``.  Loading such files would execute attacker-controlled Python, so
formal ArchGen runs consume a deliberately small JSON schema instead.  This
module never imports the upstream code, evaluates artifact content, or reads
environment files.

ReACC content digests are calculated over ``WhitespaceChunk.normalized_content``
because that is the one-line, 300-whitespace-token representation consumed by
the official retriever.  Query rows are keyed by both query and exact scoped
corpus digests.  They seal the upstream returned order, so runtime code never
reconstructs a nominal top-k set from a fictional full-corpus score vector.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, NoReturn

from .fine_retrieval import FunctionRecord, WhitespaceChunk

REACC_SOURCE_REVISION = "5d998ffdf5599cbd1ed36bf56adeadb573eb8c78"
INFERCOM_SOURCE_REVISION = "423e8c63ce16ca7122f27bc8a03659b4ccfa268d"

REACC_SPARSE_SCHEMA = "archgen.reacc.sparse-scores/v2"
REACC_DENSE_SCHEMA = "archgen.reacc.dense-scores-8-vector/v2"
INFERCOM_SUMMARY_SCHEMA = "archgen.infercom.summaries/v1"
BASELINE_ARTIFACT_LOCK_SCHEMA = "archgen.baseline-artifact-lock/v1"

REACC_SPARSE_LOCK_KIND = "reacc-sparse"
REACC_DENSE_LOCK_KIND = "reacc-dense-max8"
INFERCOM_SUMMARY_LOCK_KIND = "infercom-summaries"
BASELINE_ARTIFACT_LOCK_KINDS = frozenset(
    {REACC_SPARSE_LOCK_KIND, REACC_DENSE_LOCK_KIND, INFERCOM_SUMMARY_LOCK_KIND}
)

REACC_SPARSE_BACKEND_ID = "beir-elasticsearch-bm25"
REACC_DENSE_BACKEND_ID = "faiss-index-flat-ip-max8"
REACC_DENSE_MODEL_ID = "microsoft/reacc-py-retriever"
REACC_DENSE_VECTOR_COUNT = 8
REACC_SPARSE_CANDIDATE_DEPTH = 1000
REACC_DENSE_VECTOR_CANDIDATE_DEPTH = 100

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_FUNCTION_ID_RE = re.compile(r"[0-9a-f]{20}\Z")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_MAX_BASELINE_ARTIFACT_BYTES = 512 * 1024 * 1024
_MAX_LOCK_MANIFEST_BYTES = 16 * 1024 * 1024


class BaselineArtifactError(ValueError):
    """Raised when an upstream artifact cannot be trusted exactly."""


@dataclass(frozen=True, slots=True)
class BaselineArtifactLockEntry:
    """One task-scoped immutable baseline artifact identity."""

    kind: str
    repository: str
    task_id: str
    repository_revision: str
    path: str
    artifact_sha256: str

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.kind, self.repository, self.task_id)


@dataclass(frozen=True, slots=True)
class BaselineArtifactLockManifest:
    """Strict task-to-artifact lock table used by formal baseline profiles."""

    artifact_sha256: str
    entries: tuple[BaselineArtifactLockEntry, ...]
    _entries_by_key: Mapping[tuple[str, str, str], BaselineArtifactLockEntry]

    def entry(
        self,
        *,
        kind: str,
        repository: str,
        task_id: str,
        repository_revision: str,
        path: str,
    ) -> BaselineArtifactLockEntry:
        if kind not in BASELINE_ARTIFACT_LOCK_KINDS:
            raise BaselineArtifactError("baseline artifact lock kind is unsupported")
        key = (kind, repository, task_id)
        try:
            locked = self._entries_by_key[key]
        except KeyError as error:
            raise BaselineArtifactError("baseline artifact lock has no exact task/kind entry") from error
        if locked.repository_revision != repository_revision:
            raise BaselineArtifactError("baseline artifact lock repository revision does not match")
        if locked.path != path:
            raise BaselineArtifactError("baseline artifact lock path does not match the configured artifact")
        return locked


@dataclass(frozen=True, slots=True)
class _ChunkIdentity:
    path: str
    index: int
    content_sha256: str

    @property
    def key(self) -> tuple[str, int]:
        return (self.path, self.index)


@dataclass(frozen=True, slots=True)
class _ReturnedChunk:
    chunk_ordinal: int
    score: float


@dataclass(frozen=True, slots=True)
class _SparseQueryRow:
    corpus_sha256: str
    corpus_ordinals: tuple[int, ...]
    candidate_depth: int
    actual_returned_count: int
    missing_score_floor: float
    returned: tuple[_ReturnedChunk, ...]


@dataclass(frozen=True, slots=True)
class _DenseVectorHit:
    chunk_ordinal: int
    score: float


@dataclass(frozen=True, slots=True)
class _DenseQueryRow:
    corpus_sha256: str
    corpus_ordinals: tuple[int, ...]
    vector_candidate_depth: int
    actual_vector_hit_count: int
    scores: tuple[tuple[float, ...], ...]
    vector_hits: tuple[_DenseVectorHit, ...]


@dataclass(frozen=True, slots=True)
class ReACCSparseScoreArtifact:
    """Validated exact BEIR/Elasticsearch returned lists for ReACC."""

    backend_id: str
    backend_version: str
    backend_config_sha256: str
    source_revision: str
    repository_revision: str
    artifact_sha256: str
    _chunks: tuple[_ChunkIdentity, ...]
    _queries: Mapping[tuple[str, str], _SparseQueryRow]

    def score(self, query: str, chunks: Sequence[WhitespaceChunk]) -> tuple[float, ...]:
        row, requested_ordinals = _runtime_query_row(self._queries, query, chunks, self._chunks)
        returned_scores = {item.chunk_ordinal: item.score for item in row.returned}
        return tuple(returned_scores.get(ordinal, row.missing_score_floor) for ordinal in requested_ordinals)

    def returned_indices(
        self,
        query: str,
        chunks: Sequence[WhitespaceChunk],
        candidate_depth: int,
    ) -> tuple[int, ...]:
        """Return the exact official sparse order, mapped to runtime indices."""

        row, requested_ordinals = _runtime_query_row(self._queries, query, chunks, self._chunks)
        if candidate_depth != row.candidate_depth:
            raise BaselineArtifactError("ReACC sparse candidate depth does not match the sealed query")
        runtime_indices = {ordinal: index for index, ordinal in enumerate(requested_ordinals)}
        return tuple(runtime_indices[item.chunk_ordinal] for item in row.returned)


@dataclass(frozen=True, slots=True)
class ReACCDenseScoreArtifact:
    """Validated official ReACC eight-vector dense score matrix."""

    backend_id: str
    backend_version: str
    model_id: str
    model_revision: str
    model_checksum_sha256: str
    vector_count: int
    source_revision: str
    repository_revision: str
    artifact_sha256: str
    _chunks: tuple[_ChunkIdentity, ...]
    _queries: Mapping[tuple[str, str], _DenseQueryRow]

    def vector_scores(
        self,
        query: str,
        chunks: Sequence[WhitespaceChunk],
    ) -> tuple[tuple[float, ...], ...]:
        """Return the eight candidate-vector inner products without aggregation."""

        row, requested_ordinals = _runtime_query_row(self._queries, query, chunks, self._chunks)
        scores_by_ordinal = dict(zip(row.corpus_ordinals, row.scores, strict=True))
        return tuple(scores_by_ordinal[ordinal] for ordinal in requested_ordinals)

    def score(self, query: str, chunks: Sequence[WhitespaceChunk]) -> tuple[float, ...]:
        """Return official dense scores (maximum over eight candidate vectors)."""

        return tuple(max(vector_row) for vector_row in self.vector_scores(query, chunks))

    def returned_indices(
        self,
        query: str,
        chunks: Sequence[WhitespaceChunk],
        vector_limit: int,
    ) -> tuple[int, ...]:
        """Replay sealed FAISS vector-hit order, then upstream ID de-duplication."""

        row, requested_ordinals = _runtime_query_row(self._queries, query, chunks, self._chunks)
        if vector_limit != row.vector_candidate_depth:
            raise BaselineArtifactError("ReACC dense vector depth does not match the sealed query")
        runtime_indices = {ordinal: index for index, ordinal in enumerate(requested_ordinals)}
        returned: list[int] = []
        seen: set[int] = set()
        for hit in row.vector_hits:
            chunk_index = runtime_indices[hit.chunk_ordinal]
            if chunk_index not in seen:
                seen.add(chunk_index)
                returned.append(chunk_index)
        return tuple(returned)


@dataclass(frozen=True, slots=True)
class InferComSummaryArtifact:
    """Validated function and FSR-query summaries generated offline."""

    model_id: str
    model_revision: str
    model_checksum_sha256: str
    source_revision: str
    repository_revision: str
    artifact_sha256: str
    _function_summaries: Mapping[tuple[str, str], str]
    _query_summaries: Mapping[tuple[str, str], str]

    def function_summary(self, record: FunctionRecord) -> str:
        function_id = record.function_id
        if _FUNCTION_ID_RE.fullmatch(function_id) is None:
            raise BaselineArtifactError("runtime function has a non-canonical function ID")
        key = (function_id, _sha256_text(record.body))
        try:
            return self._function_summaries[key]
        except KeyError as error:
            raise BaselineArtifactError("InferCom artifact has no exact function ID/body-hash match") from error

    def summarize_query(self, task_id: str, code: str) -> str:
        canonical_task_id = _nonempty_string(task_id, "runtime task_id")
        key = (canonical_task_id, _sha256_text(code))
        try:
            return self._query_summaries[key]
        except KeyError as error:
            raise BaselineArtifactError("InferCom artifact has no exact task ID/code-hash match") from error


def load_reacc_sparse_score_artifact(
    path: str | Path,
    *,
    expected_repository_revision: str | None = None,
    expected_backend_version: str | None = None,
    expected_backend_config_sha256: str | None = None,
) -> ReACCSparseScoreArtifact:
    """Load a strict JSON ReACC BEIR/Elasticsearch score artifact."""

    payload, artifact_sha256 = _load_json_object(path)
    _expect_keys(
        payload,
        {
            "schema",
            "source_revision",
            "repository_revision",
            "backend_id",
            "backend_version",
            "backend_config_sha256",
            "chunks",
            "queries",
        },
        "ReACC sparse artifact",
    )
    _expect_literal(payload["schema"], REACC_SPARSE_SCHEMA, "ReACC sparse schema")
    _expect_literal(payload["source_revision"], REACC_SOURCE_REVISION, "ReACC source revision")
    _expect_literal(payload["backend_id"], REACC_SPARSE_BACKEND_ID, "ReACC sparse backend")
    repository_revision = _nonempty_string(payload["repository_revision"], "repository_revision")
    backend_version = _nonempty_string(payload["backend_version"], "backend_version")
    backend_config_sha256 = _sha256(payload["backend_config_sha256"], "backend_config_sha256")
    _expect_optional(repository_revision, expected_repository_revision, "repository revision")
    _expect_optional(backend_version, expected_backend_version, "backend version")
    _expect_optional(backend_config_sha256, expected_backend_config_sha256, "backend configuration checksum")
    chunks = _parse_chunks(payload["chunks"])
    queries = _parse_sparse_query_rows(payload["queries"], chunks)
    return ReACCSparseScoreArtifact(
        backend_id=REACC_SPARSE_BACKEND_ID,
        backend_version=backend_version,
        backend_config_sha256=backend_config_sha256,
        source_revision=REACC_SOURCE_REVISION,
        repository_revision=repository_revision,
        artifact_sha256=artifact_sha256,
        _chunks=chunks,
        _queries=MappingProxyType(queries),
    )


def load_reacc_dense_score_artifact(
    path: str | Path,
    *,
    expected_repository_revision: str | None = None,
    expected_backend_version: str | None = None,
    expected_model_revision: str | None = None,
    expected_model_checksum_sha256: str | None = None,
) -> ReACCDenseScoreArtifact:
    """Load a strict JSON official eight-vector ReACC dense artifact."""

    payload, artifact_sha256 = _load_json_object(path)
    _expect_keys(
        payload,
        {
            "schema",
            "source_revision",
            "repository_revision",
            "backend_id",
            "backend_version",
            "model_id",
            "model_revision",
            "model_checksum_sha256",
            "vector_count",
            "chunks",
            "queries",
        },
        "ReACC dense artifact",
    )
    _expect_literal(payload["schema"], REACC_DENSE_SCHEMA, "ReACC dense schema")
    _expect_literal(payload["source_revision"], REACC_SOURCE_REVISION, "ReACC source revision")
    _expect_literal(payload["backend_id"], REACC_DENSE_BACKEND_ID, "ReACC dense backend")
    _expect_literal(payload["model_id"], REACC_DENSE_MODEL_ID, "ReACC dense model")
    _expect_literal(payload["vector_count"], REACC_DENSE_VECTOR_COUNT, "ReACC dense vector count")
    repository_revision = _nonempty_string(payload["repository_revision"], "repository_revision")
    backend_version = _nonempty_string(payload["backend_version"], "backend_version")
    model_revision = _nonempty_string(payload["model_revision"], "model_revision")
    model_checksum = _sha256(payload["model_checksum_sha256"], "model_checksum_sha256")
    _expect_optional(repository_revision, expected_repository_revision, "repository revision")
    _expect_optional(backend_version, expected_backend_version, "backend version")
    _expect_optional(model_revision, expected_model_revision, "model revision")
    _expect_optional(model_checksum, expected_model_checksum_sha256, "model checksum")
    chunks = _parse_chunks(payload["chunks"])
    queries = _parse_dense_query_rows(payload["queries"], chunks)
    return ReACCDenseScoreArtifact(
        backend_id=REACC_DENSE_BACKEND_ID,
        backend_version=backend_version,
        model_id=REACC_DENSE_MODEL_ID,
        model_revision=model_revision,
        model_checksum_sha256=model_checksum,
        vector_count=REACC_DENSE_VECTOR_COUNT,
        source_revision=REACC_SOURCE_REVISION,
        repository_revision=repository_revision,
        artifact_sha256=artifact_sha256,
        _chunks=chunks,
        _queries=MappingProxyType(queries),
    )


def load_infercom_summary_artifact(
    path: str | Path,
    *,
    expected_repository_revision: str | None = None,
    expected_model_id: str | None = None,
    expected_model_revision: str | None = None,
    expected_model_checksum_sha256: str | None = None,
) -> InferComSummaryArtifact:
    """Load strict JSON InferCom function and query summary tables."""

    payload, artifact_sha256 = _load_json_object(path)
    _expect_keys(
        payload,
        {
            "schema",
            "source_revision",
            "repository_revision",
            "model_id",
            "model_revision",
            "model_checksum_sha256",
            "functions",
            "queries",
        },
        "InferCom summary artifact",
    )
    _expect_literal(payload["schema"], INFERCOM_SUMMARY_SCHEMA, "InferCom schema")
    _expect_literal(payload["source_revision"], INFERCOM_SOURCE_REVISION, "InferCom source revision")
    repository_revision = _nonempty_string(payload["repository_revision"], "repository_revision")
    model_id = _nonempty_string(payload["model_id"], "model_id")
    model_revision = _nonempty_string(payload["model_revision"], "model_revision")
    model_checksum = _sha256(payload["model_checksum_sha256"], "model_checksum_sha256")
    _expect_optional(repository_revision, expected_repository_revision, "repository revision")
    _expect_optional(model_id, expected_model_id, "summary model ID")
    _expect_optional(model_revision, expected_model_revision, "summary model revision")
    _expect_optional(model_checksum, expected_model_checksum_sha256, "summary model checksum")
    functions = _parse_function_summaries(payload["functions"])
    queries = _parse_query_summaries(payload["queries"])
    return InferComSummaryArtifact(
        model_id=model_id,
        model_revision=model_revision,
        model_checksum_sha256=model_checksum,
        source_revision=INFERCOM_SOURCE_REVISION,
        repository_revision=repository_revision,
        artifact_sha256=artifact_sha256,
        _function_summaries=MappingProxyType(functions),
        _query_summaries=MappingProxyType(queries),
    )


def load_baseline_artifact_lock_manifest(
    path: str | Path,
    *,
    project_root: str | Path | None = None,
    expected_sha256: str | None = None,
) -> BaselineArtifactLockManifest:
    """Load a strict lock manifest without following links or trusting paths.

    The manifest itself is checksum-pinned for a formal run.  Every entry then
    pins a separate task artifact, avoiding the invalid assumption that one
    checksum can describe every file produced by a ``{task_id}`` template.
    """

    payload, manifest_sha256 = _load_json_object(path, max_bytes=_MAX_LOCK_MANIFEST_BYTES)
    if expected_sha256 is not None:
        canonical_expected = _sha256(expected_sha256, "expected lock manifest checksum")
        if not hmac.compare_digest(manifest_sha256, canonical_expected):
            raise BaselineArtifactError("baseline artifact lock manifest checksum does not match")
    _expect_keys(payload, {"schema", "entries"}, "baseline artifact lock manifest")
    _expect_literal(payload["schema"], BASELINE_ARTIFACT_LOCK_SCHEMA, "baseline artifact lock schema")

    root = Path(project_root).resolve() if project_root is not None else None
    entries: list[BaselineArtifactLockEntry] = []
    keys: set[tuple[str, str, str]] = set()
    paths: set[str] = set()
    for raw in _array(payload["entries"], "baseline artifact lock entries"):
        row = _object(raw, "baseline artifact lock entry")
        _expect_keys(
            row,
            {"kind", "repository", "task_id", "repository_revision", "path", "artifact_sha256"},
            "baseline artifact lock entry",
        )
        kind = _nonempty_string(row["kind"], "baseline artifact kind")
        if kind not in BASELINE_ARTIFACT_LOCK_KINDS:
            raise BaselineArtifactError("baseline artifact lock kind is unsupported")
        entry = BaselineArtifactLockEntry(
            kind=kind,
            repository=_nonempty_string(row["repository"], "repository"),
            task_id=_nonempty_string(row["task_id"], "task_id"),
            repository_revision=_nonempty_string(row["repository_revision"], "repository_revision"),
            path=_relative_path(row["path"], "baseline artifact path"),
            artifact_sha256=_sha256(row["artifact_sha256"], "artifact_sha256"),
        )
        if not entry.path.endswith(".json"):
            raise BaselineArtifactError("locked baseline artifact path must have a .json suffix")
        if entry.key in keys:
            raise BaselineArtifactError("baseline artifact lock contains a duplicate task/kind entry")
        if entry.path in paths:
            raise BaselineArtifactError("baseline artifact lock assigns one file to multiple entries")
        if root is not None:
            candidate = (root / entry.path).resolve(strict=False)
            if candidate == root or root not in candidate.parents:
                raise BaselineArtifactError("locked baseline artifact path escapes the project root")
            relative = Path(entry.path)
            current = root
            for part in relative.parts:
                current = current / part
                if current.is_symlink():
                    raise BaselineArtifactError("locked baseline artifacts cannot use symbolic links")
        keys.add(entry.key)
        paths.add(entry.path)
        entries.append(entry)
    if not entries:
        raise BaselineArtifactError("baseline artifact lock must contain at least one entry")
    canonical = sorted(entries, key=lambda entry: (*entry.key, entry.path))
    if entries != canonical:
        raise BaselineArtifactError("baseline artifact lock entries must use canonical sorted order")
    return BaselineArtifactLockManifest(
        artifact_sha256=manifest_sha256,
        entries=tuple(entries),
        _entries_by_key=MappingProxyType({entry.key: entry for entry in entries}),
    )


def _load_json_object(
    path: str | Path,
    *,
    max_bytes: int = _MAX_BASELINE_ARTIFACT_BYTES,
) -> tuple[dict[str, Any], str]:
    artifact = Path(path)
    if any(part == ".env" or part.startswith(".env.") for part in artifact.parts):
        raise BaselineArtifactError("environment files cannot be baseline artifacts")
    if artifact.suffix.lower() != ".json":
        raise BaselineArtifactError("baseline artifacts must use the .json suffix")
    if artifact.is_symlink() or any(parent.is_symlink() for parent in artifact.parents):
        raise BaselineArtifactError("baseline artifacts cannot be loaded through symbolic links")
    if not artifact.is_file():
        raise BaselineArtifactError("baseline artifact is not a regular file")
    try:
        if artifact.stat().st_size > max_bytes:
            raise BaselineArtifactError("baseline artifact exceeds the permitted size")
        raw = artifact.read_bytes()
        if len(raw) > max_bytes:
            raise BaselineArtifactError("baseline artifact exceeds the permitted size")
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BaselineArtifactError("baseline artifact is not strict UTF-8 JSON") from error
    if not isinstance(payload, dict):
        raise BaselineArtifactError("baseline artifact root must be a JSON object")
    return payload, hashlib.sha256(raw).hexdigest()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise BaselineArtifactError("baseline artifact contains a duplicate JSON object key")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> NoReturn:
    del value
    raise BaselineArtifactError("baseline artifact contains a non-finite JSON number")


def _expect_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise BaselineArtifactError(f"{label} has missing or unknown fields")


def _expect_literal(value: Any, expected: str | int, label: str) -> None:
    if type(value) is not type(expected) or value != expected:
        raise BaselineArtifactError(f"{label} does not match the locked identity")


def _expect_optional(actual: str, expected: str | None, label: str) -> None:
    if expected is None:
        return
    canonical_expected = _nonempty_string(expected, f"expected {label}")
    if label.endswith("checksum"):
        canonical_expected = _sha256(canonical_expected, f"expected {label}")
    if actual != canonical_expected:
        raise BaselineArtifactError(f"artifact {label} does not match the expected identity")


def _nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip() or _CONTROL_RE.search(value):
        raise BaselineArtifactError(f"{label} must be a non-empty canonical string")
    return value


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise BaselineArtifactError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _array(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise BaselineArtifactError(f"{label} must be a JSON array")
    return value


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise BaselineArtifactError(f"{label} must be a JSON object")
    return value


def _relative_path(value: Any, label: str = "chunk path") -> str:
    path = _nonempty_string(value, label)
    if "\\" in path or path.startswith("/") or "//" in path:
        raise BaselineArtifactError(f"{label} must be a canonical relative POSIX path")
    parts = path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise BaselineArtifactError(f"{label} must be a canonical relative POSIX path")
    if len(parts[0]) >= 2 and parts[0][1] == ":":
        raise BaselineArtifactError(f"{label} must not contain a drive prefix")
    return path


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BaselineArtifactError(f"{label} must be numeric")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise BaselineArtifactError(f"{label} must be finite") from error
    if not math.isfinite(result):
        raise BaselineArtifactError(f"{label} must be finite")
    return result


def _nonnegative_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BaselineArtifactError(f"{label} must be a non-negative integer")
    return value


def _positive_integer(value: Any, label: str) -> int:
    result = _nonnegative_integer(value, label)
    if result == 0:
        raise BaselineArtifactError(f"{label} must be positive")
    return result


def _parse_chunks(value: Any) -> tuple[_ChunkIdentity, ...]:
    chunks: list[_ChunkIdentity] = []
    seen: set[tuple[str, int]] = set()
    for raw in _array(value, "chunks"):
        row = _object(raw, "chunk row")
        _expect_keys(row, {"path", "index", "content_sha256"}, "chunk row")
        path = _relative_path(row["path"])
        index = row["index"]
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise BaselineArtifactError("chunk index must be a non-negative integer")
        identity = _ChunkIdentity(
            path=path, index=index, content_sha256=_sha256(row["content_sha256"], "content_sha256")
        )
        if identity.key in seen:
            raise BaselineArtifactError("baseline artifact contains a duplicate chunk path/index")
        seen.add(identity.key)
        chunks.append(identity)
    if chunks != sorted(chunks, key=lambda chunk: chunk.key):
        raise BaselineArtifactError("ReACC chunks must use canonical path/index order")
    return tuple(chunks)


def _parse_corpus_ordinals(
    value: Any,
    chunks: Sequence[_ChunkIdentity],
    expected_sha256: Any,
) -> tuple[int, ...]:
    ordinals = tuple(_nonnegative_integer(item, "corpus ordinal") for item in _array(value, "corpus ordinals"))
    if len(set(ordinals)) != len(ordinals):
        raise BaselineArtifactError("ReACC query corpus contains a duplicate chunk ordinal")
    if any(ordinal >= len(chunks) for ordinal in ordinals):
        raise BaselineArtifactError("ReACC query corpus contains an unknown chunk ordinal")
    if tuple(sorted(ordinals)) != ordinals:
        raise BaselineArtifactError("ReACC query corpus ordinals must use canonical order")
    actual_sha256 = _corpus_identity_sha256(tuple(chunks[ordinal] for ordinal in ordinals))
    if not hmac.compare_digest(actual_sha256, _sha256(expected_sha256, "corpus_sha256")):
        raise BaselineArtifactError("ReACC query corpus SHA-256 does not match its declared chunks")
    return ordinals


def _parse_sparse_query_rows(
    value: Any,
    chunks: Sequence[_ChunkIdentity],
) -> dict[tuple[str, str], _SparseQueryRow]:
    result: dict[tuple[str, str], _SparseQueryRow] = {}
    rows = _array(value, "queries")
    if not rows:
        raise BaselineArtifactError("ReACC artifact must contain at least one query")
    for raw in rows:
        row = _object(raw, "query row")
        _expect_keys(
            row,
            {
                "query_sha256",
                "corpus_sha256",
                "corpus_ordinals",
                "candidate_depth",
                "actual_returned_count",
                "missing_score_floor",
                "returned",
            },
            "query row",
        )
        query_sha256 = _sha256(row["query_sha256"], "query_sha256")
        corpus_sha256 = _sha256(row["corpus_sha256"], "corpus_sha256")
        key = (query_sha256, corpus_sha256)
        if key in result:
            raise BaselineArtifactError("baseline artifact contains a duplicate query/corpus key")
        corpus_ordinals = _parse_corpus_ordinals(row["corpus_ordinals"], chunks, corpus_sha256)
        candidate_depth = _positive_integer(row["candidate_depth"], "sparse candidate depth")
        if candidate_depth != REACC_SPARSE_CANDIDATE_DEPTH:
            raise BaselineArtifactError("ReACC sparse candidate depth does not match the upstream protocol")
        actual_count = _nonnegative_integer(row["actual_returned_count"], "actual returned count")
        floor = _finite_number(row["missing_score_floor"], "missing score floor")
        returned: list[_ReturnedChunk] = []
        seen_ordinals: set[int] = set()
        previous_score: float | None = None
        for expected_rank, raw_returned in enumerate(_array(row["returned"], "returned chunks"), start=1):
            returned_row = _object(raw_returned, "returned chunk")
            _expect_keys(returned_row, {"rank", "chunk_ordinal", "score"}, "returned chunk")
            rank = _positive_integer(returned_row["rank"], "returned rank")
            if rank != expected_rank:
                raise BaselineArtifactError("ReACC sparse returned ranks must be contiguous and ordered")
            chunk_ordinal = _nonnegative_integer(returned_row["chunk_ordinal"], "returned chunk ordinal")
            if chunk_ordinal not in corpus_ordinals:
                raise BaselineArtifactError("ReACC sparse result is outside the declared query corpus")
            if chunk_ordinal in seen_ordinals:
                raise BaselineArtifactError("ReACC sparse returned list contains a duplicate chunk")
            score = _finite_number(returned_row["score"], "sparse returned score")
            if previous_score is not None and score > previous_score:
                raise BaselineArtifactError("ReACC sparse returned order contradicts strictly higher scores")
            previous_score = score
            seen_ordinals.add(chunk_ordinal)
            returned.append(_ReturnedChunk(chunk_ordinal=chunk_ordinal, score=score))
        if actual_count != len(returned):
            raise BaselineArtifactError("ReACC sparse actual returned count does not match the sealed list")
        if actual_count > min(candidate_depth, len(corpus_ordinals)):
            raise BaselineArtifactError("ReACC sparse actual returned count exceeds the candidate depth or corpus")
        if corpus_ordinals and actual_count == 0:
            raise BaselineArtifactError("ReACC sparse query omits every result for a non-empty corpus")
        if returned and floor != min(item.score for item in returned):
            raise BaselineArtifactError("ReACC sparse missing-score floor must equal the minimum returned score")
        if not returned and floor != 0.0:
            raise BaselineArtifactError("an empty ReACC sparse result must use a zero missing-score floor")
        result[key] = _SparseQueryRow(
            corpus_sha256=corpus_sha256,
            corpus_ordinals=corpus_ordinals,
            candidate_depth=candidate_depth,
            actual_returned_count=actual_count,
            missing_score_floor=floor,
            returned=tuple(returned),
        )
    return result


def _parse_dense_query_rows(
    value: Any,
    chunks: Sequence[_ChunkIdentity],
) -> dict[tuple[str, str], _DenseQueryRow]:
    result: dict[tuple[str, str], _DenseQueryRow] = {}
    rows = _array(value, "queries")
    if not rows:
        raise BaselineArtifactError("ReACC artifact must contain at least one query")
    for raw in rows:
        row = _object(raw, "query row")
        _expect_keys(
            row,
            {
                "query_sha256",
                "corpus_sha256",
                "corpus_ordinals",
                "vector_candidate_depth",
                "actual_vector_hit_count",
                "scores",
                "vector_hits",
            },
            "query row",
        )
        query_sha256 = _sha256(row["query_sha256"], "query_sha256")
        corpus_sha256 = _sha256(row["corpus_sha256"], "corpus_sha256")
        key = (query_sha256, corpus_sha256)
        if key in result:
            raise BaselineArtifactError("baseline artifact contains a duplicate query/corpus key")
        corpus_ordinals = _parse_corpus_ordinals(row["corpus_ordinals"], chunks, corpus_sha256)
        candidate_depth = _positive_integer(row["vector_candidate_depth"], "dense vector candidate depth")
        if candidate_depth != REACC_DENSE_VECTOR_CANDIDATE_DEPTH:
            raise BaselineArtifactError("ReACC dense vector depth does not match the upstream protocol")
        actual_count = _nonnegative_integer(row["actual_vector_hit_count"], "actual vector hit count")
        vector_rows = _array(row["scores"], "query scores")
        if len(vector_rows) != len(corpus_ordinals):
            raise BaselineArtifactError("dense scores do not completely cover the declared query corpus")
        parsed_rows: list[tuple[float, ...]] = []
        for vector_row in vector_rows:
            raw_scores = _array(vector_row, "dense vector-score row")
            if len(raw_scores) != REACC_DENSE_VECTOR_COUNT:
                raise BaselineArtifactError("dense rows must contain exactly eight vector scores")
            parsed_rows.append(tuple(_finite_number(score, "dense score") for score in raw_scores))
        scores_by_ordinal = dict(zip(corpus_ordinals, parsed_rows, strict=True))
        hits: list[_DenseVectorHit] = []
        # Official FAISS exposes the ordered score and repeated chunk ID, but
        # not the within-chunk vector ordinal.  Consume an equal score from the
        # chunk's eight-score multiset instead of guessing an unobservable ID.
        remaining_scores = {ordinal: list(scores) for ordinal, scores in scores_by_ordinal.items()}
        previous_score: float | None = None
        for expected_rank, raw_hit in enumerate(_array(row["vector_hits"], "dense vector hits"), start=1):
            hit_row = _object(raw_hit, "dense vector hit")
            _expect_keys(
                hit_row,
                {"rank", "chunk_ordinal", "score"},
                "dense vector hit",
            )
            rank = _positive_integer(hit_row["rank"], "dense vector rank")
            if rank != expected_rank:
                raise BaselineArtifactError("ReACC dense vector ranks must be contiguous and ordered")
            chunk_ordinal = _nonnegative_integer(hit_row["chunk_ordinal"], "dense hit chunk ordinal")
            if chunk_ordinal not in scores_by_ordinal:
                raise BaselineArtifactError("ReACC dense hit is outside the declared query corpus")
            score = _finite_number(hit_row["score"], "dense hit score")
            try:
                score_position = remaining_scores[chunk_ordinal].index(score)
            except ValueError as error:
                raise BaselineArtifactError(
                    "ReACC dense hit score is absent from or overuses its chunk score multiset"
                ) from error
            remaining_scores[chunk_ordinal].pop(score_position)
            if previous_score is not None and score > previous_score:
                raise BaselineArtifactError("ReACC dense returned order contradicts strictly higher scores")
            previous_score = score
            hits.append(
                _DenseVectorHit(
                    chunk_ordinal=chunk_ordinal,
                    score=score,
                )
            )
        expected_count = min(candidate_depth, len(corpus_ordinals) * REACC_DENSE_VECTOR_COUNT)
        if actual_count != len(hits) or actual_count != expected_count:
            raise BaselineArtifactError("ReACC dense actual vector hit count is incomplete or inconsistent")
        if hits:
            last_score = hits[-1].score
            if any(score > last_score for scores in remaining_scores.values() for score in scores):
                raise BaselineArtifactError("ReACC dense returned list omits a strictly higher vector hit")
        result[key] = _DenseQueryRow(
            corpus_sha256=corpus_sha256,
            corpus_ordinals=corpus_ordinals,
            vector_candidate_depth=candidate_depth,
            actual_vector_hit_count=actual_count,
            scores=tuple(parsed_rows),
            vector_hits=tuple(hits),
        )
    return result


def _parse_function_summaries(value: Any) -> dict[tuple[str, str], str]:
    result: dict[tuple[str, str], str] = {}
    for raw in _array(value, "functions"):
        row = _object(raw, "function summary row")
        _expect_keys(row, {"function_id", "body_sha256", "summary"}, "function summary row")
        function_id = _nonempty_string(row["function_id"], "function_id")
        if _FUNCTION_ID_RE.fullmatch(function_id) is None:
            raise BaselineArtifactError("function_id must be the canonical 20-character SHA-256 prefix")
        key = (function_id, _sha256(row["body_sha256"], "body_sha256"))
        if key in result:
            raise BaselineArtifactError("InferCom artifact contains a duplicate function ID/body-hash key")
        result[key] = _nonempty_string(row["summary"], "function summary")
    return result


def _parse_query_summaries(value: Any) -> dict[tuple[str, str], str]:
    result: dict[tuple[str, str], str] = {}
    for raw in _array(value, "queries"):
        row = _object(raw, "query summary row")
        _expect_keys(row, {"task_id", "code_sha256", "summary"}, "query summary row")
        task_id = _nonempty_string(row["task_id"], "task_id")
        key = (task_id, _sha256(row["code_sha256"], "code_sha256"))
        if key in result:
            raise BaselineArtifactError("InferCom artifact contains a duplicate task ID/code-hash key")
        result[key] = _nonempty_string(row["summary"], "query summary")
    return result


def _corpus_identity_sha256(chunks: Sequence[_ChunkIdentity]) -> str:
    canonical = sorted(chunks, key=lambda chunk: chunk.key)
    payload = [
        {"content_sha256": chunk.content_sha256, "index": chunk.index, "path": chunk.path}
        for chunk in canonical
    ]
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return _sha256_text(serialized)


def reacc_corpus_sha256(chunks: Sequence[WhitespaceChunk]) -> str:
    """Return the stable digest that binds an upstream row to one safe scope."""

    identities: list[_ChunkIdentity] = []
    seen: set[tuple[str, int]] = set()
    for chunk in chunks:
        key = (chunk.path, chunk.index)
        if key in seen:
            raise BaselineArtifactError("runtime ReACC corpus contains a duplicate chunk path/index")
        seen.add(key)
        identities.append(
            _ChunkIdentity(
                path=_relative_path(chunk.path),
                index=_nonnegative_integer(chunk.index, "runtime chunk index"),
                content_sha256=_sha256_text(chunk.normalized_content),
            )
        )
    return _corpus_identity_sha256(identities)


def _runtime_query_row(
    queries: Mapping[tuple[str, str], Any],
    query: str,
    requested: Sequence[WhitespaceChunk],
    declared: Sequence[_ChunkIdentity],
) -> tuple[Any, tuple[int, ...]]:
    positions = {chunk.key: position for position, chunk in enumerate(declared)}
    requested_ordinals = _requested_chunk_positions(requested, declared, positions)
    corpus_sha256 = _corpus_identity_sha256(tuple(declared[ordinal] for ordinal in requested_ordinals))
    key = (_sha256_text(query), corpus_sha256)
    try:
        row = queries[key]
    except KeyError as error:
        raise BaselineArtifactError("ReACC artifact has no exact query/scoped-corpus match") from error
    if tuple(sorted(requested_ordinals)) != row.corpus_ordinals:
        raise BaselineArtifactError("ReACC runtime corpus does not exactly match the sealed query corpus")
    return row, requested_ordinals


def _requested_chunk_positions(
    requested: Sequence[WhitespaceChunk],
    declared: Sequence[_ChunkIdentity],
    positions: Mapping[tuple[str, int], int],
) -> tuple[int, ...]:
    result: list[int] = []
    seen: set[tuple[str, int]] = set()
    for chunk in requested:
        key = (chunk.path, chunk.index)
        if key in seen:
            raise BaselineArtifactError("runtime ReACC corpus contains a duplicate chunk path/index")
        seen.add(key)
        try:
            position = positions[key]
        except KeyError as error:
            raise BaselineArtifactError("ReACC artifact does not completely cover the runtime chunk corpus") from error
        expected_digest = declared[position].content_sha256
        if _sha256_text(chunk.normalized_content) != expected_digest:
            raise BaselineArtifactError("ReACC runtime chunk content does not match its artifact SHA-256")
        result.append(position)
    return tuple(result)


__all__ = [
    "BASELINE_ARTIFACT_LOCK_KINDS",
    "BASELINE_ARTIFACT_LOCK_SCHEMA",
    "BaselineArtifactError",
    "BaselineArtifactLockEntry",
    "BaselineArtifactLockManifest",
    "INFERCOM_SOURCE_REVISION",
    "INFERCOM_SUMMARY_SCHEMA",
    "INFERCOM_SUMMARY_LOCK_KIND",
    "InferComSummaryArtifact",
    "REACC_DENSE_BACKEND_ID",
    "REACC_DENSE_MODEL_ID",
    "REACC_DENSE_SCHEMA",
    "REACC_DENSE_VECTOR_CANDIDATE_DEPTH",
    "REACC_DENSE_VECTOR_COUNT",
    "REACC_DENSE_LOCK_KIND",
    "REACC_SOURCE_REVISION",
    "REACC_SPARSE_BACKEND_ID",
    "REACC_SPARSE_CANDIDATE_DEPTH",
    "REACC_SPARSE_SCHEMA",
    "REACC_SPARSE_LOCK_KIND",
    "ReACCDenseScoreArtifact",
    "ReACCSparseScoreArtifact",
    "load_infercom_summary_artifact",
    "load_baseline_artifact_lock_manifest",
    "load_reacc_dense_score_artifact",
    "load_reacc_sparse_score_artifact",
    "reacc_corpus_sha256",
]
