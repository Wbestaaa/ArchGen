"""Deterministic, leakage-safe input packs for the pinned ReACC upstream code.

The official ReACC implementation expects a flat integer-ID corpus and one
query at a time.  ArchGen, by contrast, identifies chunks by repository path
and per-file index and may restrict the corpus with a task-specific candidate
scope.  This module bridges those representations without importing or running
upstream code.  It only consumes a :class:`TaskVisibleRepository`, excludes the
current target before any source shard is loaded, and records the reversible
integer-ID/path map needed to convert official returned lists into the strict
ReACC v2 artifacts.

An ArchGen candidate scope is an online result.  Formal input packs therefore
accept it only through a separately checksum-pinned replay manifest.  They do
not silently substitute a deterministic/mock intent.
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
from types import MappingProxyType
from typing import Any, NoReturn

from .baseline_artifacts import REACC_SOURCE_REVISION, reacc_corpus_sha256
from .config import ExperimentConfig
from .fine_retrieval import FineIndex, WhitespaceChunk
from .task_view import TaskVisibleRepository, normalize_repository_path
from .types import ArchGenMode, CompletionTask

REACC_INPUT_PACK_SCHEMA = "archgen.reacc.upstream-input-pack/v1"
REACC_CANDIDATE_SCOPE_MANIFEST_SCHEMA = "archgen.reacc.candidate-scope-replay/v1"
REACC_INPUT_PACK_EXPORTER_VERSION = "archgen-reacc-input-pack-v1"

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_MAX_SCOPE_MANIFEST_BYTES = 64 * 1024 * 1024


class ReACCInputPackError(ValueError):
    """Raised when an input pack cannot be constructed without ambiguity."""


@dataclass(frozen=True, slots=True)
class ReACCCandidateScopeEntry:
    """The retrieval-visible part of one sealed ``CandidateScope``."""

    repository: str
    task_id: str
    repository_revision: str
    view_hash: str
    mode: ArchGenMode
    current_module_id: str | None
    intent: str
    external_budget: int
    allowed_files: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReACCCandidateScopeManifest:
    """A checksum-pinned collection of exact online ArchGen scopes."""

    artifact_sha256: str
    scope_protocol_fingerprint: str
    producer_config_fingerprint: str
    dataset_sha256: str
    entries: tuple[ReACCCandidateScopeEntry, ...]
    _entries_by_key: Mapping[tuple[str, str], ReACCCandidateScopeEntry]

    def entry(
        self,
        *,
        repository: str,
        task_id: str,
        repository_revision: str,
        view_hash: str,
        mode: ArchGenMode,
    ) -> ReACCCandidateScopeEntry:
        """Return the exact task scope or fail closed on any snapshot drift."""

        try:
            entry = self._entries_by_key[(repository, task_id)]
        except KeyError as error:
            raise ReACCInputPackError("candidate scope replay has no exact task entry") from error
        if entry.repository_revision != repository_revision:
            raise ReACCInputPackError("candidate scope repository revision does not match")
        if entry.view_hash != view_hash:
            raise ReACCInputPackError("candidate scope task view does not match")
        if entry.mode is not mode:
            raise ReACCInputPackError("candidate scope ArchGen mode does not match")
        return entry


def load_reacc_candidate_scope_manifest(
    path: str | Path,
    *,
    expected_sha256: str,
    expected_scope_protocol_fingerprint: str,
    expected_dataset_sha256: str,
) -> ReACCCandidateScopeManifest:
    """Load a strict scope replay without following links or reading env files."""

    payload, artifact_sha256 = _load_json_object(path)
    expected_digest = _sha256(expected_sha256, "expected candidate scope manifest SHA-256")
    if not hmac.compare_digest(artifact_sha256, expected_digest):
        raise ReACCInputPackError("candidate scope manifest checksum does not match")
    _expect_keys(
        payload,
        {
            "schema",
            "scope_protocol_fingerprint",
            "producer_config_fingerprint",
            "dataset_sha256",
            "entries",
        },
        "candidate scope manifest",
    )
    if payload["schema"] != REACC_CANDIDATE_SCOPE_MANIFEST_SCHEMA:
        raise ReACCInputPackError("candidate scope manifest schema is unsupported")
    scope_protocol_fingerprint = _sha256(
        payload["scope_protocol_fingerprint"],
        "scope_protocol_fingerprint",
    )
    producer_config_fingerprint = _sha256(
        payload["producer_config_fingerprint"],
        "producer_config_fingerprint",
    )
    dataset_sha256 = _sha256(payload["dataset_sha256"], "dataset_sha256")
    if scope_protocol_fingerprint != _sha256(
        expected_scope_protocol_fingerprint,
        "expected scope protocol fingerprint",
    ):
        raise ReACCInputPackError("candidate scope protocol fingerprint does not match")
    if dataset_sha256 != _sha256(expected_dataset_sha256, "expected dataset SHA-256"):
        raise ReACCInputPackError("candidate scope dataset checksum does not match")

    entries: list[ReACCCandidateScopeEntry] = []
    entries_by_key: dict[tuple[str, str], ReACCCandidateScopeEntry] = {}
    for raw in _array(payload["entries"], "candidate scope entries"):
        row = _object(raw, "candidate scope entry")
        _expect_keys(
            row,
            {
                "repository",
                "task_id",
                "repository_revision",
                "view_hash",
                "mode",
                "current_module_id",
                "intent",
                "external_budget",
                "allowed_files",
            },
            "candidate scope entry",
        )
        try:
            mode = ArchGenMode(_canonical_string(row["mode"], "candidate scope mode", allow_empty=False))
        except ValueError as error:
            raise ReACCInputPackError("candidate scope mode is unsupported") from error
        current_module_id = row["current_module_id"]
        if current_module_id is not None:
            current_module_id = _canonical_string(
                current_module_id,
                "current_module_id",
                allow_empty=False,
            )
        external_budget = row["external_budget"]
        if isinstance(external_budget, bool) or not isinstance(external_budget, int) or external_budget < 0:
            raise ReACCInputPackError("candidate scope external budget must be a non-negative integer")
        allowed_files = tuple(
            normalize_repository_path(_canonical_string(item, "allowed file", allow_empty=False))
            for item in _array(row["allowed_files"], "candidate scope allowed files")
        )
        if allowed_files != tuple(sorted(set(allowed_files))):
            raise ReACCInputPackError("candidate scope allowed files must be sorted and unique")
        entry = ReACCCandidateScopeEntry(
            repository=_canonical_string(row["repository"], "repository", allow_empty=False),
            task_id=_canonical_string(row["task_id"], "task_id", allow_empty=False),
            repository_revision=_canonical_string(
                row["repository_revision"],
                "repository_revision",
                allow_empty=False,
            ),
            view_hash=_sha256(row["view_hash"], "view_hash"),
            mode=mode,
            current_module_id=current_module_id,
            intent=_text(row["intent"], "intent"),
            external_budget=external_budget,
            allowed_files=allowed_files,
        )
        key = (entry.repository, entry.task_id)
        if key in entries_by_key:
            raise ReACCInputPackError("candidate scope manifest contains a duplicate task entry")
        entries_by_key[key] = entry
        entries.append(entry)
    if entries != sorted(entries, key=lambda entry: (entry.repository, entry.task_id)):
        raise ReACCInputPackError("candidate scope entries must use repository/task order")
    return ReACCCandidateScopeManifest(
        artifact_sha256=artifact_sha256,
        scope_protocol_fingerprint=scope_protocol_fingerprint,
        producer_config_fingerprint=producer_config_fingerprint,
        dataset_sha256=dataset_sha256,
        entries=tuple(entries),
        _entries_by_key=MappingProxyType(entries_by_key),
    )


def reacc_task_hash(task: CompletionTask) -> str:
    """Hash exactly the method-visible task capability, never evaluator labels."""

    metadata = _canonical_json_value(dict(task.metadata), label="task metadata")
    payload = {
        "cursor_line": task.cursor_line,
        "cursor_prefix_sha256": (
            None if task.cursor_prefix is None else _sha256_text(task.cursor_prefix)
        ),
        "file_path": task.file_path,
        "language": task.language,
        "metadata": metadata,
        "prefix_sha256": _sha256_text(task.prefix),
        "repository": task.repository,
        "task_id": task.task_id,
    }
    return _sha256_text(_canonical_json(payload))


def reacc_scope_protocol_fingerprint(config: ExperimentConfig) -> str:
    """Hash only controls capable of changing an online CandidateScope.

    Baseline artifact paths/checksums and runtime cost controls are excluded on
    purpose.  Including them creates a cycle: official artifacts require the
    scope to be staged, while adding their final checksums would invalidate
    that staged scope.  The replay still records its producer's complete config
    fingerprint separately for provenance.
    """

    llm = config.llm.model_dump(mode="json")
    scope_llm = {
        key: llm[key]
        for key in (
            "provider",
            "base_url",
            "model_id",
            "thinking",
            "temperature",
            "top_p",
            "candidates",
            "max_input_tokens",
            "max_output_tokens",
        )
    }
    payload = {
        "schema": "archgen.reacc.scope-protocol-fingerprint/v1",
        "dataset": config.dataset.model_dump(mode="json"),
        "llm": scope_llm,
        "tokenizer": config.tokenizer.model_dump(mode="json"),
        "embedding": config.embedding.model_dump(mode="json"),
        "static_analysis": config.static_analysis.model_dump(mode="json"),
        "recovery": config.recovery.model_dump(mode="json"),
        "coarse": config.coarse.model_dump(mode="json", by_alias=True),
        "archgen_mode": config.archgen_mode.value,
        "tool_version": config.tool_version,
    }
    return _sha256_text(_canonical_json(payload))


def build_reacc_input_pack(
    config: ExperimentConfig,
    task: CompletionTask,
    repository: TaskVisibleRepository,
    *,
    dataset_sha256: str,
    config_entry_sha256: str,
    candidate_scope: ReACCCandidateScopeEntry | None = None,
    candidate_scope_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Build one exact official-input pack for configured upstream ReACC methods.

    No upstream retriever, model provider, or environment loader is invoked.
    The current target is removed from every path set before ``FineIndex`` is
    allowed to open source shards.
    """

    if repository.target_path != task.file_path:
        raise ReACCInputPackError("task-visible repository target does not match the task")
    if repository.repository != task.repository or repository.language != task.language:
        raise ReACCInputPackError("task-visible repository identity does not match the task")
    if task.language != "python" or config.dataset.language != "python":
        raise ReACCInputPackError("official ReACC input packs are Python-only")
    if config.dataset.language != task.language:
        raise ReACCInputPackError("config language does not match the task")
    if task.file_path not in repository._base.paths():  # noqa: SLF001 - verifies path-only presence
        raise ReACCInputPackError("current target is unavailable or unsafe in the repository snapshot")

    configured = tuple(
        method
        for method in config.methods
        if method.name in {"reacc", "reacc_archgen"}
    )
    if not configured:
        raise ReACCInputPackError("config contains no ReACC method")
    if any(
        method.profile != "official_python" or method.fidelity != "upstream"
        for method in configured
    ):
        raise ReACCInputPackError("input packs require the official upstream Python ReACC profile")

    dataset_digest = _sha256(dataset_sha256, "dataset SHA-256")
    entry_digest = _sha256(config_entry_sha256, "config entry SHA-256")
    revision = repository.revision()
    view_hash = repository.view_hash()
    all_paths = repository.paths()
    non_target_paths = tuple(path for path in all_paths if path != task.file_path)

    scope_specs: list[dict[str, Any]] = []
    for method in configured:
        if method.name == "reacc":
            scope_specs.append(
                {
                    "method": "reacc",
                    "candidate_scope": None,
                    "retrieval_allowed_files": non_target_paths,
                    "query": task.prefix,
                }
            )
            continue
        if candidate_scope is None or candidate_scope_manifest_sha256 is None:
            raise ReACCInputPackError(
                "ReACC+ArchGen requires a checksum-pinned exact candidate scope replay"
            )
        if (
            candidate_scope.repository != task.repository
            or candidate_scope.task_id != task.task_id
            or candidate_scope.repository_revision != revision.revision
            or candidate_scope.view_hash != view_hash
            or candidate_scope.mode is not config.archgen_mode
        ):
            raise ReACCInputPackError("candidate scope does not match the exact task/config snapshot")
        unknown = tuple(path for path in candidate_scope.allowed_files if path not in all_paths)
        if unknown:
            raise ReACCInputPackError("candidate scope contains a path outside the task-visible repository")
        retrieval_allowed = tuple(
            path for path in candidate_scope.allowed_files if path != task.file_path
        )
        query = task.prefix
        if (
            candidate_scope.mode in {ArchGenMode.SCOPE_INTENT, ArchGenMode.FULL_ARCHGEN}
            and candidate_scope.intent
        ):
            query = f"{query}\n{candidate_scope.intent}"
        scope_specs.append(
            {
                "method": "reacc_archgen",
                "candidate_scope": {
                    "allowed_files": list(candidate_scope.allowed_files),
                    "current_module_id": candidate_scope.current_module_id,
                    "external_budget": candidate_scope.external_budget,
                    "intent": candidate_scope.intent,
                    "mode": candidate_scope.mode.value,
                    "replay_manifest_sha256": _sha256(
                        candidate_scope_manifest_sha256,
                        "candidate scope replay manifest SHA-256",
                    ),
                },
                "retrieval_allowed_files": retrieval_allowed,
                "query": query,
            }
        )

    requested_paths = tuple(
        sorted(
            {
                path
                for scope in scope_specs
                for path in scope["retrieval_allowed_files"]
                if path != task.file_path
            }
        )
    )
    if task.file_path in requested_paths:
        raise ReACCInputPackError("current target reached the pre-load candidate path set")

    index = FineIndex.from_repository(repository, chunk_size=300)
    all_chunks = index.chunks_for(
        allowed_paths=requested_paths,
        excluded_paths=(task.file_path,),
    )
    if task.file_path in index.loaded_paths or any(chunk.path == task.file_path for chunk in all_chunks):
        raise ReACCInputPackError("current target entered the ReACC source index")
    if tuple((chunk.path, chunk.index) for chunk in all_chunks) != tuple(
        sorted((chunk.path, chunk.index) for chunk in all_chunks)
    ):
        raise ReACCInputPackError("ReACC chunks are not in stable path/index order")

    chunk_ordinals = {(chunk.path, chunk.index): ordinal for ordinal, chunk in enumerate(all_chunks)}
    chunk_rows = [_chunk_row(ordinal, chunk) for ordinal, chunk in enumerate(all_chunks)]
    scope_rows: list[dict[str, Any]] = []
    for scope in scope_specs:
        allowed = frozenset(scope["retrieval_allowed_files"])
        scoped_chunks = tuple(chunk for chunk in all_chunks if chunk.path in allowed)
        ordinals = [chunk_ordinals[(chunk.path, chunk.index)] for chunk in scoped_chunks]
        row_without_hash = {
            "candidate_scope": scope["candidate_scope"],
            "corpus_ordinals": ordinals,
            "corpus_sha256": reacc_corpus_sha256(scoped_chunks),
            "method": scope["method"],
            "query": scope["query"],
            "query_sha256": _sha256_text(scope["query"]),
            "retrieval_allowed_files": list(scope["retrieval_allowed_files"]),
        }
        scope_rows.append(
            {
                **row_without_hash,
                "scope_sha256": _sha256_text(_canonical_json(row_without_hash)),
            }
        )

    loaded_paths = index.loaded_paths
    loaded_path_digest = _sha256_text(_canonical_json(list(loaded_paths)))
    payload: dict[str, Any] = {
        "schema": REACC_INPUT_PACK_SCHEMA,
        "source_revision": REACC_SOURCE_REVISION,
        "exporter_version": REACC_INPUT_PACK_EXPORTER_VERSION,
        "config_fingerprint": config.fingerprint(),
        "scope_protocol_fingerprint": reacc_scope_protocol_fingerprint(config),
        "config_entry_sha256": entry_digest,
        "dataset": {
            "language": config.dataset.language,
            "name": config.dataset.name,
            "sha256": dataset_digest,
            "source_revision": config.dataset.source_revision,
        },
        "task": {
            "file_path": task.file_path,
            "language": task.language,
            "repository": task.repository,
            "repository_dirty": revision.dirty,
            "repository_revision": revision.revision,
            "task_hash": reacc_task_hash(task),
            "task_id": task.task_id,
            "view_hash": view_hash,
        },
        "chunking": {
            "chunk_size": 300,
            "id_space": "zero_based_integer_chunk_ordinal",
            "ordering": "path_then_file_chunk_index",
            "serialization": "strip_split_whitespace_join",
            "unit": "whitespace_token",
        },
        "chunks": chunk_rows,
        "scopes": scope_rows,
        "target_exclusion_audit": {
            "candidate_paths_before_load": list(requested_paths),
            "current_target_chunk_count": 0,
            "current_target_in_loaded_paths": False,
            "current_target_in_requested_paths": False,
            "exclude_before_read": True,
            "loaded_path_count": len(loaded_paths),
            "loaded_paths": list(loaded_paths),
            "loaded_paths_sha256": loaded_path_digest,
            "passed": True,
            "target_path": task.file_path,
            "target_was_path_only_during_revision": True,
        },
    }
    validate_reacc_input_pack(payload)
    return payload


def canonical_reacc_input_pack_bytes(payload: Mapping[str, Any]) -> bytes:
    """Validate and serialize a pack deterministically for immutable publication."""

    validate_reacc_input_pack(payload)
    return (_canonical_json(payload, indent=2) + "\n").encode("utf-8")


def validate_reacc_input_pack(payload: Mapping[str, Any]) -> None:
    """Check all protocol hashes and target-exclusion invariants in a pack."""

    _expect_keys(
        payload,
        {
            "schema",
            "source_revision",
            "exporter_version",
            "config_fingerprint",
            "scope_protocol_fingerprint",
            "config_entry_sha256",
            "dataset",
            "task",
            "chunking",
            "chunks",
            "scopes",
            "target_exclusion_audit",
        },
        "ReACC input pack",
    )
    if payload["schema"] != REACC_INPUT_PACK_SCHEMA:
        raise ReACCInputPackError("ReACC input pack schema is unsupported")
    if payload["source_revision"] != REACC_SOURCE_REVISION:
        raise ReACCInputPackError("ReACC input pack source revision does not match")
    if payload["exporter_version"] != REACC_INPUT_PACK_EXPORTER_VERSION:
        raise ReACCInputPackError("ReACC input pack exporter version does not match")
    _sha256(payload["config_fingerprint"], "config_fingerprint")
    _sha256(payload["scope_protocol_fingerprint"], "scope_protocol_fingerprint")
    _sha256(payload["config_entry_sha256"], "config_entry_sha256")

    dataset = _object(payload["dataset"], "dataset")
    _expect_keys(dataset, {"language", "name", "sha256", "source_revision"}, "dataset")
    if dataset["language"] != "python":
        raise ReACCInputPackError("ReACC input pack dataset language must be Python")
    _canonical_string(dataset["name"], "dataset name", allow_empty=False)
    _sha256(dataset["sha256"], "dataset SHA-256")
    _canonical_string(dataset["source_revision"], "dataset source revision", allow_empty=False)

    chunking = _object(payload["chunking"], "chunking")
    _expect_keys(
        chunking,
        {"chunk_size", "id_space", "ordering", "serialization", "unit"},
        "chunking",
    )
    if chunking != {
        "chunk_size": 300,
        "id_space": "zero_based_integer_chunk_ordinal",
        "ordering": "path_then_file_chunk_index",
        "serialization": "strip_split_whitespace_join",
        "unit": "whitespace_token",
    }:
        raise ReACCInputPackError("ReACC input pack chunking protocol does not match")

    task = _object(payload["task"], "task")
    _expect_keys(
        task,
        {
            "file_path",
            "language",
            "repository",
            "repository_dirty",
            "repository_revision",
            "task_hash",
            "task_id",
            "view_hash",
        },
        "task",
    )
    target_path = normalize_repository_path(_canonical_string(task["file_path"], "target path", allow_empty=False))
    if task["language"] != "python":
        raise ReACCInputPackError("ReACC input pack task language must be Python")
    _canonical_string(task["repository"], "repository", allow_empty=False)
    _canonical_string(task["repository_revision"], "repository revision", allow_empty=False)
    _canonical_string(task["task_id"], "task ID", allow_empty=False)
    _sha256(task["task_hash"], "task_hash")
    _sha256(task["view_hash"], "view_hash")
    if not isinstance(task["repository_dirty"], bool):
        raise ReACCInputPackError("repository_dirty must be boolean")

    chunks = _array(payload["chunks"], "chunks")
    chunk_identities: list[tuple[str, int, str]] = []
    chunk_objects: list[WhitespaceChunk] = []
    for expected_ordinal, raw in enumerate(chunks):
        row = _object(raw, "chunk")
        _expect_keys(
            row,
            {"chunk_id", "path", "index", "content", "content_sha256", "token_count"},
            "chunk",
        )
        if (
            isinstance(row["chunk_id"], bool)
            or not isinstance(row["chunk_id"], int)
            or row["chunk_id"] != expected_ordinal
        ):
            raise ReACCInputPackError("chunk IDs must be contiguous zero-based ordinals")
        path = normalize_repository_path(_canonical_string(row["path"], "chunk path", allow_empty=False))
        index = row["index"]
        token_count = row["token_count"]
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ReACCInputPackError("chunk index must be a non-negative integer")
        if isinstance(token_count, bool) or not isinstance(token_count, int) or not 1 <= token_count <= 300:
            raise ReACCInputPackError("chunk token count must be in [1, 300]")
        content = _canonical_string(row["content"], "chunk content", allow_empty=False)
        if content != " ".join(content.split()) or len(content.split()) != token_count:
            raise ReACCInputPackError("chunk content is not the official whitespace-normalized representation")
        content_sha256 = _sha256(row["content_sha256"], "content_sha256")
        if content_sha256 != _sha256_text(content):
            raise ReACCInputPackError("chunk content checksum does not match")
        chunk_identities.append((path, index, content_sha256))
        chunk_objects.append(
            WhitespaceChunk(
                path=path,
                index=index,
                content=content,
                start_line=1,
                end_line=1,
                tokens=(),
            )
        )
    if chunk_identities != sorted(chunk_identities, key=lambda row: (row[0], row[1])):
        raise ReACCInputPackError("chunks must use stable path/index order")
    if len({(row[0], row[1]) for row in chunk_identities}) != len(chunk_identities):
        raise ReACCInputPackError("chunks contain a duplicate path/index")
    if any(path == target_path for path, _, _ in chunk_identities):
        raise ReACCInputPackError("current target appears in the chunk corpus")

    scopes = _array(payload["scopes"], "scopes")
    if not scopes:
        raise ReACCInputPackError("ReACC input pack must contain at least one scope")
    methods: list[str] = []
    for raw in scopes:
        row = _object(raw, "scope")
        _expect_keys(
            row,
            {
                "candidate_scope",
                "corpus_ordinals",
                "corpus_sha256",
                "method",
                "query",
                "query_sha256",
                "retrieval_allowed_files",
                "scope_sha256",
            },
            "scope",
        )
        method = _canonical_string(row["method"], "method", allow_empty=False)
        if method not in {"reacc", "reacc_archgen"} or method in methods:
            raise ReACCInputPackError("scope methods must be unique supported ReACC slugs")
        methods.append(method)
        query = _text(row["query"], "query")
        if _sha256_text(query) != _sha256(row["query_sha256"], "query_sha256"):
            raise ReACCInputPackError("scope query checksum does not match")
        allowed_files = tuple(
            normalize_repository_path(_canonical_string(path, "retrieval path", allow_empty=False))
            for path in _array(row["retrieval_allowed_files"], "retrieval allowed files")
        )
        if allowed_files != tuple(sorted(set(allowed_files))) or target_path in allowed_files:
            raise ReACCInputPackError("retrieval paths must be sorted, unique, and target-free")
        ordinals = tuple(_ordinal(value, len(chunks)) for value in _array(row["corpus_ordinals"], "ordinals"))
        if ordinals != tuple(sorted(set(ordinals))):
            raise ReACCInputPackError("corpus ordinals must be sorted and unique")
        scoped_chunks = tuple(chunk_objects[ordinal] for ordinal in ordinals)
        if any(chunk.path not in allowed_files for chunk in scoped_chunks):
            raise ReACCInputPackError("scope corpus contains a chunk outside its allowed paths")
        expected_ordinals = tuple(
            index for index, chunk in enumerate(chunk_objects) if chunk.path in allowed_files
        )
        if ordinals != expected_ordinals:
            raise ReACCInputPackError("scope corpus does not exactly cover its allowed paths")
        if reacc_corpus_sha256(scoped_chunks) != _sha256(row["corpus_sha256"], "corpus_sha256"):
            raise ReACCInputPackError("scope corpus checksum does not match")
        row_without_hash = {key: value for key, value in row.items() if key != "scope_sha256"}
        if _sha256_text(_canonical_json(row_without_hash)) != _sha256(row["scope_sha256"], "scope_sha256"):
            raise ReACCInputPackError("scope checksum does not match")
        candidate_allowed = _validate_candidate_scope(row["candidate_scope"], method)
        if method == "reacc_archgen":
            assert candidate_allowed is not None
            if allowed_files != tuple(path for path in candidate_allowed if path != target_path):
                raise ReACCInputPackError(
                    "ReACC+ArchGen retrieval paths do not exactly match its candidate scope"
                )
    expected_method_order = [method for method in ("reacc", "reacc_archgen") if method in methods]
    if methods != expected_method_order:
        raise ReACCInputPackError("scope methods do not use locked experiment order")

    audit = _object(payload["target_exclusion_audit"], "target exclusion audit")
    _expect_keys(
        audit,
        {
            "candidate_paths_before_load",
            "current_target_chunk_count",
            "current_target_in_loaded_paths",
            "current_target_in_requested_paths",
            "exclude_before_read",
            "loaded_path_count",
            "loaded_paths",
            "loaded_paths_sha256",
            "passed",
            "target_path",
            "target_was_path_only_during_revision",
        },
        "target exclusion audit",
    )
    audit_target = normalize_repository_path(
        _canonical_string(audit["target_path"], "audit target path", allow_empty=False)
    )
    loaded_paths = tuple(
        normalize_repository_path(_canonical_string(path, "loaded path", allow_empty=False))
        for path in _array(audit["loaded_paths"], "loaded paths")
    )
    candidate_paths = tuple(
        normalize_repository_path(_canonical_string(path, "candidate path", allow_empty=False))
        for path in _array(audit["candidate_paths_before_load"], "candidate paths")
    )
    if (
        audit_target != target_path
        or target_path in loaded_paths
        or target_path in candidate_paths
        or loaded_paths != tuple(sorted(set(loaded_paths)))
        or candidate_paths != tuple(sorted(set(candidate_paths)))
        or isinstance(audit["current_target_chunk_count"], bool)
        or audit["current_target_chunk_count"] != 0
        or audit["current_target_in_loaded_paths"] is not False
        or audit["current_target_in_requested_paths"] is not False
        or audit["exclude_before_read"] is not True
        or audit["target_was_path_only_during_revision"] is not True
        or audit["passed"] is not True
        or isinstance(audit["loaded_path_count"], bool)
        or not isinstance(audit["loaded_path_count"], int)
        or audit["loaded_path_count"] != len(loaded_paths)
        or _sha256_text(_canonical_json(list(loaded_paths)))
        != _sha256(audit["loaded_paths_sha256"], "loaded_paths_sha256")
    ):
        raise ReACCInputPackError("target exclusion audit is inconsistent")
    chunk_paths = tuple(sorted({path for path, _, _ in chunk_identities}))
    if (
        any(path not in loaded_paths for path in chunk_paths)
        or loaded_paths != candidate_paths
    ):
        raise ReACCInputPackError("target exclusion audit does not cover the exported corpus")


def _chunk_row(ordinal: int, chunk: WhitespaceChunk) -> dict[str, Any]:
    content = chunk.normalized_content
    tokens = content.split()
    if not tokens or len(tokens) > 300:
        raise ReACCInputPackError("ReACC chunk does not satisfy the locked 300-token protocol")
    return {
        "chunk_id": ordinal,
        "content": content,
        "content_sha256": _sha256_text(content),
        "index": chunk.index,
        "path": chunk.path,
        "token_count": len(tokens),
    }


def _validate_candidate_scope(value: Any, method: str) -> tuple[str, ...] | None:
    if method == "reacc":
        if value is not None:
            raise ReACCInputPackError("baseline ReACC cannot carry an ArchGen candidate scope")
        return None
    row = _object(value, "candidate scope")
    _expect_keys(
        row,
        {
            "allowed_files",
            "current_module_id",
            "external_budget",
            "intent",
            "mode",
            "replay_manifest_sha256",
        },
        "candidate scope",
    )
    allowed_files = tuple(
        normalize_repository_path(_canonical_string(path, "candidate scope path", allow_empty=False))
        for path in _array(row["allowed_files"], "candidate scope allowed files")
    )
    if allowed_files != tuple(sorted(set(allowed_files))):
        raise ReACCInputPackError("candidate scope files must be sorted and unique")
    if row["current_module_id"] is not None:
        _canonical_string(row["current_module_id"], "current_module_id", allow_empty=False)
    _text(row["intent"], "intent")
    try:
        ArchGenMode(_canonical_string(row["mode"], "mode", allow_empty=False))
    except ValueError as error:
        raise ReACCInputPackError("candidate scope mode is unsupported") from error
    budget = row["external_budget"]
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ReACCInputPackError("candidate scope external budget is invalid")
    _sha256(row["replay_manifest_sha256"], "replay_manifest_sha256")
    # The target can legitimately be absent for an empty/recovery edge case;
    # if present, it is retained only in the CandidateScope record and never in
    # retrieval_allowed_files or the chunk corpus.
    return allowed_files


def _load_json_object(path: str | Path) -> tuple[dict[str, Any], str]:
    artifact = Path(path)
    if any(part.lower() == ".env" or part.lower().startswith(".env.") for part in artifact.parts):
        raise ReACCInputPackError("environment files cannot be candidate scope manifests")
    if artifact.suffix.lower() != ".json":
        raise ReACCInputPackError("candidate scope manifests must use the .json suffix")
    if artifact.is_symlink() or any(parent.is_symlink() for parent in artifact.parents):
        raise ReACCInputPackError("candidate scope manifests cannot use symbolic links")
    if not artifact.is_file():
        raise ReACCInputPackError("candidate scope manifest is not a regular file")
    try:
        if artifact.stat().st_size > _MAX_SCOPE_MANIFEST_BYTES:
            raise ReACCInputPackError("candidate scope manifest exceeds the size limit")
        raw = artifact.read_bytes()
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReACCInputPackError("candidate scope manifest is not strict UTF-8 JSON") from error
    if not isinstance(payload, dict):
        raise ReACCInputPackError("candidate scope manifest root must be an object")
    return payload, hashlib.sha256(raw).hexdigest()


def _canonical_json(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=indent,
        separators=(",", ":") if indent is None else None,
        sort_keys=True,
        allow_nan=False,
    )


def _canonical_json_value(value: Any, *, label: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ReACCInputPackError(f"{label} contains a non-finite number")
        return value
    if isinstance(value, (list, tuple)):
        return [_canonical_json_value(item, label=label) for item in value]
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ReACCInputPackError(f"{label} contains a non-string key")
        return {
            key: _canonical_json_value(child, label=label)
            for key, child in sorted(value.items())
        }
    raise ReACCInputPackError(f"{label} contains a non-JSON value")


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ReACCInputPackError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _canonical_string(value: Any, label: str, *, allow_empty: bool) -> str:
    if not isinstance(value, str) or _CONTROL_RE.search(value):
        raise ReACCInputPackError(f"{label} must be a canonical string")
    if not allow_empty and (not value or value.strip() != value):
        raise ReACCInputPackError(f"{label} must be a non-empty trimmed string")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or "\x00" in value:
        raise ReACCInputPackError(f"{label} must be text without NUL bytes")
    return value


def _expect_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise ReACCInputPackError(f"{label} has missing or unknown fields")


def _array(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ReACCInputPackError(f"{label} must be an array")
    return value


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ReACCInputPackError(f"{label} must be an object")
    return value


def _ordinal(value: Any, length: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < length:
        raise ReACCInputPackError("corpus ordinal is outside the exported chunk table")
    return value


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ReACCInputPackError("candidate scope manifest contains a duplicate object key")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> NoReturn:
    del value
    raise ReACCInputPackError("candidate scope manifest contains a non-finite number")


__all__ = [
    "REACC_CANDIDATE_SCOPE_MANIFEST_SCHEMA",
    "REACC_INPUT_PACK_EXPORTER_VERSION",
    "REACC_INPUT_PACK_SCHEMA",
    "ReACCCandidateScopeEntry",
    "ReACCCandidateScopeManifest",
    "ReACCInputPackError",
    "build_reacc_input_pack",
    "canonical_reacc_input_pack_bytes",
    "load_reacc_candidate_scope_manifest",
    "reacc_scope_protocol_fingerprint",
    "reacc_task_hash",
    "validate_reacc_input_pack",
]
