#!/usr/bin/env python3
"""Produce strict ReACC dense/sparse JSON from one sealed input pack.

This executable is the producer-side half of ``run_upstream_producer.py``.
It is intentionally self-contained so that it can run in a separately locked
ReACC environment without importing the ArchGen runtime.  Formal execution:

* accepts only strict UTF-8 JSON as task/result interchange (never pickle);
* verifies its own source, the pinned official checkout, model tree, parser
  library, Python runtime, and every declared package version;
* calls the pinned official Python processor and Roberta retriever semantics;
* preserves the observable FAISS ``IndexFlatIP`` top-100 vector-hit order;
* obtains sparse scores from BEIR 1.0.1 backed by Elasticsearch 7.9.1; and
* publishes neither output unless both canonical JSON documents are complete.

The repository ships an *unreviewed template* environment declaration.  This
program refuses it.  A formal producer owner must build the isolated runtime,
fill every checksum/version, set ``status`` to ``reviewed``, and archive the
resulting lock and preflight receipt before invoking the bridge.

The official retriever is deliberately pinned as a trusted local
``pytorch_model.bin`` byte artifact. That Torch format is pickle-capable; it is
not interchange data and this adapter does not claim that it is safetensors.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import random
import re
import shutil
import sys
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn, Protocol

ADAPTER_SCHEMA = "archgen.reacc.producer-environment-lock/v1"
ADAPTER_VERSION = "archgen-reacc-strict-json-producer-v1"
INPUT_SCHEMA = "archgen.reacc.upstream-input-pack/v1"
DENSE_SCHEMA = "archgen.reacc.official-dense-result/v1"
SPARSE_SCHEMA = "archgen.reacc.official-sparse-result/v1"
SOURCE_REVISION = "5d998ffdf5599cbd1ed36bf56adeadb573eb8c78"
MODEL_ID = "microsoft/reacc-py-retriever"
MODEL_REVISION = "de6f2dd28daea74432154cb14d78859e4bda6198"
MODEL_WEIGHT_SHA256 = "6c72a096067987d4d092b8ac0f3156b4a38974a446e3225d09f01a7a4ad1dbdd"
MODEL_TREE_SHA256 = "94778f2404f27174dcc9bc930ea1b40565cc61721792b68984176f778aa9b476"
DENSE_BACKEND_ID = "faiss-index-flat-ip-max8"
SPARSE_BACKEND_ID = "beir-elasticsearch-bm25"
SPARSE_BACKEND_VERSION = (
    "beir-1.0.1+elasticsearch-client-7.9.1+elasticsearch-server-7.9.1"
)
VECTOR_COUNT = 8
VECTOR_CANDIDATE_DEPTH = 100
SPARSE_CANDIDATE_DEPTH = 1000
BLOCK_SIZE = 512

_MAX_JSON_BYTES = 512 * 1024 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_SAFE_INDEX_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,120}\Z")
_EXCLUDED_TREE_DIRECTORIES = frozenset(
    {".git", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
)


class ProducerError(ValueError):
    """Fail-closed producer error with a stable, non-sensitive code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class ProducerIdentity:
    model_revision: str
    model_checksum_sha256: str
    dense_backend_version: str
    sparse_backend_version: str
    sparse_backend_config_sha256: str


@dataclass(frozen=True, slots=True)
class DenseSearchResult:
    scores: tuple[tuple[float, ...], ...]
    vector_hits: tuple[tuple[int, float], ...]


class DenseEncoder(Protocol):
    def encode_documents(self, texts: Sequence[str]) -> tuple[tuple[tuple[float, ...], ...], ...]: ...

    def encode_queries(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]: ...


class DenseSearcher(Protocol):
    def search(
        self,
        query: Sequence[float],
        document_vectors: Sequence[Sequence[Sequence[float]]],
    ) -> DenseSearchResult: ...


class SparseSearcher(Protocol):
    def search(
        self,
        *,
        scope_index: int,
        corpus: Mapping[int, str],
        query: str,
        candidate_depth: int,
    ) -> tuple[tuple[int, float], ...]: ...


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_tree(root: Path) -> str:
    """Match ``archgen.artifacts.sha256_tree`` without importing ArchGen."""

    if root.is_symlink() or not root.is_dir():
        raise ProducerError("model_tree_invalid", "model checkpoint must be a regular directory tree")
    files: list[Path] = []
    try:
        for path in root.rglob("*"):
            relative = path.relative_to(root)
            if _EXCLUDED_TREE_DIRECTORIES.intersection(relative.parts) or path.suffix == ".pyc":
                continue
            if path.is_symlink() or (not path.is_file() and not path.is_dir()):
                raise ProducerError("model_tree_invalid", "model checkpoint contains a link or special entry")
            if path.is_file():
                files.append(path)
    except OSError as error:
        raise ProducerError("model_tree_invalid", "model checkpoint tree cannot be inspected") from error
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.relative_to(root).as_posix()):
        relative_bytes = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative_bytes).to_bytes(8, "big"))
        digest.update(relative_bytes)
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")


def _canonical_compact(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ProducerError("json_duplicate_key", "strict JSON contains a duplicate object key")
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    del value
    raise ProducerError("json_nonfinite", "strict JSON contains a non-finite number")


def _load_json(path: Path, *, expected_sha256: str | None, label: str) -> tuple[dict[str, Any], str]:
    if (
        path.suffix.lower() != ".json"
        or path.is_symlink()
        or any(parent.is_symlink() for parent in path.parents)
        or not path.is_file()
    ):
        raise ProducerError("unsafe_input", f"{label} must be a regular JSON file")
    try:
        if path.stat().st_size > _MAX_JSON_BYTES:
            raise ProducerError("input_too_large", f"{label} exceeds the size limit")
        raw = path.read_bytes()
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except ProducerError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProducerError("invalid_json", f"{label} is not strict UTF-8 JSON") from error
    if not isinstance(payload, dict):
        raise ProducerError("invalid_json", f"{label} root must be an object")
    digest = _sha256_bytes(raw)
    if expected_sha256 is not None and not hmac.compare_digest(digest, _digest(expected_sha256, label)):
        raise ProducerError("checksum_mismatch", f"{label} checksum does not match")
    _validate_json_value(payload, label)
    return payload, digest


def _validate_json_value(value: Any, label: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ProducerError("json_nonfinite", f"{label} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json_value(item, label)
        return
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ProducerError("invalid_json", f"{label} contains a non-string key")
        for item in value.values():
            _validate_json_value(item, label)
        return
    raise ProducerError("invalid_json", f"{label} contains a non-JSON value")


def _expect_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise ProducerError("shape_mismatch", f"{label} has missing or unknown fields")


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProducerError("shape_mismatch", f"{label} must be an object")
    return value


def _array(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ProducerError("shape_mismatch", f"{label} must be an array")
    return value


def _text(value: Any, label: str, *, allow_empty: bool = True) -> str:
    if not isinstance(value, str) or "\x00" in value:
        raise ProducerError("shape_mismatch", f"{label} must be text without NUL")
    if not allow_empty and (not value or value.strip() != value or _CONTROL_RE.search(value)):
        raise ProducerError("shape_mismatch", f"{label} must be non-empty canonical text")
    return value


def _digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ProducerError("shape_mismatch", f"{label} must be a lowercase SHA-256")
    return value


def _integer(value: Any, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ProducerError("shape_mismatch", f"{label} must be an integer >= {minimum}")
    return value


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProducerError("shape_mismatch", f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ProducerError("json_nonfinite", f"{label} must be finite")
    return result


def _safe_relative_path(value: Any, label: str) -> str:
    text = _text(value, label, allow_empty=False)
    pure = PurePosixPath(text)
    if (
        pure.is_absolute()
        or "\\" in text
        or text != pure.as_posix()
        or any(part in {"", ".", ".."} for part in pure.parts)
    ):
        raise ProducerError("unsafe_path", f"{label} must be a normalized relative path")
    return text


def _validate_input_pack(payload: Mapping[str, Any]) -> None:
    """Validate the producer-visible subset plus every retrieval identity.

    ``run_upstream_producer.py`` performs the full ArchGen validation before
    this process starts.  The independent producer repeats all content, query,
    corpus, scope, and target-exclusion checks that can affect retrieval.
    """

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
        "input pack",
    )
    if payload["schema"] != INPUT_SCHEMA or payload["source_revision"] != SOURCE_REVISION:
        raise ProducerError("protocol_mismatch", "input pack does not use the pinned ReACC protocol")
    if payload["exporter_version"] != "archgen-reacc-input-pack-v1":
        raise ProducerError("protocol_mismatch", "input pack exporter version is unsupported")
    for key in ("config_fingerprint", "scope_protocol_fingerprint", "config_entry_sha256"):
        _digest(payload[key], key)

    dataset = _object(payload["dataset"], "dataset")
    _expect_keys(dataset, {"language", "name", "sha256", "source_revision"}, "dataset")
    if dataset["language"] != "python":
        raise ProducerError("protocol_mismatch", "ReACC producer accepts Python only")
    _text(dataset["name"], "dataset name", allow_empty=False)
    _digest(dataset["sha256"], "dataset checksum")
    _text(dataset["source_revision"], "dataset revision", allow_empty=False)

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
    target = _safe_relative_path(task["file_path"], "task target")
    if task["language"] != "python" or task["repository_dirty"] is not False:
        raise ProducerError("protocol_mismatch", "task must be a clean Python task-visible snapshot")
    for key in ("repository", "repository_revision", "task_id"):
        _text(task[key], f"task {key}", allow_empty=False)
    _digest(task["task_hash"], "task hash")
    _digest(task["view_hash"], "view hash")

    expected_chunking = {
        "chunk_size": 300,
        "id_space": "zero_based_integer_chunk_ordinal",
        "ordering": "path_then_file_chunk_index",
        "serialization": "strip_split_whitespace_join",
        "unit": "whitespace_token",
    }
    if payload["chunking"] != expected_chunking:
        raise ProducerError("protocol_mismatch", "official 300-whitespace-token chunking is required")

    chunks = _array(payload["chunks"], "chunks")
    identities: list[tuple[str, int]] = []
    for ordinal, raw in enumerate(chunks):
        row = _object(raw, "chunk")
        _expect_keys(
            row,
            {"chunk_id", "path", "index", "content", "content_sha256", "token_count"},
            "chunk",
        )
        if _integer(row["chunk_id"], "chunk ID") != ordinal:
            raise ProducerError("protocol_mismatch", "chunk IDs must be contiguous ordinals")
        path = _safe_relative_path(row["path"], "chunk path")
        index = _integer(row["index"], "chunk index")
        content = _text(row["content"], "chunk content", allow_empty=False)
        tokens = content.split()
        if content != " ".join(tokens) or not 1 <= len(tokens) <= 300:
            raise ProducerError("protocol_mismatch", "chunk is not official whitespace-normalized content")
        if _integer(row["token_count"], "chunk token count", minimum=1) != len(tokens):
            raise ProducerError("protocol_mismatch", "chunk token count does not match content")
        if _digest(row["content_sha256"], "chunk checksum") != _sha256_bytes(content.encode("utf-8")):
            raise ProducerError("checksum_mismatch", "chunk content checksum does not match")
        if path == target:
            raise ProducerError("target_leakage", "current target entered the ReACC corpus")
        identities.append((path, index))
    if identities != sorted(set(identities)):
        raise ProducerError("protocol_mismatch", "chunks must have unique stable path/index order")

    methods: list[str] = []
    for raw in _array(payload["scopes"], "scopes"):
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
        method = _text(row["method"], "scope method", allow_empty=False)
        if method not in {"reacc", "reacc_archgen"} or method in methods:
            raise ProducerError("protocol_mismatch", "scope method is duplicate or unsupported")
        methods.append(method)
        query = _text(row["query"], "scope query")
        if _digest(row["query_sha256"], "query checksum") != _sha256_bytes(query.encode("utf-8")):
            raise ProducerError("checksum_mismatch", "scope query checksum does not match")
        allowed = tuple(_safe_relative_path(path, "retrieval path") for path in _array(row["retrieval_allowed_files"], "retrieval paths"))
        if allowed != tuple(sorted(set(allowed))) or target in allowed:
            raise ProducerError("target_leakage", "retrieval paths are not sorted, unique, and target-free")
        ordinals = tuple(_integer(value, "corpus ordinal") for value in _array(row["corpus_ordinals"], "corpus ordinals"))
        if ordinals != tuple(sorted(set(ordinals))) or any(value >= len(chunks) for value in ordinals):
            raise ProducerError("protocol_mismatch", "scope corpus ordinals are invalid")
        expected_ordinals = tuple(index for index, (path, _chunk_index) in enumerate(identities) if path in allowed)
        if ordinals != expected_ordinals:
            raise ProducerError("protocol_mismatch", "scope does not exactly cover its allowed files")
        corpus_rows = [
            {
                "content_sha256": chunks[index]["content_sha256"],
                "index": chunks[index]["index"],
                "path": chunks[index]["path"],
            }
            for index in ordinals
        ]
        corpus_digest = _sha256_bytes(_canonical_compact(corpus_rows))
        if _digest(row["corpus_sha256"], "corpus checksum") != corpus_digest:
            raise ProducerError("checksum_mismatch", "scope corpus checksum does not match")
        without_hash = {key: value for key, value in row.items() if key != "scope_sha256"}
        if _digest(row["scope_sha256"], "scope checksum") != _sha256_bytes(_canonical_compact(without_hash)):
            raise ProducerError("checksum_mismatch", "scope checksum does not match")
        if method == "reacc" and row["candidate_scope"] is not None:
            raise ProducerError("protocol_mismatch", "baseline ReACC cannot contain CandidateScope")
        if method == "reacc_archgen" and not isinstance(row["candidate_scope"], dict):
            raise ProducerError("protocol_mismatch", "ReACC+ArchGen requires CandidateScope evidence")
    if methods != [name for name in ("reacc", "reacc_archgen") if name in methods]:
        raise ProducerError("protocol_mismatch", "scope order differs from the locked method order")

    audit = _object(payload["target_exclusion_audit"], "target exclusion audit")
    required_audit = {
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
    }
    _expect_keys(audit, required_audit, "target exclusion audit")
    loaded = tuple(_safe_relative_path(path, "loaded path") for path in _array(audit["loaded_paths"], "loaded paths"))
    candidates = tuple(
        _safe_relative_path(path, "candidate path")
        for path in _array(audit["candidate_paths_before_load"], "candidate paths")
    )
    if (
        _safe_relative_path(audit["target_path"], "audit target") != target
        or loaded != tuple(sorted(set(loaded)))
        or candidates != tuple(sorted(set(candidates)))
        or loaded != candidates
        or target in loaded
        or audit["current_target_chunk_count"] != 0
        or audit["current_target_in_loaded_paths"] is not False
        or audit["current_target_in_requested_paths"] is not False
        or audit["exclude_before_read"] is not True
        or audit["target_was_path_only_during_revision"] is not True
        or audit["passed"] is not True
        or audit["loaded_path_count"] != len(loaded)
        or _digest(audit["loaded_paths_sha256"], "loaded path checksum")
        != _sha256_bytes(_canonical_compact(list(loaded)))
    ):
        raise ProducerError("target_leakage", "target exclusion audit is inconsistent")


def _result_task(pack: Mapping[str, Any]) -> dict[str, Any]:
    task = _object(pack["task"], "task")
    return {
        key: task[key]
        for key in ("repository", "task_id", "repository_revision", "task_hash", "view_hash")
    }


_REQUIRED_OFFICIAL_FILES = {
    "infer.py": "c6ef81054f7a4bdce2881615efb744438401eaf9621f8d3d42113d3da585acdf",
    "process_python.py": "44a669e60a947db5fc3230c9bf8792f62a84b69e10af95985c834c854e2f52d9",
    "parser/__init__.py": "89b25442beb52d54ce12aff270ace8af3de9614f9f06710cba0454ff220da11b",
    "parser/DFG.py": "39a71a0be6d481443b13ca25709393a650b1b00c741d7187dd559a353489eb31",
    "parser/utils.py": "c1bc7f54a3eb12da89089c55238c3128dabdb9a1dba574ab32b7ab7f3cc3c580",
    "utils/get_res.py": "35598d13c9042159c16ab387bd9e750cd1cf663f94ba5f87aba480ee858e6bae",
    "utils/search_bm25.py": "c2adec3b44e40b3c7b65afc7a6889d26934ea0cb94b8d26b2acd623b6f98efaf",
    "utils/search_dense.py": "816f62b1778fb1d457317b3321f6c2198f1f219afbc3edf9aeb86e047ad4df98",
    "utils/split_codes.py": "751ef66d6879865f7ea40b6139e04d630188df89d4e54c49647e9982ae9d7485",
}

_REQUIRED_PACKAGE_DISTRIBUTIONS = {
    "beir": "beir",
    "elasticsearch": "elasticsearch",
    "faiss": "faiss-gpu",
    "numpy": "numpy",
    "torch": "torch",
    "transformers": "transformers",
    "tree_sitter": "tree-sitter",
}

_FIXED_PACKAGE_VERSIONS = {
    "beir": "1.0.1",
    "elasticsearch": "7.9.1",
}

_OFFICIAL_SPARSE_PROTOCOL = {
    "batch_size": 128,
    "candidate_depth": SPARSE_CANDIDATE_DEPTH,
    "elasticsearch_client_version": "7.9.1",
    "fields": ["title", "txt"],
    "initialize": True,
    "keys": {"body": "txt", "title": "title"},
    "language": "english",
    "maxsize": 24,
    "number_of_shards": "default",
    "query_type": "best_fields",
    "retry_on_timeout": True,
    "search_type": "dfs_query_then_fetch",
    "sleep_for_seconds": 2,
    "tie_breaker": 0.5,
    "timeout_seconds": 100,
    "beir_version": "1.0.1",
}


@dataclass(frozen=True, slots=True)
class EnvironmentLock:
    payload: Mapping[str, Any]
    artifact_sha256: str
    identity: ProducerIdentity

    @property
    def adapter(self) -> Mapping[str, Any]:
        return _object(self.payload["adapter"], "adapter lock")

    @property
    def model(self) -> Mapping[str, Any]:
        return _object(self.payload["model"], "model lock")

    @property
    def parser(self) -> Mapping[str, Any]:
        return _object(self.payload["parser"], "parser lock")

    @property
    def dense(self) -> Mapping[str, Any]:
        return _object(self.payload["dense"], "dense lock")

    @property
    def sparse(self) -> Mapping[str, Any]:
        return _object(self.payload["sparse"], "sparse lock")


def _load_environment_lock(path: Path, expected_sha256: str) -> EnvironmentLock:
    payload, digest = _load_json(
        path,
        expected_sha256=expected_sha256,
        label="ReACC producer environment lock",
    )
    _expect_keys(
        payload,
        {
            "schema",
            "status",
            "adapter",
            "python",
            "packages",
            "official_source",
            "model",
            "parser",
            "dense",
            "sparse",
        },
        "environment lock",
    )
    if payload["schema"] != ADAPTER_SCHEMA:
        raise ProducerError("environment_lock_invalid", "producer environment lock schema is unsupported")
    if payload["status"] != "reviewed":
        raise ProducerError(
            "environment_unreviewed",
            "producer environment is not independently reviewed and locked",
        )

    adapter = _object(payload["adapter"], "adapter lock")
    _expect_keys(adapter, {"version", "source_sha256"}, "adapter lock")
    if adapter["version"] != ADAPTER_VERSION:
        raise ProducerError("adapter_mismatch", "adapter version differs from the environment lock")
    _digest(adapter["source_sha256"], "adapter source checksum")

    python = _object(payload["python"], "Python lock")
    _expect_keys(python, {"implementation", "version"}, "Python lock")
    if python["implementation"] != "CPython":
        raise ProducerError("python_mismatch", "formal producer requires CPython")
    _text(python["version"], "Python version", allow_empty=False)

    package_versions: dict[str, str] = {}
    for raw in _array(payload["packages"], "package locks"):
        row = _object(raw, "package lock")
        _expect_keys(row, {"distribution", "module", "version"}, "package lock")
        distribution = _text(row["distribution"], "package distribution", allow_empty=False)
        module = _text(row["module"], "package module", allow_empty=False)
        version = _text(row["version"], "package version", allow_empty=False)
        if module in package_versions:
            raise ProducerError("environment_lock_invalid", "package lock contains a duplicate module")
        if _REQUIRED_PACKAGE_DISTRIBUTIONS.get(module) != distribution:
            raise ProducerError(
                "environment_lock_invalid",
                "package lock distribution/module mapping differs from the producer protocol",
            )
        package_versions[module] = version
    if set(package_versions) != set(_REQUIRED_PACKAGE_DISTRIBUTIONS):
        raise ProducerError("environment_lock_invalid", "package lock does not cover the exact producer stack")
    if any(package_versions[module] != version for module, version in _FIXED_PACKAGE_VERSIONS.items()):
        raise ProducerError(
            "environment_lock_invalid",
            "BEIR and Elasticsearch client versions differ from the official sparse protocol",
        )

    source = _object(payload["official_source"], "official source lock")
    _expect_keys(source, {"revision", "files"}, "official source lock")
    if source["revision"] != SOURCE_REVISION:
        raise ProducerError("source_mismatch", "official ReACC revision differs from the protocol")
    files = _object(source["files"], "official source file locks")
    if files != _REQUIRED_OFFICIAL_FILES:
        raise ProducerError("source_mismatch", "official source file locks differ from the pinned commit")

    model = _object(payload["model"], "model lock")
    _expect_keys(
        model,
        {"model_id", "revision", "weight_sha256", "tree_sha256"},
        "model lock",
    )
    if (
        model["model_id"] != MODEL_ID
        or model["revision"] != MODEL_REVISION
        or model["weight_sha256"] != MODEL_WEIGHT_SHA256
        or model["tree_sha256"] != MODEL_TREE_SHA256
    ):
        raise ProducerError("model_mismatch", "ReACC retriever identity differs from its exact protocol pin")

    parser = _object(payload["parser"], "parser lock")
    _expect_keys(parser, {"language", "library_sha256", "python_grammar_revision"}, "parser lock")
    if parser["language"] != "python":
        raise ProducerError("parser_mismatch", "official ReACC processor requires the Python grammar")
    _digest(parser["library_sha256"], "parser library checksum")
    _text(parser["python_grammar_revision"], "parser grammar revision", allow_empty=False)

    dense = _object(payload["dense"], "dense lock")
    _expect_keys(
        dense,
        {
            "backend_id",
            "backend_version",
            "batch_size",
            "block_size",
            "candidate_depth",
            "device",
            "document_representation",
            "faiss_gpu_device",
            "query_vector_ordinal",
            "seed",
            "vector_count",
        },
        "dense lock",
    )
    if (
        dense["backend_id"] != DENSE_BACKEND_ID
        or dense["block_size"] != BLOCK_SIZE
        or dense["candidate_depth"] != VECTOR_CANDIDATE_DEPTH
        or dense["vector_count"] != VECTOR_COUNT
        or dense["query_vector_ordinal"] != 0
        or dense["seed"] != 42
        or dense["document_representation"] != "official-first-eight-token-vectors-l2"
    ):
        raise ProducerError("dense_protocol_mismatch", "dense environment does not match official max-8 semantics")
    batch_size = _integer(dense["batch_size"], "dense batch size", minimum=1)
    if batch_size > 4096:
        raise ProducerError("dense_protocol_mismatch", "dense batch size exceeds the reviewed bound")
    gpu_device = _integer(dense["faiss_gpu_device"], "FAISS GPU device")
    if dense["device"] != f"cuda:{gpu_device}":
        raise ProducerError("dense_protocol_mismatch", "PyTorch and FAISS GPU devices must be identical")
    expected_dense_backend_version = (
        f"faiss-gpu-{package_versions['faiss']}+indexflatip-idmap-max8"
    )
    if dense["backend_version"] != expected_dense_backend_version:
        raise ProducerError(
            "dense_protocol_mismatch",
            "dense backend identity is not bound to the locked FAISS distribution version",
        )

    sparse = _object(payload["sparse"], "sparse lock")
    _expect_keys(
        sparse,
        {
            "backend_config_sha256",
            "backend_id",
            "backend_version",
            "endpoint",
            "index_prefix",
            "protocol",
            "server_version",
        },
        "sparse lock",
    )
    if sparse["backend_id"] != SPARSE_BACKEND_ID:
        raise ProducerError("sparse_protocol_mismatch", "sparse backend ID differs from official BEIR")
    if sparse["server_version"] != "7.9.1" or sparse["protocol"] != _OFFICIAL_SPARSE_PROTOCOL:
        raise ProducerError("sparse_protocol_mismatch", "sparse environment differs from BEIR 1.0.1 semantics")
    if sparse["endpoint"] != "127.0.0.1:9200":
        raise ProducerError("sparse_protocol_mismatch", "formal sparse service must be isolated on loopback")
    if not isinstance(sparse["index_prefix"], str) or _SAFE_INDEX_RE.fullmatch(sparse["index_prefix"]) is None:
        raise ProducerError("sparse_protocol_mismatch", "Elasticsearch index prefix is not canonical")
    sparse_config_material = {
        "endpoint": sparse["endpoint"],
        "protocol": sparse["protocol"],
        "server_version": sparse["server_version"],
    }
    expected_sparse_config_sha = _sha256_bytes(_canonical_compact(sparse_config_material))
    if _digest(sparse["backend_config_sha256"], "sparse configuration checksum") != expected_sparse_config_sha:
        raise ProducerError("sparse_protocol_mismatch", "sparse configuration checksum is not canonical")
    if sparse["backend_version"] != SPARSE_BACKEND_VERSION:
        raise ProducerError(
            "sparse_protocol_mismatch",
            "sparse backend identity differs from the canonical BEIR/client/server identity",
        )

    identity = ProducerIdentity(
        model_revision=str(model["revision"]),
        model_checksum_sha256=str(model["weight_sha256"]),
        dense_backend_version=str(dense["backend_version"]),
        sparse_backend_version=str(sparse["backend_version"]),
        sparse_backend_config_sha256=str(sparse["backend_config_sha256"]),
    )
    return EnvironmentLock(payload=payload, artifact_sha256=digest, identity=identity)


def _safe_regular_file(path: Path, *, label: str) -> Path:
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents) or not path.is_file():
        raise ProducerError("unsafe_path", f"{label} must be a regular file without symbolic links")
    return path.resolve(strict=True)


def _safe_regular_directory(path: Path, *, label: str) -> Path:
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents) or not path.is_dir():
        raise ProducerError("unsafe_path", f"{label} must be a regular directory without symbolic links")
    try:
        for child in path.rglob("*"):
            if child.is_symlink() or (not child.is_file() and not child.is_dir()):
                raise ProducerError("unsafe_path", f"{label} contains a link or special entry")
    except OSError as error:
        raise ProducerError("unsafe_path", f"{label} cannot be inspected") from error
    return path.resolve(strict=True)


def preflight_environment(
    lock: EnvironmentLock,
    *,
    checkout: Path,
    model_checkpoint: Path,
    parser_library: Path,
    check_sparse_service: bool = True,
) -> None:
    adapter_path = _safe_regular_file(Path(__file__), label="producer adapter")
    if _sha256_file(adapter_path) != lock.adapter["source_sha256"]:
        raise ProducerError("adapter_mismatch", "producer adapter source checksum differs from its lock")
    if platform.python_implementation() != "CPython" or platform.python_version() != lock.payload["python"]["version"]:
        raise ProducerError("python_mismatch", "running Python differs from the producer environment lock")

    checkout = _safe_regular_directory(checkout, label="official checkout snapshot")
    for relative, expected in _REQUIRED_OFFICIAL_FILES.items():
        source_file = _safe_regular_file(checkout / relative, label="official source file")
        if _sha256_file(source_file) != expected:
            raise ProducerError("source_mismatch", "official ReACC source file checksum differs from its pin")

    model_checkpoint = _safe_regular_directory(model_checkpoint, label="model checkpoint")
    weight = _safe_regular_file(model_checkpoint / "pytorch_model.bin", label="model weight")
    if _sha256_file(weight) != lock.model["weight_sha256"] or _sha256_tree(model_checkpoint) != lock.model["tree_sha256"]:
        raise ProducerError("model_mismatch", "ReACC model checkpoint differs from its reviewed lock")

    parser_library = _safe_regular_file(parser_library, label="tree-sitter parser library")
    if _sha256_file(parser_library) != lock.parser["library_sha256"]:
        raise ProducerError("parser_mismatch", "tree-sitter parser library differs from its reviewed lock")

    imported: dict[str, Any] = {}
    for raw in lock.payload["packages"]:
        row = _object(raw, "package lock")
        distribution = str(row["distribution"])
        module_name = str(row["module"])
        expected_version = str(row["version"])
        try:
            observed_version = importlib.metadata.version(distribution)
            imported[module_name] = importlib.import_module(module_name)
        except (ImportError, importlib.metadata.PackageNotFoundError) as error:
            raise ProducerError("dependency_missing", "a locked ReACC producer dependency is unavailable") from error
        if observed_version != expected_version:
            raise ProducerError("dependency_mismatch", "a ReACC producer dependency version differs from its lock")

    try:
        language = imported["tree_sitter"].Language(str(parser_library), "python")
        parser = imported["tree_sitter"].Parser()
        parser.set_language(language)
        tree = parser.parse(b"def locked():\n    return 1\n")
    except Exception as error:
        raise ProducerError("parser_incompatible", "locked tree-sitter library cannot parse Python") from error
    if tree.root_node.has_error:
        raise ProducerError("parser_incompatible", "locked tree-sitter parser failed its canary")

    torch = imported["torch"]
    faiss = imported["faiss"]
    gpu_device = int(lock.dense["faiss_gpu_device"])
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() <= gpu_device:
            raise ProducerError("gpu_unavailable", "reviewed ReACC CUDA device is unavailable")
        resources = faiss.StandardGpuResources()
        probe = faiss.IndexFlatIP(1)
        faiss.index_cpu_to_gpu(resources, gpu_device, probe)
    except ProducerError:
        raise
    except Exception as error:
        raise ProducerError("faiss_gpu_unavailable", "FAISS GPU IndexFlatIP preflight failed") from error

    if check_sparse_service:
        try:
            client = imported["elasticsearch"].Elasticsearch(
                [lock.sparse["endpoint"]],
                timeout=int(lock.sparse["protocol"]["timeout_seconds"]),
                retry_on_timeout=bool(lock.sparse["protocol"]["retry_on_timeout"]),
                maxsize=int(lock.sparse["protocol"]["maxsize"]),
            )
            info = client.info()
            health = client.cluster.health()
        except Exception as error:
            raise ProducerError("elasticsearch_unavailable", "locked loopback Elasticsearch is unavailable") from error
        version = info.get("version", {}).get("number") if isinstance(info, Mapping) else None
        if version != lock.sparse["server_version"]:
            raise ProducerError("elasticsearch_mismatch", "Elasticsearch server version differs from its lock")
        if not isinstance(health, Mapping) or health.get("status") not in {"yellow", "green"}:
            raise ProducerError("elasticsearch_unhealthy", "Elasticsearch cluster is not ready")


def _convert_cxg_format_to_normal(code: str) -> str:
    """Byte-for-byte port of pinned ``InferDataset`` input normalization."""

    if code.startswith("<s>"):
        code = code.lstrip("<s>")
    if code.endswith("</s>"):
        code = code.rstrip("</s>")
    code = code.replace("<EOL>", "\n")
    code = code.replace("<NUM_LIT>", "0").replace("<STR_LIT>", "").replace("<CHAR_LIT>", "")
    pattern = re.compile(r"<(STR|NUM|CHAR)_LIT:(.*?)>", re.S)
    for literal_type, value in re.findall(pattern, code):
        code = code.replace(f"<{literal_type}_LIT:{value}>", value)
    return code


def _install_ephemeral_parser_library(checkout: Path, parser_library: Path) -> None:
    """Install the locked grammar only into the bridge's clean Git archive."""

    if (checkout / ".git").exists():
        raise ProducerError(
            "mutable_checkout_forbidden",
            "formal producer must receive the archive materialized by run_upstream_producer.py",
        )
    destination = checkout / "parser" / "my-languages.so"
    if destination.exists() or destination.is_symlink():
        raise ProducerError("parser_collision", "ephemeral checkout already contains a parser library")
    try:
        with parser_library.open("rb") as source, destination.open("xb") as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)
            output.flush()
            os.fsync(output.fileno())
    except OSError as error:
        raise ProducerError("parser_install_failed", "locked parser library could not be staged") from error


class OfficialDenseEncoderImpl:
    """Pinned ReACC preprocessing plus Roberta first-eight-token vectors."""

    def __init__(self, lock: EnvironmentLock, *, checkout: Path, model_checkpoint: Path) -> None:
        self.lock = lock
        self.checkout = checkout
        self.model_checkpoint = model_checkpoint
        self.batch_size = int(lock.dense["batch_size"])
        self.device_name = str(lock.dense["device"])

        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        self.torch = torch
        random.seed(int(lock.dense["seed"]))
        importlib.import_module("numpy").random.seed(int(lock.dense["seed"]))
        torch.manual_seed(int(lock.dense["seed"]))
        torch.cuda.manual_seed_all(int(lock.dense["seed"]))

        checkout_text = str(checkout)
        sys.path.insert(0, checkout_text)
        try:
            module_path = checkout / "process_python.py"
            spec = importlib.util.spec_from_file_location("archgen_locked_reacc_process_python", module_path)
            if spec is None or spec.loader is None:
                raise ProducerError("source_import_failed", "official Python processor cannot be loaded")
            process_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(process_module)
        except ProducerError:
            raise
        except Exception as error:
            raise ProducerError("source_import_failed", "official Python processor import failed") from error
        finally:
            if sys.path and sys.path[0] == checkout_text:
                sys.path.pop(0)
        self.processor = process_module.processor("python", remove_comments=False)

        try:
            self.tokenizer = transformers.RobertaTokenizer.from_pretrained(
                str(model_checkpoint),
                local_files_only=True,
            )
            self.model = transformers.RobertaModel.from_pretrained(
                str(model_checkpoint),
                add_pooling_layer=False,
                local_files_only=True,
            )
            self.model.to(torch.device(self.device_name))
            self.model.eval()
        except Exception as error:
            raise ProducerError("model_load_failed", "locked ReACC Roberta model cannot be loaded") from error
        if int(self.model.config.hidden_size) != 768:
            raise ProducerError("model_mismatch", "ReACC retriever hidden size must be 768")

    def _token_ids(self, text: str) -> list[int]:
        code = _convert_cxg_format_to_normal(text)
        try:
            self.processor.update(code)
            api_sequence = self.processor.get_api_seq()
            processed = self.processor.untokenize(cut_ratio=0.0)
        except Exception as error:
            raise ProducerError("official_preprocessing_failed", "official ReACC preprocessing failed") from error
        tokens = (
            [self.tokenizer.cls_token]
            + self.tokenizer.tokenize(processed)
            + [self.tokenizer.sep_token]
            + self.tokenizer.tokenize(" ".join(api_sequence))
            + [self.tokenizer.sep_token]
        )
        return list(self.tokenizer.convert_tokens_to_ids(tokens[:BLOCK_SIZE]))

    def _encode(
        self,
        texts: Sequence[str],
        *,
        documents: bool,
    ) -> tuple[tuple[tuple[float, ...], ...], ...]:
        if not texts:
            return ()
        torch = self.torch
        result: list[tuple[tuple[float, ...], ...]] = []
        for start in range(0, len(texts), self.batch_size):
            rows = [torch.tensor(self._token_ids(text), dtype=torch.long) for text in texts[start : start + self.batch_size]]
            inputs = torch.nn.utils.rnn.pad_sequence(
                rows,
                batch_first=True,
                padding_value=self.tokenizer.pad_token_id,
            ).to(self.device_name)
            attention = torch.tensor(
                inputs.clone().detach() != self.tokenizer.pad_token_id,
                dtype=torch.uint8,
                device=self.device_name,
            )
            with torch.no_grad():
                outputs = self.model(inputs, attention_mask=attention)[0]
                required = VECTOR_COUNT if documents else 1
                if outputs.shape[1] < required:
                    raise ProducerError(
                        "insufficient_token_vectors",
                        "official model emitted fewer vectors than the locked max-8 protocol",
                    )
                vectors = torch.nn.functional.normalize(outputs[:, :required, :], dim=2)
                array = vectors.detach().to("cpu", dtype=torch.float32).numpy()
            for example in array:
                converted = tuple(tuple(float(value) for value in vector) for vector in example)
                if any(not math.isfinite(value) for vector in converted for value in vector):
                    raise ProducerError("dense_nonfinite", "ReACC encoder emitted a non-finite vector")
                result.append(converted)
        return tuple(result)

    def encode_documents(self, texts: Sequence[str]) -> tuple[tuple[tuple[float, ...], ...], ...]:
        return self._encode(texts, documents=True)

    def encode_queries(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        rows = self._encode(texts, documents=False)
        return tuple(row[0] for row in rows)


class OfficialFaissSearcher:
    """Run official GPU ``IndexFlatIP`` and retain observable D/I order."""

    def __init__(self, lock: EnvironmentLock) -> None:
        self.faiss = importlib.import_module("faiss")
        self.np = importlib.import_module("numpy")
        self.gpu_device = int(lock.dense["faiss_gpu_device"])

    def _gpu(self, cpu_index: Any) -> Any:
        resources = self.faiss.StandardGpuResources()
        return self.faiss.index_cpu_to_gpu(resources, self.gpu_device, cpu_index), resources

    def search(
        self,
        query: Sequence[float],
        document_vectors: Sequence[Sequence[Sequence[float]]],
    ) -> DenseSearchResult:
        if not document_vectors:
            return DenseSearchResult(scores=(), vector_hits=())
        np = self.np
        rows = np.asarray(document_vectors, dtype="float32")
        if rows.ndim != 3 or rows.shape[1] != VECTOR_COUNT or rows.shape[2] != len(query):
            raise ProducerError("dense_shape_mismatch", "dense document vectors have an unexpected shape")
        flattened = np.ascontiguousarray(rows.reshape((-1, rows.shape[2])), dtype="float32")
        query_row = np.ascontiguousarray(np.asarray([query], dtype="float32"))
        total = int(flattened.shape[0])
        top_k = min(VECTOR_CANDIDATE_DEPTH, total)

        direct_cpu = self.faiss.IndexFlatIP(int(flattened.shape[1]))
        direct_cpu.add(flattened)
        direct_gpu, direct_resources = self._gpu(direct_cpu)
        full_distances, full_ordinals = direct_gpu.search(query_row, total)
        top_distances, top_ordinals = direct_gpu.search(query_row, top_k)

        official_cpu = self.faiss.IndexIDMap(self.faiss.IndexFlatIP(int(flattened.shape[1])))
        chunk_ids = np.repeat(np.arange(len(document_vectors), dtype="int64"), VECTOR_COUNT)
        official_cpu.add_with_ids(flattened, chunk_ids)
        official_gpu, official_resources = self._gpu(official_cpu)
        official_distances, official_ids = official_gpu.search(query_row, top_k)

        mapped_direct_ids = np.floor_divide(top_ordinals[0], VECTOR_COUNT)
        if not np.array_equal(mapped_direct_ids, official_ids[0]) or not np.array_equal(
            top_distances[0], official_distances[0]
        ):
            raise ProducerError("faiss_semantics_mismatch", "FAISS IDMap order differs from flat vector order")

        scores_flat = np.empty(total, dtype="float32")
        scores_flat[full_ordinals[0]] = full_distances[0]
        if not np.array_equal(scores_flat[top_ordinals[0]], top_distances[0]):
            raise ProducerError("faiss_semantics_mismatch", "FAISS full scores differ from top-100 observations")
        if not np.isfinite(scores_flat).all() or not np.isfinite(official_distances[0]).all():
            raise ProducerError("dense_nonfinite", "FAISS emitted a non-finite score")
        score_rows = tuple(
            tuple(float(value) for value in row)
            for row in scores_flat.reshape((len(document_vectors), VECTOR_COUNT))
        )
        hits = tuple(
            (int(chunk_id), float(score))
            for chunk_id, score in zip(official_ids[0], official_distances[0], strict=True)
        )
        # Keep both resources alive through all searches and conversions.
        del direct_resources, official_resources
        return DenseSearchResult(scores=score_rows, vector_hits=hits)


class OfficialBeirSparseSearcher:
    """Official BEIR 1.0.1 Elasticsearch BM25 with isolated task indices."""

    def __init__(self, lock: EnvironmentLock, *, input_pack_sha256: str) -> None:
        self.lock = lock
        self.input_pack_sha256 = input_pack_sha256

    def search(
        self,
        *,
        scope_index: int,
        corpus: Mapping[int, str],
        query: str,
        candidate_depth: int,
    ) -> tuple[tuple[int, float], ...]:
        if candidate_depth != SPARSE_CANDIDATE_DEPTH:
            raise ProducerError("sparse_protocol_mismatch", "sparse candidate depth differs from official ReACC")
        if not corpus:
            return ()
        module = importlib.import_module("beir.retrieval.search.lexical")
        prefix = str(self.lock.sparse["index_prefix"])
        index_name = f"{prefix}-{self.input_pack_sha256[:20]}-{scope_index}"
        if _SAFE_INDEX_RE.fullmatch(index_name) is None:
            raise ProducerError("sparse_protocol_mismatch", "derived Elasticsearch index name is invalid")
        protocol = self.lock.sparse["protocol"]
        model: Any | None = None
        try:
            model = module.BM25Search(
                index_name=index_name,
                hostname=str(self.lock.sparse["endpoint"]),
                keys=dict(protocol["keys"]),
                language=str(protocol["language"]),
                batch_size=int(protocol["batch_size"]),
                timeout=int(protocol["timeout_seconds"]),
                retry_on_timeout=bool(protocol["retry_on_timeout"]),
                maxsize=int(protocol["maxsize"]),
                number_of_shards=protocol["number_of_shards"],
                initialize=True,
                sleep_for=int(protocol["sleep_for_seconds"]),
            )
            documents = {
                str(chunk_id): {"title": "", "text": content}
                for chunk_id, content in corpus.items()
            }
            query_id = "archgen-query"
            raw = model.search(documents, {query_id: query}, candidate_depth)
            results = raw.get(query_id)
            if not isinstance(results, Mapping):
                raise ProducerError("sparse_response_invalid", "BEIR returned no exact query result")
            returned: list[tuple[int, float]] = []
            for raw_id, raw_score in list(results.items())[:candidate_depth]:
                try:
                    chunk_id = int(raw_id)
                except (TypeError, ValueError) as error:
                    raise ProducerError("sparse_response_invalid", "BEIR returned a non-integer document ID") from error
                if str(chunk_id) != str(raw_id) or chunk_id not in corpus:
                    raise ProducerError("sparse_response_invalid", "BEIR returned an out-of-scope document ID")
                returned.append((chunk_id, _finite(raw_score, "BM25 score")))
            if not returned:
                raise ProducerError("sparse_response_invalid", "BEIR returned an empty result for a non-empty corpus")
            if any(
                right[1] > left[1]
                for left, right in zip(returned, returned[1:], strict=False)
            ):
                raise ProducerError("sparse_response_invalid", "BEIR results are not in descending score order")
            return tuple(returned)
        except ProducerError:
            raise
        except Exception as error:
            raise ProducerError("sparse_execution_failed", "official BEIR/Elasticsearch retrieval failed") from error
        finally:
            if model is not None:
                try:
                    model.es.delete_index()
                    if model.es.es.indices.exists(index=index_name):
                        raise ProducerError("sparse_cleanup_failed", "Elasticsearch task index was not deleted")
                except ProducerError:
                    raise
                except Exception as error:
                    raise ProducerError("sparse_cleanup_failed", "Elasticsearch task index cleanup failed") from error


def build_official_results(
    pack: Mapping[str, Any],
    *,
    input_pack_sha256: str,
    identity: ProducerIdentity,
    dense_encoder: DenseEncoder,
    dense_searcher: DenseSearcher,
    sparse_searcher: SparseSearcher,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the two formal result payloads from injected official engines."""

    _validate_input_pack(pack)
    pack_digest = _digest(input_pack_sha256, "input pack checksum")
    chunks = tuple(_object(row, "chunk") for row in _array(pack["chunks"], "chunks"))
    scopes = tuple(_object(row, "scope") for row in _array(pack["scopes"], "scopes"))
    document_vectors = dense_encoder.encode_documents([str(row["content"]) for row in chunks])
    query_vectors = dense_encoder.encode_queries([str(row["query"]) for row in scopes])
    if len(document_vectors) != len(chunks) or len(query_vectors) != len(scopes):
        raise ProducerError("dense_shape_mismatch", "encoder result count differs from the input pack")
    for row in document_vectors:
        if len(row) != VECTOR_COUNT:
            raise ProducerError("dense_shape_mismatch", "document does not have exactly eight vectors")

    dense_queries: list[dict[str, Any]] = []
    sparse_queries: list[dict[str, Any]] = []
    for scope_index, (scope, query_vector) in enumerate(zip(scopes, query_vectors, strict=True)):
        corpus_ids = tuple(int(value) for value in scope["corpus_ordinals"])
        scoped_vectors = tuple(document_vectors[chunk_id] for chunk_id in corpus_ids)
        dense = dense_searcher.search(query_vector, scoped_vectors)
        if len(dense.scores) != len(corpus_ids):
            raise ProducerError("dense_shape_mismatch", "dense scores do not cover the exact scoped corpus")
        dense_score_rows: list[dict[str, Any]] = []
        for chunk_id, scores in zip(corpus_ids, dense.scores, strict=True):
            if len(scores) != VECTOR_COUNT or any(not math.isfinite(float(value)) for value in scores):
                raise ProducerError("dense_shape_mismatch", "dense score row is not eight finite values")
            dense_score_rows.append(
                {"chunk_id": chunk_id, "vector_scores": [float(value) for value in scores]}
            )
        expected_hit_count = min(VECTOR_CANDIDATE_DEPTH, len(corpus_ids) * VECTOR_COUNT)
        if len(dense.vector_hits) != expected_hit_count:
            raise ProducerError("dense_shape_mismatch", "FAISS did not return the complete observable top-100")
        dense_hits: list[dict[str, Any]] = []
        previous_dense: float | None = None
        for rank, (local_chunk_id, raw_score) in enumerate(dense.vector_hits, start=1):
            if not 0 <= local_chunk_id < len(corpus_ids):
                raise ProducerError("dense_shape_mismatch", "FAISS hit is outside the exact scoped corpus")
            score = _finite(raw_score, "FAISS score")
            if previous_dense is not None and score > previous_dense:
                raise ProducerError("dense_shape_mismatch", "FAISS hits are not in descending order")
            previous_dense = score
            dense_hits.append({"rank": rank, "chunk_id": corpus_ids[local_chunk_id], "score": score})
        dense_queries.append(
            {
                "method": scope["method"],
                "scope_sha256": scope["scope_sha256"],
                "query_sha256": scope["query_sha256"],
                "corpus_sha256": scope["corpus_sha256"],
                "corpus_chunk_ids": list(corpus_ids),
                "vector_candidate_depth": VECTOR_CANDIDATE_DEPTH,
                "actual_vector_hit_count": len(dense_hits),
                "scores": dense_score_rows,
                "vector_hits": dense_hits,
            }
        )

        sparse_corpus = {chunk_id: str(chunks[chunk_id]["content"]) for chunk_id in corpus_ids}
        sparse = sparse_searcher.search(
            scope_index=scope_index,
            corpus=sparse_corpus,
            query=str(scope["query"]),
            candidate_depth=SPARSE_CANDIDATE_DEPTH,
        )
        if len(sparse) > min(SPARSE_CANDIDATE_DEPTH, len(corpus_ids)):
            raise ProducerError("sparse_response_invalid", "sparse result exceeds its exact corpus/depth")
        seen: set[int] = set()
        previous_sparse: float | None = None
        returned: list[dict[str, Any]] = []
        for rank, (chunk_id, raw_score) in enumerate(sparse, start=1):
            if chunk_id not in sparse_corpus or chunk_id in seen:
                raise ProducerError("sparse_response_invalid", "sparse result is duplicate or out of scope")
            seen.add(chunk_id)
            score = _finite(raw_score, "BM25 score")
            if previous_sparse is not None and score > previous_sparse:
                raise ProducerError("sparse_response_invalid", "sparse result is not in descending order")
            previous_sparse = score
            returned.append({"rank": rank, "chunk_id": chunk_id, "score": score})
        if corpus_ids and not returned:
            raise ProducerError("sparse_response_invalid", "sparse result is empty for a non-empty corpus")
        sparse_queries.append(
            {
                "method": scope["method"],
                "scope_sha256": scope["scope_sha256"],
                "query_sha256": scope["query_sha256"],
                "corpus_sha256": scope["corpus_sha256"],
                "corpus_chunk_ids": list(corpus_ids),
                "candidate_depth": SPARSE_CANDIDATE_DEPTH,
                "actual_returned_count": len(returned),
                "returned": returned,
            }
        )

    task = _result_task(pack)
    dense_payload = {
        "schema": DENSE_SCHEMA,
        "source_revision": SOURCE_REVISION,
        "input_pack_sha256": pack_digest,
        "task": task,
        "backend_id": DENSE_BACKEND_ID,
        "backend_version": identity.dense_backend_version,
        "model_id": MODEL_ID,
        "model_revision": identity.model_revision,
        "model_checksum_sha256": identity.model_checksum_sha256,
        "vector_count": VECTOR_COUNT,
        "queries": dense_queries,
    }
    sparse_payload = {
        "schema": SPARSE_SCHEMA,
        "source_revision": SOURCE_REVISION,
        "input_pack_sha256": pack_digest,
        "task": task,
        "backend_id": SPARSE_BACKEND_ID,
        "backend_version": identity.sparse_backend_version,
        "backend_config_sha256": identity.sparse_backend_config_sha256,
        "queries": sparse_queries,
    }
    _validate_json_value(dense_payload, "dense result")
    _validate_json_value(sparse_payload, "sparse result")
    return dense_payload, sparse_payload


def _publish_pair(
    dense_path: Path,
    dense_payload: Mapping[str, Any],
    sparse_path: Path,
    sparse_payload: Mapping[str, Any],
) -> None:
    destinations = (dense_path, sparse_path)
    if dense_path == sparse_path:
        raise ProducerError("output_collision", "dense and sparse output paths must differ")
    for path in destinations:
        if (
            path.suffix.lower() != ".json"
            or path.exists()
            or path.is_symlink()
            or any(parent.is_symlink() for parent in path.parents)
        ):
            raise ProducerError("unsafe_output", "producer outputs must be new regular JSON paths")
        path.parent.mkdir(parents=True, exist_ok=True)
    raw_by_path = {
        dense_path: _canonical_bytes(dense_payload),
        sparse_path: _canonical_bytes(sparse_payload),
    }
    temporary: dict[Path, Path] = {}
    published: list[Path] = []
    try:
        for destination, raw in raw_by_path.items():
            stage = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
            with stage.open("xb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            temporary[destination] = stage
        for destination in destinations:
            os.link(temporary[destination], destination)
            published.append(destination)
    except (FileExistsError, OSError) as error:
        for path in reversed(published):
            path.unlink(missing_ok=True)
        raise ProducerError("output_publication_failed", "producer result pair could not be published") from error
    finally:
        for path in temporary.values():
            path.unlink(missing_ok=True)


def _common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--environment-lock", required=True, type=Path)
    parser.add_argument("--environment-lock-sha256", required=True)
    parser.add_argument("--model-checkpoint", required=True, type=Path)
    parser.add_argument("--parser-library", required=True, type=Path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight = subparsers.add_parser("preflight", help="verify the reviewed producer runtime and local ES")
    _common_arguments(preflight)
    produce = subparsers.add_parser("produce", help="produce one strict dense/sparse JSON pair")
    _common_arguments(produce)
    produce.add_argument("--input", required=True, type=Path)
    produce.add_argument("--input-sha256", required=True)
    produce.add_argument("--dense-output", required=True, type=Path)
    produce.add_argument("--sparse-output", required=True, type=Path)
    produce.add_argument("--model-revision", required=True)
    produce.add_argument("--model-checksum-sha256", required=True)
    produce.add_argument("--dense-backend-version", required=True)
    produce.add_argument("--sparse-backend-version", required=True)
    produce.add_argument("--sparse-backend-config-sha256", required=True)
    return parser


def _assert_cli_identity(args: argparse.Namespace, identity: ProducerIdentity) -> None:
    observed = ProducerIdentity(
        model_revision=args.model_revision,
        model_checksum_sha256=_digest(args.model_checksum_sha256, "model checksum"),
        dense_backend_version=args.dense_backend_version,
        sparse_backend_version=args.sparse_backend_version,
        sparse_backend_config_sha256=_digest(
            args.sparse_backend_config_sha256,
            "sparse configuration checksum",
        ),
    )
    if observed != identity:
        raise ProducerError("identity_mismatch", "command identities differ from the reviewed environment lock")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        lock = _load_environment_lock(args.environment_lock, args.environment_lock_sha256)
        preflight_environment(
            lock,
            checkout=args.checkout,
            model_checkpoint=args.model_checkpoint,
            parser_library=args.parser_library,
        )
        if args.command == "preflight":
            print(json.dumps({"status": "ready", "environment_lock_sha256": lock.artifact_sha256}, sort_keys=True))
            return 0
        _assert_cli_identity(args, lock.identity)
        pack, input_sha = _load_json(args.input, expected_sha256=args.input_sha256, label="ReACC input pack")
        _validate_input_pack(pack)
        checkout = _safe_regular_directory(args.checkout, label="official checkout snapshot")
        parser_library = _safe_regular_file(args.parser_library, label="tree-sitter parser library")
        _install_ephemeral_parser_library(checkout, parser_library)
        encoder = OfficialDenseEncoderImpl(lock, checkout=checkout, model_checkpoint=args.model_checkpoint)
        dense_searcher = OfficialFaissSearcher(lock)
        sparse_searcher = OfficialBeirSparseSearcher(lock, input_pack_sha256=input_sha)
        dense, sparse = build_official_results(
            pack,
            input_pack_sha256=input_sha,
            identity=lock.identity,
            dense_encoder=encoder,
            dense_searcher=dense_searcher,
            sparse_searcher=sparse_searcher,
        )
        _publish_pair(args.dense_output, dense, args.sparse_output, sparse)
        print(
            json.dumps(
                {
                    "dense_sha256": _sha256_file(args.dense_output),
                    "sparse_sha256": _sha256_file(args.sparse_output),
                    "status": "complete",
                },
                sort_keys=True,
            )
        )
        return 0
    except ProducerError as error:
        print(json.dumps({"error_code": error.code, "status": "invalid"}, sort_keys=True), file=sys.stderr)
        return 2
    except Exception:
        print(json.dumps({"error_code": "internal_failure", "status": "invalid"}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
