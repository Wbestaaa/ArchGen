"""Sealed, network-free replay artifacts for InferCom draft generation.

InferCom uses a generated draft as retrieval input.  Reusing a draft is only
scientifically sound when the exact task view, prompt, generation contract,
provider response, and original request provenance are immutable.  This
module implements that boundary without importing provider SDKs or reading
environment files.

The artifact intentionally stores only the post-processed draft.  The digest
of the original provider response is retained as provenance, while the draft
has its own independently verified digest.  Loading always requires an
out-of-band whole-file SHA-256, so editing either value invalidates the seal.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, NoReturn

INFERCOM_DRAFT_REPLAY_SCHEMA = "archgen.infercom.draft-replay/v1"
INFERCOM_SOURCE_REVISION = "423e8c63ce16ca7122f27bc8a03659b4ccfa268d"

_MAX_ARTIFACT_BYTES = 32 * 1024 * 1024
_MAX_JSON_DEPTH = 32
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_FORBIDDEN_METADATA_KEYS = frozenset(
    {"answer", "completion", "ground_truth", "groundtruth", "label", "right_context", "suffix"}
)


class InferComDraftReplayError(ValueError):
    """Raised when a sealed draft cannot be trusted or replayed exactly."""


@dataclass(frozen=True, slots=True)
class InferComDraftTiming:
    """Original provider-call measurements (not simulated during replay)."""

    wall_seconds: float
    network_seconds: float
    retry_count: int
    cache_hit: bool
    network: bool


@dataclass(frozen=True, slots=True)
class InferComDraftSource:
    """Exact run and request-ledger record from which a draft was exported."""

    run_id: str
    run_manifest_path: str
    run_manifest_sha256: str
    request_ledger_path: str
    request_ledger_sha256: str
    request_ledger_record_index: int
    request_ledger_record_sha256: str


@dataclass(frozen=True, slots=True)
class InferComDraftEntry:
    """One unambiguous task-view/prompt draft identity."""

    task_id: str
    repository: str
    repository_revision: str
    task_hash: str
    view_hash: str
    draft_prompt_sha256: str
    postprocessed_draft: str
    postprocessed_draft_sha256: str
    provider_id: str
    model_id: str
    generation_parameters: Mapping[str, Any]
    request_fingerprint: str
    response_sha256: str
    timing: InferComDraftTiming
    source: InferComDraftSource

    @property
    def identity(self) -> tuple[str, str, str, str, str, str]:
        """Return the fields that must select exactly one replay result."""

        return (
            self.repository,
            self.task_id,
            self.repository_revision,
            self.task_hash,
            self.view_hash,
            self.draft_prompt_sha256,
        )


@dataclass(frozen=True, slots=True)
class InferComDraftReplayArtifact:
    """Validated sealed collection of task-scoped InferCom drafts."""

    artifact_sha256: str
    entries: tuple[InferComDraftEntry, ...]
    _entries_by_identity: Mapping[tuple[str, str, str, str, str, str], InferComDraftEntry]

    def entry(
        self,
        *,
        task_id: str,
        repository: str,
        repository_revision: str,
        task_hash: str,
        view_hash: str,
        draft_prompt_sha256: str,
        expected_provider_id: str,
        expected_model_id: str,
        expected_generation_parameters: Mapping[str, Any],
    ) -> InferComDraftEntry:
        """Look up one exact draft and verify its generation contract.

        There are deliberately no fallback rules (for example, by task ID
        alone).  A changed repository, task overlay, prompt, provider, model,
        or parameter value is a cache miss and therefore an error.
        """

        identity = (
            _repository(repository),
            _canonical_string(task_id, "expected task_id"),
            _canonical_string(repository_revision, "expected repository_revision"),
            _sha256(task_hash, "expected task_hash"),
            _sha256(view_hash, "expected view_hash"),
            _sha256(draft_prompt_sha256, "expected draft_prompt_sha256"),
        )
        try:
            result = self._entries_by_identity[identity]
        except KeyError as error:
            raise InferComDraftReplayError("draft replay artifact has no exact task/view/prompt entry") from error
        if result.provider_id != _canonical_string(expected_provider_id, "expected provider_id"):
            raise InferComDraftReplayError("draft replay provider does not match the expected contract")
        if result.model_id != _canonical_string(expected_model_id, "expected model_id"):
            raise InferComDraftReplayError("draft replay model does not match the expected contract")
        expected_parameters = _generation_parameters(
            expected_generation_parameters,
            "expected generation_parameters",
        )
        if not _json_equal(result.generation_parameters, expected_parameters):
            raise InferComDraftReplayError("draft replay parameters do not match the expected contract")
        return result


class InferComDraftReplayGenerator:
    """A :class:`CodeGenerator`-compatible adapter with no network capability.

    Construction binds the adapter to one exact artifact entry.  ``generate``
    then verifies both the prompt bytes and task metadata before returning the
    sealed post-processed draft.  It never sleeps to emulate the original
    latency and never opens a provider client.
    """

    model_id: str

    def __init__(
        self,
        artifact: InferComDraftReplayArtifact,
        *,
        task_id: str,
        repository: str,
        repository_revision: str,
        task_hash: str,
        view_hash: str,
        draft_prompt_sha256: str,
        expected_provider_id: str,
        expected_model_id: str,
        expected_generation_parameters: Mapping[str, Any],
    ) -> None:
        self._entry = artifact.entry(
            task_id=task_id,
            repository=repository,
            repository_revision=repository_revision,
            task_hash=task_hash,
            view_hash=view_hash,
            draft_prompt_sha256=draft_prompt_sha256,
            expected_provider_id=expected_provider_id,
            expected_model_id=expected_model_id,
            expected_generation_parameters=expected_generation_parameters,
        )
        self.artifact_sha256 = artifact.artifact_sha256
        self.model_id = self._entry.model_id
        self._diagnostics: dict[str, Any] | None = None

    @property
    def entry_identity(self) -> tuple[str, str, str, str, str, str]:
        return self._entry.identity

    def generate(self, prompt: str, *, request_metadata: Mapping[str, Any] | None = None) -> str:
        if not isinstance(prompt, str):
            raise InferComDraftReplayError("draft replay prompt must be text")
        _plain_text(prompt, "draft replay prompt")
        actual_prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if not hmac.compare_digest(actual_prompt_sha256, self._entry.draft_prompt_sha256):
            raise InferComDraftReplayError("draft replay prompt SHA-256 does not match")
        if not isinstance(request_metadata, Mapping):
            raise InferComDraftReplayError("draft replay requires task request metadata")
        metadata = dict(request_metadata)
        forbidden = _FORBIDDEN_METADATA_KEYS.intersection(str(key).lower() for key in metadata)
        if forbidden:
            raise InferComDraftReplayError("draft replay metadata contains evaluator-only fields")
        if metadata.get("task_id") != self._entry.task_id:
            raise InferComDraftReplayError("draft replay request task_id does not match")
        if metadata.get("stage") != "draft":
            raise InferComDraftReplayError("draft replay request stage must be 'draft'")
        optional_identity = {
            "repository": self._entry.repository,
            "repository_revision": self._entry.repository_revision,
            "task_hash": self._entry.task_hash,
            "view_hash": self._entry.view_hash,
        }
        for key, expected in optional_identity.items():
            if key in metadata and metadata[key] != expected:
                raise InferComDraftReplayError(f"draft replay request {key} does not match")
        if "method" in metadata and metadata["method"] not in {"InferCom", "InferCom+ArchGen"}:
            raise InferComDraftReplayError("draft replay request method is not InferCom")

        original = self._entry.timing
        self._diagnostics = {
            "cache_hit": True,
            "network": False,
            "retry_count": 0,
            "replay": True,
            "artifact_sha256": self.artifact_sha256,
            "request_fingerprint": self._entry.request_fingerprint,
            "original": {
                "wall_seconds": original.wall_seconds,
                "network_seconds": original.network_seconds,
                "retry_count": original.retry_count,
                "cache_hit": original.cache_hit,
                "network": original.network,
            },
        }
        return self._entry.postprocessed_draft

    def consume_diagnostics(self) -> dict[str, Any]:
        result = dict(self._diagnostics or {})
        self._diagnostics = None
        return result


def load_infercom_draft_replay_artifact(
    path: str | Path,
    *,
    expected_artifact_sha256: str,
) -> InferComDraftReplayArtifact:
    """Load strict UTF-8 JSON after verifying its out-of-band file seal."""

    expected_sha256 = _sha256(expected_artifact_sha256, "expected artifact SHA-256")
    payload, actual_sha256 = _load_json_object(path)
    if not hmac.compare_digest(actual_sha256, expected_sha256):
        raise InferComDraftReplayError("draft replay artifact SHA-256 does not match its seal")
    _expect_keys(payload, {"schema", "source_revision", "entries"}, "draft replay artifact")
    _expect_literal(payload["schema"], INFERCOM_DRAFT_REPLAY_SCHEMA, "draft replay schema")
    _expect_literal(payload["source_revision"], INFERCOM_SOURCE_REVISION, "InferCom source revision")
    raw_entries = _array(payload["entries"], "entries")
    if not raw_entries:
        raise InferComDraftReplayError("draft replay artifact must contain at least one entry")

    entries: list[InferComDraftEntry] = []
    identities: set[tuple[str, str, str, str, str, str]] = set()
    for index, raw_entry in enumerate(raw_entries):
        entry = _parse_entry(_object(raw_entry, f"entries[{index}]"), index)
        if entry.identity in identities:
            raise InferComDraftReplayError("draft replay artifact contains a duplicate task identity")
        identities.add(entry.identity)
        entries.append(entry)
    canonical = sorted(entries, key=lambda entry: entry.identity)
    if entries != canonical:
        raise InferComDraftReplayError("draft replay entries must use canonical identity order")
    return InferComDraftReplayArtifact(
        artifact_sha256=actual_sha256,
        entries=tuple(entries),
        _entries_by_identity=MappingProxyType({entry.identity: entry for entry in entries}),
    )


def draft_prompt_sha256(prompt: str) -> str:
    """Return the exact UTF-8 prompt digest used by the replay protocol."""

    if not isinstance(prompt, str):
        raise TypeError("prompt must be text")
    _plain_text(prompt, "prompt")
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _parse_entry(payload: Mapping[str, Any], index: int) -> InferComDraftEntry:
    label = f"entries[{index}]"
    _expect_keys(
        payload,
        {
            "task_id",
            "repository",
            "repository_revision",
            "task_hash",
            "view_hash",
            "draft_prompt_sha256",
            "postprocessed_draft",
            "postprocessed_draft_sha256",
            "provider_id",
            "model_id",
            "generation_parameters",
            "request_fingerprint",
            "response_sha256",
            "timing",
            "source",
        },
        label,
    )
    draft = _plain_text(payload["postprocessed_draft"], f"{label}.postprocessed_draft")
    draft_digest = _sha256(payload["postprocessed_draft_sha256"], f"{label}.postprocessed_draft_sha256")
    actual_draft_digest = hashlib.sha256(draft.encode("utf-8")).hexdigest()
    if not hmac.compare_digest(draft_digest, actual_draft_digest):
        raise InferComDraftReplayError("post-processed draft SHA-256 does not match its content")
    return InferComDraftEntry(
        task_id=_canonical_string(payload["task_id"], f"{label}.task_id"),
        repository=_repository(payload["repository"]),
        repository_revision=_canonical_string(
            payload["repository_revision"],
            f"{label}.repository_revision",
        ),
        task_hash=_sha256(payload["task_hash"], f"{label}.task_hash"),
        view_hash=_sha256(payload["view_hash"], f"{label}.view_hash"),
        draft_prompt_sha256=_sha256(payload["draft_prompt_sha256"], f"{label}.draft_prompt_sha256"),
        postprocessed_draft=draft,
        postprocessed_draft_sha256=draft_digest,
        provider_id=_canonical_string(payload["provider_id"], f"{label}.provider_id"),
        model_id=_canonical_string(payload["model_id"], f"{label}.model_id"),
        generation_parameters=_generation_parameters(
            payload["generation_parameters"],
            f"{label}.generation_parameters",
        ),
        request_fingerprint=_sha256(payload["request_fingerprint"], f"{label}.request_fingerprint"),
        response_sha256=_sha256(payload["response_sha256"], f"{label}.response_sha256"),
        timing=_parse_timing(_object(payload["timing"], f"{label}.timing"), label),
        source=_parse_source(_object(payload["source"], f"{label}.source"), label),
    )


def _parse_timing(payload: Mapping[str, Any], parent_label: str) -> InferComDraftTiming:
    label = f"{parent_label}.timing"
    _expect_keys(
        payload,
        {"wall_seconds", "network_seconds", "retry_count", "cache_hit", "network"},
        label,
    )
    wall = _nonnegative_number(payload["wall_seconds"], f"{label}.wall_seconds")
    network_seconds = _nonnegative_number(payload["network_seconds"], f"{label}.network_seconds")
    retry_count = _nonnegative_integer(payload["retry_count"], f"{label}.retry_count")
    cache_hit = _boolean(payload["cache_hit"], f"{label}.cache_hit")
    network = _boolean(payload["network"], f"{label}.network")
    if network_seconds > wall:
        raise InferComDraftReplayError("draft network time cannot exceed wall time")
    if cache_hit == network:
        raise InferComDraftReplayError("original draft must identify exactly one of cache or network")
    if cache_hit and (network_seconds != 0 or retry_count != 0):
        raise InferComDraftReplayError("cached draft timing cannot contain network time or retries")
    return InferComDraftTiming(
        wall_seconds=wall,
        network_seconds=network_seconds,
        retry_count=retry_count,
        cache_hit=cache_hit,
        network=network,
    )


def _parse_source(payload: Mapping[str, Any], parent_label: str) -> InferComDraftSource:
    label = f"{parent_label}.source"
    _expect_keys(
        payload,
        {
            "run_id",
            "run_manifest_path",
            "run_manifest_sha256",
            "request_ledger_path",
            "request_ledger_sha256",
            "request_ledger_record_index",
            "request_ledger_record_sha256",
        },
        label,
    )
    return InferComDraftSource(
        run_id=_canonical_string(payload["run_id"], f"{label}.run_id"),
        run_manifest_path=_relative_path(payload["run_manifest_path"], f"{label}.run_manifest_path", ".json"),
        run_manifest_sha256=_sha256(payload["run_manifest_sha256"], f"{label}.run_manifest_sha256"),
        request_ledger_path=_relative_path(
            payload["request_ledger_path"],
            f"{label}.request_ledger_path",
            ".jsonl",
        ),
        request_ledger_sha256=_sha256(payload["request_ledger_sha256"], f"{label}.request_ledger_sha256"),
        request_ledger_record_index=_nonnegative_integer(
            payload["request_ledger_record_index"],
            f"{label}.request_ledger_record_index",
        ),
        request_ledger_record_sha256=_sha256(
            payload["request_ledger_record_sha256"],
            f"{label}.request_ledger_record_sha256",
        ),
    )


def _load_json_object(path: str | Path) -> tuple[dict[str, Any], str]:
    artifact = Path(path)
    if any(part == ".env" or part.startswith(".env.") for part in artifact.parts):
        raise InferComDraftReplayError("environment files cannot be draft replay artifacts")
    if artifact.suffix.lower() != ".json":
        raise InferComDraftReplayError("draft replay artifacts must use the .json suffix")
    if artifact.is_symlink() or any(parent.is_symlink() for parent in artifact.parents):
        raise InferComDraftReplayError("draft replay artifacts cannot use symbolic links")

    descriptor = -1
    try:
        descriptor = os.open(artifact, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        file_stat = os.fstat(descriptor)
        if not stat.S_ISREG(file_stat.st_mode):
            raise InferComDraftReplayError("draft replay artifact is not a regular file")
        if file_stat.st_size > _MAX_ARTIFACT_BYTES:
            raise InferComDraftReplayError("draft replay artifact exceeds the permitted size")
        chunks: list[bytes] = []
        remaining = _MAX_ARTIFACT_BYTES + 1
        while remaining:
            chunk = os.read(descriptor, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        if len(raw) > _MAX_ARTIFACT_BYTES:
            raise InferComDraftReplayError("draft replay artifact exceeds the permitted size")
    except InferComDraftReplayError:
        raise
    except OSError as error:
        raise InferComDraftReplayError("draft replay artifact is not a readable regular file") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)

    try:
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except InferComDraftReplayError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise InferComDraftReplayError("draft replay artifact is not strict UTF-8 JSON") from error
    if not isinstance(payload, dict):
        raise InferComDraftReplayError("draft replay artifact root must be a JSON object")
    _validate_json_value(payload, "artifact", depth=0)
    return payload, hashlib.sha256(raw).hexdigest()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise InferComDraftReplayError("draft replay artifact contains a duplicate JSON object key")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> NoReturn:
    del value
    raise InferComDraftReplayError("draft replay artifact contains a non-finite JSON number")


def _validate_json_value(value: Any, label: str, *, depth: int) -> None:
    if depth > _MAX_JSON_DEPTH:
        raise InferComDraftReplayError("draft replay artifact exceeds the JSON nesting limit")
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InferComDraftReplayError(f"{label} contains a non-finite JSON number")
        return
    if isinstance(value, str):
        _plain_text(value, label)
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{label}[{index}]", depth=depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _canonical_string(key, f"{label} object key")
            _validate_json_value(item, f"{label}.{key}", depth=depth + 1)
        return
    raise InferComDraftReplayError(f"{label} contains a non-JSON value")


def _generation_parameters(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise InferComDraftReplayError(f"{label} must be a JSON object")
    result: dict[str, Any] = {}
    for raw_key, raw_value in value.items():
        key = _canonical_string(raw_key, f"{label} key")
        if key in result:
            raise InferComDraftReplayError(f"{label} contains a duplicate key")
        result[key] = _freeze_json(raw_value, f"{label}.{key}", depth=1)
    return MappingProxyType(result)


def _freeze_json(value: Any, label: str, *, depth: int) -> Any:
    _validate_json_value(value, label, depth=depth)
    if isinstance(value, list) or isinstance(value, tuple):
        return tuple(_freeze_json(item, f"{label}[]", depth=depth + 1) for item in value)
    if isinstance(value, Mapping):
        return MappingProxyType(
            {
                _canonical_string(key, f"{label} key"): _freeze_json(item, f"{label}.{key}", depth=depth + 1)
                for key, item in value.items()
            }
        )
    return value


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _json_equal(left: Any, right: Any) -> bool:
    return json.dumps(_thaw_json(left), ensure_ascii=False, sort_keys=True, separators=(",", ":")) == json.dumps(
        _thaw_json(right),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _expect_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise InferComDraftReplayError(f"{label} has missing or unknown fields")


def _expect_literal(value: Any, expected: str, label: str) -> None:
    if type(value) is not str or value != expected:
        raise InferComDraftReplayError(f"{label} does not match the locked identity")


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise InferComDraftReplayError(f"{label} must be a JSON object")
    return value


def _array(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise InferComDraftReplayError(f"{label} must be a JSON array")
    return value


def _plain_text(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise InferComDraftReplayError(f"{label} must be text")
    if "\x00" in value or any(0xD800 <= ord(character) <= 0xDFFF for character in value):
        raise InferComDraftReplayError(f"{label} contains invalid Unicode text")
    return value


def _canonical_string(value: Any, label: str) -> str:
    result = _plain_text(value, label)
    if not result or result != result.strip() or _CONTROL_RE.search(result):
        raise InferComDraftReplayError(f"{label} must be a non-empty canonical string")
    return result


def _repository(value: Any) -> str:
    result = _canonical_string(value, "repository")
    path = PurePosixPath(result)
    if result in {".", ".."} or path.name != result or result.endswith(":"):
        raise InferComDraftReplayError("repository must be one safe path component")
    return result


def _relative_path(value: Any, label: str, suffix: str) -> str:
    result = _canonical_string(value, label)
    path = PurePosixPath(result)
    if (
        path.is_absolute()
        or result.startswith("/")
        or "\\" in result
        or ".." in path.parts
        or "." in path.parts
        or path.as_posix() != result
        or not result.endswith(suffix)
    ):
        raise InferComDraftReplayError(f"{label} must be a normalized relative {suffix} path")
    return result


def _sha256(value: Any, label: str) -> str:
    result = _canonical_string(value, label)
    if _SHA256_RE.fullmatch(result) is None:
        raise InferComDraftReplayError(f"{label} must be a lowercase SHA-256")
    return result


def _nonnegative_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InferComDraftReplayError(f"{label} must be a number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise InferComDraftReplayError(f"{label} must be finite and non-negative")
    return result


def _nonnegative_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InferComDraftReplayError(f"{label} must be a non-negative integer")
    return value


def _boolean(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise InferComDraftReplayError(f"{label} must be a boolean")
    return value
