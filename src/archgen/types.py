"""Domain objects shared by all ArchGen stages.

The most important boundary in this module is the separation between
``CompletionTask`` (method-visible) and ``EvaluationLabel`` (evaluator-only).
Retrievers and generators must never receive an ``EvaluationLabel``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import Any

_FORBIDDEN_TASK_KEYS = frozenset(
    {
        "groundtruth",
        "ground_truth",
        "right_context",
        "suffix",
        "answer",
        "label",
        "completion",
    }
)


def _safe_path(value: str) -> str:
    value = value.replace("\\", "/")
    path = PurePosixPath(value)
    if path.is_absolute() or value.startswith("/") or ".." in path.parts:
        raise ValueError(f"repository path must be relative and normalized: {value!r}")
    while value.startswith("./"):
        value = value[2:]
    path = PurePosixPath(value)
    if (
        not value
        or path.parts[0].endswith(":")
        or path.as_posix() != value
        or any(ord(character) < 32 for character in value)
    ):
        raise ValueError(f"repository path must be relative and normalized: {value!r}")
    return path.as_posix()


def _frozen_mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType(dict(value or {}))


class ArchGenMode(StrEnum):
    SCOPE_ONLY = "scope_only"
    SCOPE_INTENT = "scope_intent"
    FULL_ARCHGEN = "full_archgen"


class MethodFidelity(StrEnum):
    NATIVE = "native"
    UPSTREAM = "upstream"
    FAITHFUL_PORT = "faithful_port"
    ADAPTED = "adapted"
    LEGACY_PROTOTYPE = "legacy_prototype"


@dataclass(frozen=True, slots=True)
class CompletionTask:
    """Only the information a completion method is permitted to observe.

    ``prefix`` is the benchmark's original query prefix.  ``cursor_prefix`` is
    the complete, independently safe in-file prefix from the beginning of the
    file to the cursor.  They are separate capabilities even when a dataset
    proves that their bytes are identical (for example, ``context_start_lineno
    == 0``).  A missing ``cursor_prefix`` must never be silently replaced with
    the shorter query prefix by an InFile-Only method.
    """

    task_id: str
    repository: str
    language: str
    file_path: str
    prefix: str
    cursor_line: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    cursor_prefix: str | None = None

    def __post_init__(self) -> None:
        language = self.language.lower()
        if language not in {"python", "java"}:
            raise ValueError(f"unsupported language: {self.language!r}")
        if not self.task_id.strip():
            raise ValueError("task_id cannot be empty")
        bad_keys = _FORBIDDEN_TASK_KEYS.intersection(str(key).lower() for key in self.metadata)
        if bad_keys:
            raise ValueError(f"unsafe evaluator-only task metadata: {sorted(bad_keys)}")
        if (
            not self.repository
            or self.repository in {".", ".."}
            or PurePosixPath(self.repository).name != self.repository
            or self.repository.endswith(":")
            or any(ord(character) < 32 for character in self.repository)
        ):
            raise ValueError("repository must be one safe path component")
        if self.cursor_prefix is not None and not self.cursor_prefix.endswith(self.prefix):
            raise ValueError("complete cursor prefix must end with the original query prefix")
        if self.cursor_line is not None and self.cursor_line < 0:
            raise ValueError("cursor_line cannot be negative")
        object.__setattr__(self, "language", language)
        object.__setattr__(self, "file_path", _safe_path(self.file_path))
        object.__setattr__(self, "metadata", _frozen_mapping(self.metadata))

    @property
    def query_prefix(self) -> str:
        """Return the benchmark-provided query without widening visibility."""

        return self.prefix

    def require_cursor_prefix(self) -> str:
        """Return the full safe prefix or fail closed when it is unavailable."""

        if self.cursor_prefix is None:
            raise ValueError(
                "complete cursor prefix is unavailable; InFile-Only requires an explicit "
                "cursor_prefix or context_start_lineno=0 provenance"
            )
        return self.cursor_prefix


@dataclass(frozen=True, slots=True)
class EvaluationLabel:
    """Evaluator-only reference data; never pass this object to a method."""

    groundtruth: str
    right_context: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _frozen_mapping(self.metadata))


@dataclass(frozen=True, slots=True)
class FileRelation:
    source: str
    target: str
    relation_type: str
    count: float = 1.0

    def __post_init__(self) -> None:
        if self.count < 0:
            raise ValueError("relation count cannot be negative")
        object.__setattr__(self, "source", _safe_path(self.source))
        object.__setattr__(self, "target", _safe_path(self.target))


@dataclass(frozen=True, slots=True)
class DependencyNeighbor:
    module_id: str
    outgoing: float = 0.0
    incoming: float = 0.0


@dataclass(frozen=True, slots=True)
class ModuleRecord:
    module_id: str
    member_files: tuple[str, ...]
    representative_paths: tuple[str, ...] = ()
    file_responsibilities: Mapping[str, str] = field(default_factory=dict)
    neighbors: tuple[DependencyNeighbor, ...] = ()
    summary: str = ""
    embedding: tuple[float, ...] = ()
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        members = tuple(sorted({_safe_path(path) for path in self.member_files}))
        representatives = tuple(_safe_path(path) for path in self.representative_paths)
        if any(path not in members for path in representatives):
            raise ValueError("representative paths must be module members")
        object.__setattr__(self, "member_files", members)
        object.__setattr__(self, "representative_paths", representatives)
        object.__setattr__(
            self,
            "file_responsibilities",
            MappingProxyType({_safe_path(k): str(v) for k, v in self.file_responsibilities.items()}),
        )
        object.__setattr__(self, "evidence", _frozen_mapping(self.evidence))


@dataclass(frozen=True, slots=True)
class CandidateModule:
    module_id: str
    score: float
    semantic_score: float
    structural_score: float
    member_files: tuple[str, ...]
    summary: str = ""
    is_current: bool = False


@dataclass(frozen=True, slots=True)
class CandidateScope:
    task_id: str
    current_module_id: str | None
    modules: tuple[CandidateModule, ...]
    allowed_files: tuple[str, ...]
    intent: str = ""
    external_budget: int = 0
    mode: ArchGenMode = ArchGenMode.SCOPE_ONLY

    def __post_init__(self) -> None:
        object.__setattr__(self, "allowed_files", tuple(sorted({_safe_path(p) for p in self.allowed_files})))


@dataclass(frozen=True, slots=True)
class EvidenceFragment:
    path: str
    content: str
    start_line: int = 1
    end_line: int | None = None
    score: float | None = None
    provider: str = ""
    module_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", _safe_path(self.path))
        object.__setattr__(self, "metadata", _frozen_mapping(self.metadata))


@dataclass(frozen=True, slots=True)
class Prediction:
    task_id: str
    method: str
    text: str
    prompt: str = ""
    evidence: tuple[EvidenceFragment, ...] = ()
    timings: Mapping[str, float] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timings", _frozen_mapping(self.timings))
        object.__setattr__(self, "metadata", _frozen_mapping(self.metadata))


def module_by_file(modules: Sequence[ModuleRecord]) -> dict[str, str]:
    result: dict[str, str] = {}
    for module in modules:
        for path in module.member_files:
            if path in result:
                raise ValueError(f"file belongs to multiple modules: {path}")
            result[path] = module.module_id
    return result
