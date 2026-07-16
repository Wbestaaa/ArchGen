"""Stable interfaces between experiment stages and completion methods."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .types import CandidateScope, CompletionTask, EvidenceFragment, Prediction


@runtime_checkable
class TaskVisibleRepositoryProtocol(Protocol):
    root: Path

    def paths(self) -> tuple[str, ...]: ...

    def read_text(self, path: str) -> str: ...


@runtime_checkable
class TextEmbedder(Protocol):
    model_id: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@runtime_checkable
class CodeGenerator(Protocol):
    model_id: str

    def generate(self, prompt: str, *, request_metadata: Mapping[str, Any] | None = None) -> str: ...


@runtime_checkable
class EvaluationCapability(Protocol):
    """Evaluator-owned scoring capability that keeps labels out of methods."""

    def score(self, prediction: Prediction) -> Mapping[str, float]: ...


@runtime_checkable
class CompletionMethod(Protocol):
    name: str

    def prepare_repository(self, repository: TaskVisibleRepositoryProtocol) -> Any: ...

    def build_index(self, repository: TaskVisibleRepositoryProtocol) -> Any: ...

    def retrieve(
        self,
        task: CompletionTask,
        repository: TaskVisibleRepositoryProtocol,
        scope: CandidateScope | None = None,
    ) -> Sequence[EvidenceFragment]: ...

    def construct_prompt(
        self,
        task: CompletionTask,
        evidence: Sequence[EvidenceFragment],
        scope: CandidateScope | None = None,
    ) -> str: ...

    def generate(
        self,
        task: CompletionTask,
        prompt: str,
        evidence: Sequence[EvidenceFragment],
    ) -> Prediction: ...

    def evaluate(
        self,
        prediction: Prediction,
        evaluator: EvaluationCapability,
    ) -> Mapping[str, float]: ...
