"""Stage 5 services: construct a prompt, then generate one prediction."""

from __future__ import annotations

from collections.abc import Sequence

from ...protocols import CompletionMethod
from ...types import CandidateScope, CompletionTask, EvidenceFragment, Prediction


def construct_prompt(
    task: CompletionTask,
    evidence: Sequence[EvidenceFragment],
    scope: CandidateScope | None,
    method: CompletionMethod,
) -> str:
    """Construct the method prompt without invoking the generator."""

    return method.construct_prompt(task, evidence, scope)


def run_code_generation(
    task: CompletionTask,
    prompt: str,
    evidence: Sequence[EvidenceFragment],
    method: CompletionMethod,
) -> Prediction:
    """Generate one prediction from an already constructed prompt."""

    return method.generate(task, prompt, evidence)


__all__ = ["construct_prompt", "run_code_generation"]
