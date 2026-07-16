"""Stage 4 service: retrieve immutable task-visible evidence."""

from __future__ import annotations

from ...protocols import CompletionMethod, TaskVisibleRepositoryProtocol
from ...types import CandidateScope, CompletionTask, EvidenceFragment


def run_fine_retrieval(
    task: CompletionTask,
    repository: TaskVisibleRepositoryProtocol,
    scope: CandidateScope | None,
    method: CompletionMethod,
) -> tuple[EvidenceFragment, ...]:
    """Retrieve evidence through the method boundary and freeze its order.

    This service receives method-visible capabilities only.  Reference labels
    and evaluator-owned data are intentionally absent from its contract.
    """

    return tuple(method.retrieve(task, repository, scope))


__all__ = ["run_fine_retrieval"]
