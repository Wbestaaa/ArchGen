"""Stage 3 service: select related modules and produce a candidate scope."""

from __future__ import annotations

from collections.abc import Sequence

from ...coarse import CoarseConfig, retrieve_candidate_scope
from ...indexing import strongest_neighbors
from ...types import CandidateScope, CompletionTask, ModuleRecord
from ..contracts import ModuleIndexBundle


def select_related_modules(
    bundle: ModuleIndexBundle,
    current_module_id: str | None,
    *,
    limit: int = 5,
) -> tuple[ModuleRecord, ...]:
    """Return the strongest positive bidirectional module neighbors."""

    if limit < 0:
        raise ValueError("related-module limit cannot be negative")
    if current_module_id is None:
        return ()
    records = {module.module_id: module for module in bundle.modules}
    if current_module_id not in records:
        raise ValueError(f"current module is not indexed: {current_module_id}")
    neighbors = strongest_neighbors(
        bundle.architecture.module_graph,
        current_module_id,
        limit=limit,
    )
    unknown = [neighbor.module_id for neighbor in neighbors if neighbor.module_id not in records]
    if unknown:
        raise ValueError(f"module graph contains unindexed neighbors: {sorted(unknown)}")
    return tuple(records[neighbor.module_id] for neighbor in neighbors)


def run_coarse_retrieval(
    task: CompletionTask,
    bundle: ModuleIndexBundle,
    *,
    intent: str,
    intent_embedding: Sequence[float],
    config: CoarseConfig,
) -> CandidateScope:
    """Rank the module index and return the task-bound coarse scope."""

    return retrieve_candidate_scope(
        task,
        bundle.modules,
        intent_embedding,
        bundle.architecture.module_graph,
        intent=intent,
        config=config,
    )


__all__ = ["run_coarse_retrieval", "select_related_modules"]
