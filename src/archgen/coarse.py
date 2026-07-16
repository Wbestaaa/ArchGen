"""Coarse-grained, architecture-aware module retrieval."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import networkx as nx

from .recovery import cosine_similarity
from .types import (
    ArchGenMode,
    CandidateModule,
    CandidateScope,
    CompletionTask,
    ModuleRecord,
    module_by_file,
)


@dataclass(frozen=True, slots=True)
class CoarseConfig:
    """Scientific defaults from the ArchGen retrieval formulation."""

    lambda_weight: float = 0.5
    alpha: float = 0.5
    b_min: int = 1
    b_max: int = 5
    rho: float = 0.5
    budget_mode: str = "auto"
    fixed_k: int | None = None
    ranking_mode: str = "hybrid"
    archgen_mode: ArchGenMode = ArchGenMode.SCOPE_ONLY

    def __post_init__(self) -> None:
        if not math.isfinite(self.lambda_weight) or not 0.0 <= self.lambda_weight <= 1.0:
            raise ValueError("lambda_weight must be finite and in [0, 1]")
        if not math.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and non-negative")
        if self.b_min < 0 or self.b_max < self.b_min:
            raise ValueError("budgets must satisfy 0 <= b_min <= b_max")
        if not math.isfinite(self.rho) or not 0.0 <= self.rho <= 1.0:
            raise ValueError("rho must be finite and in [0, 1]")
        if self.budget_mode not in {"auto", "fixed"}:
            raise ValueError("budget_mode must be auto or fixed")
        if self.fixed_k is not None and self.fixed_k < 0:
            raise ValueError("fixed_k cannot be negative")
        if self.budget_mode == "fixed" and self.fixed_k is None:
            raise ValueError("fixed budget mode requires fixed_k")
        if self.ranking_mode not in {"semantic", "structural", "hybrid"}:
            raise ValueError("ranking_mode must be semantic, structural, or hybrid")
        if not isinstance(self.archgen_mode, ArchGenMode):
            object.__setattr__(self, "archgen_mode", ArchGenMode(self.archgen_mode))


def auto_external_budget(
    module_count: int,
    directed_edge_count: int,
    *,
    alpha: float = 0.5,
    b_min: int = 1,
    b_max: int = 5,
    rho: float = 0.5,
) -> int:
    """Apply the paper's scale/coupling budget and absolute/proportional cap."""

    if module_count < 0 or directed_edge_count < 0:
        raise ValueError("module and edge counts cannot be negative")
    if (
        not math.isfinite(alpha)
        or alpha < 0
        or b_min < 0
        or b_max < b_min
        or not math.isfinite(rho)
        or not 0 <= rho <= 1
    ):
        raise ValueError("invalid Auto budget parameters")
    if module_count <= 1:
        return 0
    average_out_degree = directed_edge_count / module_count
    candidate = alpha * math.sqrt(module_count) * (1.0 + average_out_degree)
    cap = min(
        b_max,
        math.floor(rho * (module_count - 1)),
        module_count - 1,
    )
    return min(cap, max(b_min, math.ceil(candidate)))


def fixed_external_budget(module_count: int, k: int) -> int:
    """Clamp a fixed external-module budget to the available candidates."""

    if module_count < 0 or k < 0:
        raise ValueError("module_count and k cannot be negative")
    return min(k, max(0, module_count - 1))


def semantic_relevance(intent_embedding: Sequence[float], module_embedding: Sequence[float]) -> float:
    """Return ``(1 + cosine) / 2`` or zero when either vector is unavailable."""

    if not intent_embedding or not module_embedding:
        return 0.0
    return (1.0 + cosine_similarity(intent_embedding, module_embedding)) / 2.0


def structural_relevance_scores(
    current_module_id: str,
    candidate_ids: Iterable[str],
    module_graph: nx.DiGraph,
) -> dict[str, float]:
    """Normalize each candidate's incoming-plus-outgoing strength to current."""

    raw: dict[str, float] = {}
    for candidate_id in sorted(set(candidate_ids)):
        outgoing = float((module_graph.get_edge_data(current_module_id, candidate_id) or {}).get("weight", 0.0))
        incoming = float((module_graph.get_edge_data(candidate_id, current_module_id) or {}).get("weight", 0.0))
        if (
            not math.isfinite(outgoing)
            or not math.isfinite(incoming)
            or not 0.0 <= outgoing <= 1.0
            or not 0.0 <= incoming <= 1.0
        ):
            raise ValueError("normalized module dependency weights must be finite and in [0, 1]")
        raw[candidate_id] = outgoing + incoming
    denominator = max(raw.values(), default=0.0)
    if denominator <= 0:
        return {module_id: 0.0 for module_id in raw}
    return {module_id: score / denominator for module_id, score in raw.items()}


def _records_by_id(modules: Iterable[ModuleRecord]) -> dict[str, ModuleRecord]:
    records: dict[str, ModuleRecord] = {}
    for module in modules:
        if module.module_id in records:
            raise ValueError(f"duplicate module ID: {module.module_id}")
        records[module.module_id] = module
    return dict(sorted(records.items()))


def _validated_directed_edge_count(module_graph: nx.DiGraph, module_ids: Iterable[str]) -> int:
    """Validate the recovered module graph and count its positive directed edges."""

    known = set(module_ids)
    unknown = set(module_graph.nodes).difference(known)
    if unknown:
        raise ValueError(f"module graph contains unindexed nodes: {sorted(str(node) for node in unknown)}")
    count = 0
    for source, target, data in module_graph.edges(data=True):
        if source == target:
            raise ValueError("module dependency graph cannot contain self edges")
        weight = float(data.get("weight", 0.0))
        if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
            raise ValueError("normalized module dependency weights must be finite and in [0, 1]")
        if weight > 0:
            count += 1
    return count


def rank_modules(
    modules: Iterable[ModuleRecord],
    current_module_id: str,
    intent_embedding: Sequence[float],
    module_graph: nx.DiGraph,
    config: CoarseConfig | None = None,
) -> tuple[CandidateModule, ...]:
    """Rank external modules by semantic, structural, or hybrid relevance."""

    config = config or CoarseConfig()
    records = _records_by_id(modules)
    if current_module_id not in records:
        raise ValueError(f"current module is not indexed: {current_module_id}")
    _validated_directed_edge_count(module_graph, records)
    external_ids = tuple(module_id for module_id in records if module_id != current_module_id)
    structural = structural_relevance_scores(current_module_id, external_ids, module_graph)
    candidates: list[CandidateModule] = []
    for module_id in external_ids:
        module = records[module_id]
        semantic = semantic_relevance(intent_embedding, module.embedding)
        structural_score = structural[module_id]
        if config.ranking_mode == "semantic":
            score = semantic
        elif config.ranking_mode == "structural":
            score = structural_score
        else:
            score = config.lambda_weight * semantic + (1.0 - config.lambda_weight) * structural_score
        candidates.append(
            CandidateModule(
                module_id=module_id,
                score=score,
                semantic_score=semantic,
                structural_score=structural_score,
                member_files=module.member_files,
                summary=module.summary,
                is_current=False,
            )
        )
    # The score is the only scientific ranking key; module ID is a stable tie
    # breaker and prevents iteration order from affecting an experiment.
    candidates.sort(key=lambda candidate: (-candidate.score, candidate.module_id))
    return tuple(candidates)


def retrieve_candidate_scope(
    task: CompletionTask,
    modules: Iterable[ModuleRecord],
    intent_embedding: Sequence[float],
    module_graph: nx.DiGraph,
    *,
    intent: str = "",
    current_module_id: str | None = None,
    config: CoarseConfig | None = None,
) -> CandidateScope:
    """Retain the current module and the configured number of ranked externals."""

    config = config or CoarseConfig()
    records = _records_by_id(modules)
    if not records:
        return CandidateScope(
            task_id=task.task_id,
            current_module_id=None,
            modules=(),
            allowed_files=(),
            intent=intent,
            external_budget=0,
            mode=config.archgen_mode,
        )

    if current_module_id is None:
        current_module_id = module_by_file(tuple(records.values())).get(task.file_path)
    if current_module_id is None or current_module_id not in records:
        raise ValueError(f"target file is not assigned to a recovered module: {task.file_path}")

    ranked = rank_modules(
        tuple(records.values()),
        current_module_id,
        intent_embedding,
        module_graph,
        config,
    )
    if config.budget_mode == "fixed":
        budget = fixed_external_budget(len(records), int(config.fixed_k or 0))
    else:
        budget = auto_external_budget(
            len(records),
            _validated_directed_edge_count(module_graph, records),
            alpha=config.alpha,
            b_min=config.b_min,
            b_max=config.b_max,
            rho=config.rho,
        )
    external = ranked[:budget]
    current = records[current_module_id]
    current_candidate = CandidateModule(
        module_id=current.module_id,
        score=1.0,
        semantic_score=semantic_relevance(intent_embedding, current.embedding),
        structural_score=1.0,
        member_files=current.member_files,
        summary=current.summary,
        is_current=True,
    )
    selected = (current_candidate,) + external
    allowed_files = tuple(sorted({path for candidate in selected for path in candidate.member_files}))
    return CandidateScope(
        task_id=task.task_id,
        current_module_id=current_module_id,
        modules=selected,
        allowed_files=allowed_files,
        intent=intent,
        external_budget=len(external),
        mode=config.archgen_mode,
    )


__all__ = [
    "CoarseConfig",
    "auto_external_budget",
    "fixed_external_budget",
    "rank_modules",
    "retrieve_candidate_scope",
    "semantic_relevance",
    "structural_relevance_scores",
]
