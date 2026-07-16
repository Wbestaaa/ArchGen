"""Stage 2 service: build the immutable software-module index."""

from __future__ import annotations

from ...indexing import build_module_index
from ..contracts import (
    ArchitectureRecoveryOutput,
    EmbedOne,
    ModuleIndexOutput,
    ModuleSummarizer,
    TokenCounter,
)


def run_module_indexing(
    recovery: ArchitectureRecoveryOutput,
    *,
    summarize_module: ModuleSummarizer,
    embed_one: EmbedOne,
    summary_token_budget: int,
    token_counter: TokenCounter | None = None,
    representative_limit: int = 5,
    neighbor_limit: int = 5,
) -> ModuleIndexOutput:
    """Index every recovered module using only Stage 1 safe evidence."""

    architecture = recovery.architecture
    modules = build_module_index(
        architecture.module_members,
        architecture.fusion.graph,
        architecture.module_graph,
        recovery.file_responsibilities,
        summarize=summarize_module,
        embed=embed_one,
        token_budget=summary_token_budget,
        token_counter=token_counter,
        representative_limit=representative_limit,
        neighbor_limit=neighbor_limit,
    )
    return ModuleIndexOutput(recovery=recovery, modules=modules)


__all__ = ["run_module_indexing"]
