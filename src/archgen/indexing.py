"""Deterministic, callback-driven software-module indexing.

The core never imports an API client.  Callers may inject a summarizer and an
embedder, while tests and ``--no-api`` runs can use the deterministic defaults.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import MappingProxyType

import networkx as nx

from .recovery import representative_paths, stable_module_id
from .types import DependencyNeighbor, ModuleRecord

TokenCounter = Callable[[str], int]
SummaryCallback = Callable[[str], str]
EmbeddingCallback = Callable[[str], Sequence[float]]


def whitespace_token_count(text: str) -> int:
    """Portable fallback used when the configured model tokenizer is absent."""

    return len(text.split())


def stable_truncate(
    parts: Iterable[str],
    token_budget: int,
    *,
    token_counter: TokenCounter | None = None,
    separator: str = "\n",
) -> str:
    """Pack ordered evidence into a hard token budget without reordering it.

    Complete parts are preferred.  If the next part does not fit, the longest
    prefix that does fit is selected and no lower-priority parts are considered.
    This behavior is deterministic for both the fallback counter and injected
    model tokenizers.
    """

    if token_budget < 0:
        raise ValueError("token_budget cannot be negative")
    if token_budget == 0:
        return ""
    count = token_counter or whitespace_token_count
    selected = ""
    for raw_part in parts:
        part = str(raw_part).strip()
        if not part:
            continue
        candidate = part if not selected else selected + separator + part
        if count(candidate) <= token_budget:
            selected = candidate
            continue

        prefix = separator if selected else ""
        # Find the longest character prefix within the hard budget.  Character
        # search works with BPE/SentencePiece callbacks without assuming how a
        # token maps back to source text.
        low, high = 0, len(part)
        best = selected
        while low <= high:
            midpoint = (low + high) // 2
            fragment = part[:midpoint].rstrip()
            trial = selected + (prefix + fragment if fragment else "")
            if count(trial) <= token_budget:
                best = trial
                low = midpoint + 1
            else:
                high = midpoint - 1
        return best
    return selected


def strongest_neighbors(module_graph: nx.DiGraph, module_id: str, *, limit: int = 5) -> tuple[DependencyNeighbor, ...]:
    """Return neighbors by bidirectional dependency strength with stable ties."""

    if limit < 0:
        raise ValueError("neighbor limit cannot be negative")
    if module_id not in module_graph:
        return ()
    neighbor_ids = set(module_graph.successors(module_id)) | set(module_graph.predecessors(module_id))
    records: list[DependencyNeighbor] = []
    for neighbor_id in neighbor_ids:
        outgoing = float((module_graph.get_edge_data(module_id, neighbor_id) or {}).get("weight", 0.0))
        incoming = float((module_graph.get_edge_data(neighbor_id, module_id) or {}).get("weight", 0.0))
        if (
            not math.isfinite(outgoing)
            or not math.isfinite(incoming)
            or not 0.0 <= outgoing <= 1.0
            or not 0.0 <= incoming <= 1.0
        ):
            raise ValueError("normalized module dependency weights must be finite and in [0, 1]")
        if outgoing + incoming <= 0:
            continue
        records.append(DependencyNeighbor(str(neighbor_id), outgoing=outgoing, incoming=incoming))
    records.sort(key=lambda item: (-(item.outgoing + item.incoming), item.module_id))
    return tuple(records[:limit])


def _normalize_members(
    module_members: Mapping[str, Iterable[str]] | Iterable[Iterable[str]],
) -> dict[str, tuple[str, ...]]:
    result: dict[str, tuple[str, ...]] = {}
    items: Iterable[tuple[str, Iterable[str]]]
    if isinstance(module_members, Mapping):
        items = module_members.items()
    else:
        materialized = [tuple(sorted(set(members))) for members in module_members]
        items = ((stable_module_id(members), members) for members in materialized)
    seen: set[str] = set()
    for module_id, members in items:
        normalized = tuple(sorted(set(str(path).replace("\\", "/") for path in members)))
        if not normalized:
            raise ValueError("module members cannot be empty")
        overlap = seen.intersection(normalized)
        if overlap:
            raise ValueError(f"files assigned to multiple modules: {sorted(overlap)}")
        seen.update(normalized)
        result[str(module_id)] = normalized
    return dict(sorted(result.items()))


def _summary_evidence_parts(
    module_id: str,
    members: tuple[str, ...],
    representatives: tuple[str, ...],
    responsibilities: Mapping[str, str],
    neighbors: tuple[DependencyNeighbor, ...],
) -> tuple[str, ...]:
    """Order evidence by the fixed priority used for budget truncation."""

    parts: list[str] = [f"Module: {module_id}"]
    if representatives:
        parts.append("Representative paths: " + ", ".join(representatives))

    representative_set = set(representatives)
    responsibility_order = representatives + tuple(path for path in members if path not in representative_set)
    for path in responsibility_order:
        responsibility = responsibilities.get(path, "").strip()
        if responsibility:
            parts.append(f"Responsibility ({path}): {responsibility}")
    for neighbor in neighbors:
        parts.append(
            f"Neighbor {neighbor.module_id}: outgoing={neighbor.outgoing:.6f}, incoming={neighbor.incoming:.6f}"
        )
    return tuple(parts)


def _fallback_summary(members: tuple[str, ...], responsibilities: Mapping[str, str]) -> str:
    """Offline-only fallback that never inspects file implementation content."""

    for path in members:
        responsibility = responsibilities.get(path, "").strip()
        if responsibility:
            return responsibility
    return ""


def build_module_index(
    module_members: Mapping[str, Iterable[str]] | Iterable[Iterable[str]],
    fusion_graph: nx.Graph,
    module_graph: nx.DiGraph,
    file_responsibilities: Mapping[str, str] | None = None,
    *,
    summarize: SummaryCallback | None = None,
    embed: EmbeddingCallback | None = None,
    token_budget: int = 2048,
    token_counter: TokenCounter | None = None,
    representative_limit: int = 5,
    neighbor_limit: int = 5,
) -> tuple[ModuleRecord, ...]:
    """Assemble immutable module-index entries in stable module-ID order.

    The summarization callback receives only the budgeted architectural evidence.
    Its output is the sole input to the embedding callback.  Consequently callers
    can audit exactly what an external provider would observe via
    ``record.evidence['summary_input']``.
    """

    if token_budget < 0:
        raise ValueError("token_budget cannot be negative")
    if representative_limit < 0 or neighbor_limit < 0:
        raise ValueError("representative and neighbor limits cannot be negative")
    modules = _normalize_members(module_members)
    responsibilities = {
        str(path).replace("\\", "/"): str(summary) for path, summary in (file_responsibilities or {}).items()
    }
    records: list[ModuleRecord] = []
    for module_id, members in modules.items():
        representatives = representative_paths(fusion_graph, members, limit=representative_limit)
        neighbors = strongest_neighbors(module_graph, module_id, limit=neighbor_limit)
        selected_responsibilities = {
            path: responsibilities.get(path, "") for path in members if responsibilities.get(path, "").strip()
        }
        evidence_parts = _summary_evidence_parts(
            module_id,
            members,
            representatives,
            selected_responsibilities,
            neighbors,
        )
        summary_input = stable_truncate(
            evidence_parts,
            token_budget,
            token_counter=token_counter,
        )
        if summarize is None:
            summary = _fallback_summary(members, selected_responsibilities)
        else:
            summary = str(summarize(summary_input)).strip()
        vector: tuple[float, ...] = ()
        if embed is not None and summary:
            raw_vector = tuple(float(value) for value in embed(summary))
            if any(not math.isfinite(value) for value in raw_vector):
                raise ValueError("module embedding contains non-finite values")
            vector = raw_vector
        records.append(
            ModuleRecord(
                module_id=module_id,
                member_files=members,
                representative_paths=representatives,
                file_responsibilities=selected_responsibilities,
                neighbors=neighbors,
                summary=summary,
                embedding=vector,
                evidence=MappingProxyType(
                    {
                        "summary_input": summary_input,
                        "summary_input_token_count": (token_counter or whitespace_token_count)(summary_input),
                        "representative_limit": representative_limit,
                        "neighbor_limit": neighbor_limit,
                    }
                ),
            )
        )
    return tuple(records)


__all__ = [
    "EmbeddingCallback",
    "SummaryCallback",
    "TokenCounter",
    "build_module_index",
    "stable_truncate",
    "strongest_neighbors",
    "whitespace_token_count",
]
