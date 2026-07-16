"""Composition helpers for the five ArchGen stages."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import networkx as nx

from .coarse import CoarseConfig
from .indexing import strongest_neighbors
from .recovery import (
    DEFAULT_RELATION_TYPES,
    FusionConfig,
    FusionResult,
    RecoveredArchitecture,
    representative_paths,
    stable_module_id,
)
from .stages.contracts import EmbedOne, FileSummarizer, ModuleSummarizer
from .stages.step1_architecture_recovery import run_architecture_recovery
from .stages.step2_module_indexing import run_module_indexing
from .stages.step3_coarse_retrieval import (
    run_coarse_retrieval,
)
from .stages.step3_coarse_retrieval import (
    select_related_modules as select_related_modules_stage,
)
from .types import CandidateScope, CompletionTask, DependencyNeighbor, FileRelation, ModuleRecord


def _unit_score(value: Any, *, label: str) -> float:
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"{label} must be finite and in [0, 1]")
    return score


def _positive_finite(value: Any, *, label: str) -> float:
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{label} must be finite and positive")
    return numeric


def _positive_unit_score(value: Any, *, label: str) -> float:
    score = _unit_score(value, label=label)
    if score == 0:
        raise ValueError(f"{label} must be positive")
    return score


@dataclass(frozen=True, slots=True)
class ArchitectureBundle:
    architecture: RecoveredArchitecture
    modules: tuple[ModuleRecord, ...]
    skeletons: Mapping[str, str]
    file_responsibilities: Mapping[str, str]
    opaque_paths: frozenset[str]


def build_architecture_bundle(
    files: Sequence[str],
    relations: Sequence[FileRelation],
    skeletons: Mapping[str, str],
    *,
    opaque_paths: frozenset[str],
    fusion_config: FusionConfig,
    summarize_file: FileSummarizer,
    summarize_module: ModuleSummarizer,
    embed_one: EmbedOne,
    summary_token_budget: int,
    token_counter: Callable[[str], int] | None = None,
    representative_limit: int = 5,
    neighbor_limit: int = 5,
) -> ArchitectureBundle:
    """Run safe file abstraction, recovery, and module indexing.

    This is the shared-offline trust boundary.  Opaque benchmark targets may
    contribute their normalized path (and therefore directory signal) only.
    Relations touching them are rejected instead of silently allowing
    target-derived ENRE evidence into reusable architecture artifacts.
    """

    recovery = run_architecture_recovery(
        files,
        relations,
        skeletons,
        opaque_paths=opaque_paths,
        fusion_config=fusion_config,
        summarize_file=summarize_file,
        embed_one=embed_one,
    )
    indexed = run_module_indexing(
        recovery,
        summarize_module=summarize_module,
        embed_one=embed_one,
        summary_token_budget=summary_token_budget,
        token_counter=token_counter,
        representative_limit=representative_limit,
        neighbor_limit=neighbor_limit,
    )
    return ArchitectureBundle(
        architecture=indexed.architecture,
        modules=indexed.modules,
        skeletons=indexed.skeletons,
        file_responsibilities=indexed.file_responsibilities,
        opaque_paths=indexed.opaque_paths,
    )


def select_related_modules(
    bundle: ArchitectureBundle,
    current_module_id: str | None,
    *,
    limit: int = 5,
) -> tuple[ModuleRecord, ...]:
    return select_related_modules_stage(bundle, current_module_id, limit=limit)


def coarse_scope(
    task: CompletionTask,
    bundle: ArchitectureBundle,
    *,
    intent: str,
    intent_embedding: Sequence[float],
    config: CoarseConfig,
) -> CandidateScope:
    return run_coarse_retrieval(
        task,
        bundle,
        intent=intent,
        intent_embedding=intent_embedding,
        config=config,
    )


def bundle_as_dict(bundle: ArchitectureBundle) -> dict[str, object]:
    graph = bundle.architecture.fusion.graph
    module_graph = bundle.architecture.module_graph
    return {
        "schema_version": "archgen.architecture.v1",
        "opaque_paths": sorted(bundle.opaque_paths),
        "files": sorted(graph.nodes),
        "skeletons": dict(sorted(bundle.skeletons.items())),
        "fusion_edges": [
            {"source": source, "target": target, **{key: float(value) for key, value in data.items()}}
            for source, target, data in sorted(graph.edges(data=True))
        ],
        "directed_file_relations": [
            {"source": source, "target": target, "weight": weight}
            for (source, target), weight in sorted(bundle.architecture.fusion.directed_relations.items())
        ],
        "directed_file_relation_evidence": [
            {
                "source": relation.source,
                "target": relation.target,
                "relation_type": relation.relation_type,
                "count": relation.count,
            }
            for relation in bundle.architecture.fusion.relation_evidence
        ],
        "fusion_signal_scores": {
            signal: [
                {"left": left, "right": right, "score": float(score)} for (left, right), score in sorted(scores.items())
            ]
            for signal, scores in (
                ("directory", bundle.architecture.fusion.directory_scores),
                ("relation", bundle.architecture.fusion.relation_scores),
                ("semantic", bundle.architecture.fusion.semantic_scores),
            )
        },
        "modules": [
            {
                "module_id": module.module_id,
                "member_files": list(module.member_files),
                "representative_paths": list(module.representative_paths),
                "file_responsibilities": dict(module.file_responsibilities),
                "neighbors": [
                    {
                        "module_id": neighbor.module_id,
                        "outgoing": neighbor.outgoing,
                        "incoming": neighbor.incoming,
                    }
                    for neighbor in module.neighbors
                ],
                "summary": module.summary,
                "embedding": list(module.embedding),
                "evidence": dict(module.evidence),
            }
            for module in bundle.modules
        ],
        "module_edges": [
            {
                "source": source,
                "target": target,
                "weight": float(data.get("weight", 0.0)),
                "raw_density": float(data.get("raw_density", 0.0)),
            }
            for source, target, data in sorted(module_graph.edges(data=True))
        ],
    }


def bundle_from_dict(value: Mapping[str, Any]) -> ArchitectureBundle:
    if value.get("schema_version") != "archgen.architecture.v1":
        raise ValueError("unsupported architecture artifact schema")
    raw_files = tuple(str(path) for path in value.get("files", []))
    files = tuple(sorted({FileRelation(path, path, "path", 0.0).source for path in raw_files}))
    if len(files) != len(raw_files):
        raise ValueError("architecture artifact contains duplicate file paths")
    opaque_paths = frozenset(
        FileRelation(str(path), str(path), "path", 0.0).source for path in value.get("opaque_paths", [])
    )
    if not opaque_paths.issubset(files):
        raise ValueError("architecture artifact contains unknown opaque paths")
    known_files = set(files)

    fusion_graph = nx.Graph()
    fusion_graph.add_nodes_from(files)
    for raw in value.get("fusion_edges", []):
        if not isinstance(raw, Mapping):
            raise ValueError("invalid fusion edge record")
        source, target = str(raw["source"]), str(raw["target"])
        if source not in known_files or target not in known_files or source == target:
            raise ValueError("fusion edge endpoints must be distinct repository files")
        if fusion_graph.has_edge(source, target):
            raise ValueError("architecture artifact contains duplicate fusion edges")
        components = {
            key: _unit_score(raw.get(key, 0.0), label=f"fusion {key} score")
            for key in ("directory", "relation", "semantic")
        }
        if opaque_paths.intersection((source, target)) and (components["relation"] > 0 or components["semantic"] > 0):
            raise ValueError("opaque paths may contribute only directory fusion evidence")
        fusion_graph.add_edge(
            source,
            target,
            weight=_positive_unit_score(raw.get("weight", 0.0), label="fusion edge weight"),
            **components,
        )

    directed: dict[tuple[str, str], float] = {}
    for raw in value.get("directed_file_relations", []):
        if not isinstance(raw, Mapping):
            raise ValueError("invalid directed file relation record")
        pair = (str(raw["source"]), str(raw["target"]))
        if pair in directed or pair[0] not in known_files or pair[1] not in known_files or pair[0] == pair[1]:
            raise ValueError("invalid or duplicate directed file relation")
        if opaque_paths.intersection(pair):
            raise ValueError("opaque paths cannot have directed file relations")
        directed[pair] = _positive_finite(raw["weight"], label="directed file relation weight")

    relation_evidence_records: list[FileRelation] = []
    seen_evidence: set[tuple[str, str, str]] = set()
    for raw in value.get("directed_file_relation_evidence", []):
        if not isinstance(raw, Mapping):
            raise ValueError("invalid typed file relation evidence")
        relation_type = str(raw["relation_type"]).strip()
        if relation_type not in DEFAULT_RELATION_TYPES:
            raise ValueError("typed relation evidence must use an ArchGen ENRE relation type")
        relation = FileRelation(
            str(raw["source"]),
            str(raw["target"]),
            relation_type,
            _positive_finite(raw["count"], label="typed relation count"),
        )
        key = (relation.source, relation.target, relation.relation_type)
        if (
            key in seen_evidence
            or relation.source not in known_files
            or relation.target not in known_files
            or relation.source == relation.target
        ):
            raise ValueError("invalid or duplicate typed file relation evidence")
        if opaque_paths.intersection((relation.source, relation.target)):
            raise ValueError("opaque paths cannot have typed file relation evidence")
        seen_evidence.add(key)
        relation_evidence_records.append(relation)
    relation_evidence = tuple(relation_evidence_records)

    raw_signal_scores = value.get("fusion_signal_scores", {})
    signal_scores: dict[str, dict[tuple[str, str], float]] = {
        "directory": {},
        "relation": {},
        "semantic": {},
    }
    if isinstance(raw_signal_scores, Mapping):
        for signal in signal_scores:
            for raw in raw_signal_scores.get(signal, []):
                if isinstance(raw, Mapping):
                    pair = (str(raw["left"]), str(raw["right"]))
                    if pair[0] >= pair[1] or pair[0] not in known_files or pair[1] not in known_files:
                        raise ValueError(f"invalid {signal} fusion-score pair")
                    if pair in signal_scores[signal]:
                        raise ValueError(f"duplicate {signal} fusion-score pair")
                    score = _unit_score(raw["score"], label=f"{signal} fusion score")
                    if signal in {"relation", "semantic"} and opaque_paths.intersection(pair):
                        raise ValueError(f"opaque paths cannot have {signal} fusion scores")
                    signal_scores[signal][pair] = score
    # Additive schema fields were introduced after v1.  Reconstruct all scores
    # available in an older artifact's edge records for read-only compatibility.
    for signal in signal_scores:
        if not signal_scores[signal]:
            for left, right, data in fusion_graph.edges(data=True):
                score = float(data.get(signal, 0.0))
                if score > 0:
                    if signal in {"relation", "semantic"} and opaque_paths.intersection((left, right)):
                        raise ValueError(f"opaque paths cannot have {signal} fusion scores")
                    signal_scores[signal][(str(left), str(right))] = score
    modules: list[ModuleRecord] = []
    module_members: dict[str, tuple[str, ...]] = {}
    for raw in value.get("modules", []):
        if not isinstance(raw, Mapping):
            raise ValueError("invalid module record")
        module_id = str(raw["module_id"])
        if module_id in module_members:
            raise ValueError(f"duplicate module ID: {module_id}")
        members = tuple(str(path) for path in raw.get("member_files", []))
        if module_id != stable_module_id(members):
            raise ValueError("module ID does not match its stable member-path hash")
        embedding = tuple(float(item) for item in raw.get("embedding", []))
        if any(not math.isfinite(item) for item in embedding):
            raise ValueError("module embedding contains non-finite values")
        module_members[module_id] = members
        modules.append(
            ModuleRecord(
                module_id=module_id,
                member_files=members,
                representative_paths=tuple(str(path) for path in raw.get("representative_paths", [])),
                file_responsibilities={str(k): str(v) for k, v in dict(raw.get("file_responsibilities", {})).items()},
                neighbors=tuple(
                    DependencyNeighbor(
                        module_id=str(neighbor["module_id"]),
                        outgoing=float(neighbor.get("outgoing", 0.0)),
                        incoming=float(neighbor.get("incoming", 0.0)),
                    )
                    for neighbor in raw.get("neighbors", [])
                    if isinstance(neighbor, Mapping)
                ),
                summary=str(raw.get("summary", "")),
                embedding=embedding,
                evidence=dict(raw.get("evidence", {})),
            )
        )
    module_graph = nx.DiGraph()
    for module_id, members in module_members.items():
        module_graph.add_node(module_id, member_files=members)
    for raw in value.get("module_edges", []):
        if not isinstance(raw, Mapping):
            raise ValueError("invalid module edge record")
        source, target = str(raw["source"]), str(raw["target"])
        if source not in module_members or target not in module_members or source == target:
            raise ValueError("module edge endpoints must be distinct indexed modules")
        if module_graph.has_edge(source, target):
            raise ValueError("architecture artifact contains duplicate module edges")
        module_graph.add_edge(
            source,
            target,
            weight=_positive_unit_score(raw.get("weight", 0.0), label="module edge weight"),
            raw_density=_positive_finite(raw.get("raw_density", 0.0), label="raw module dependency density"),
        )

    file_to_module: dict[str, str] = {}
    for module_id, members in module_members.items():
        for path in members:
            if path not in known_files or path in file_to_module:
                raise ValueError("module membership must partition repository files")
            file_to_module[path] = module_id
    if set(file_to_module) != known_files:
        raise ValueError("module membership must cover every repository file")
    if opaque_paths.intersection(path for module in modules for path in module.file_responsibilities):
        raise ValueError("opaque paths cannot have file-responsibility summaries")
    for module in modules:
        representative_limit = int(module.evidence.get("representative_limit", 5))
        neighbor_limit = int(module.evidence.get("neighbor_limit", 5))
        if representative_limit < 0 or neighbor_limit < 0:
            raise ValueError("module index limits cannot be negative")
        expected_representatives = representative_paths(
            fusion_graph,
            module.member_files,
            limit=representative_limit,
        )
        if module.representative_paths != expected_representatives:
            raise ValueError("module representative paths do not match the fusion graph")
        expected_neighbors = strongest_neighbors(module_graph, module.module_id, limit=neighbor_limit)
        if module.neighbors != expected_neighbors:
            raise ValueError("module neighbors do not match the directed module graph")
    fusion = FusionResult(
        graph=fusion_graph,
        directed_relations=MappingProxyType(directed),
        directory_scores=MappingProxyType(signal_scores["directory"]),
        relation_scores=MappingProxyType(signal_scores["relation"]),
        semantic_scores=MappingProxyType(signal_scores["semantic"]),
        relation_evidence=relation_evidence,
    )
    architecture = RecoveredArchitecture(
        fusion=fusion,
        module_members=MappingProxyType(module_members),
        file_to_module=MappingProxyType(file_to_module),
        module_graph=module_graph,
    )
    raw_skeletons = value.get("skeletons", {})
    if not isinstance(raw_skeletons, Mapping):
        raise ValueError("architecture skeleton evidence must be a mapping")
    skeletons = {str(path): str(skeleton) for path, skeleton in raw_skeletons.items()}
    if not set(skeletons).issubset(known_files):
        raise ValueError("architecture skeleton evidence contains unknown files")
    for path in opaque_paths:
        if path in skeletons and skeletons[path] != f"Benchmark target path (content intentionally withheld): {path}":
            raise ValueError("opaque path skeleton contains more than path-only evidence")
    responsibilities = {path: summary for module in modules for path, summary in module.file_responsibilities.items()}
    return ArchitectureBundle(
        architecture=architecture,
        modules=tuple(modules),
        skeletons=MappingProxyType(skeletons),
        file_responsibilities=MappingProxyType(responsibilities),
        opaque_paths=opaque_paths,
    )
