"""Architecture recovery for ArchGen.

This module deliberately keeps two graphs separate:

* the undirected, three-signal fusion graph used for community discovery;
* the directed module graph aggregated from the original file relations.

Reconstructing the latter from the former would destroy relation direction and is
therefore not supported by this API.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
from pathlib import PurePosixPath
from types import MappingProxyType

import networkx as nx

from .types import FileRelation

Pair = tuple[str, str]
DirectedPair = tuple[str, str]
DEFAULT_RELATION_TYPES = frozenset({"Import", "Inherit", "Implement", "Contain", "Define", "Use"})


def _ordered_pair(left: str, right: str) -> Pair:
    return (left, right) if left < right else (right, left)


def _finite_nonnegative(value: float, *, label: str) -> float:
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"{label} must be finite and non-negative")
    return numeric


def _normalise_files(files: Iterable[str]) -> tuple[str, ...]:
    """Return stable POSIX paths, using ``FileRelation`` for validation."""

    normalised: set[str] = set()
    for path in files:
        # FileRelation owns the shared path-validation rules.  A zero-count self
        # relation has no semantic effect and avoids duplicating those rules here.
        normalised.add(FileRelation(path, path, "path", 0.0).source)
    return tuple(sorted(normalised))


def directory_similarity(left: str, right: str) -> float:
    """Compute the normalized longest-common-directory-prefix similarity.

    File names are excluded from the component sequences.  Two root-level files
    have identical (empty) directory paths and therefore receive a score of one.
    """

    left_path, right_path = (
        _normalise_files((left, right))
        if left != right
        else (
            FileRelation(left, left, "path", 0.0).source,
            FileRelation(right, right, "path", 0.0).source,
        )
    )
    left_parts = PurePosixPath(left_path).parent.parts
    right_parts = PurePosixPath(right_path).parent.parts
    # PurePosixPath("file.py").parent.parts is empty.
    if not left_parts and not right_parts:
        return 1.0
    common = 0
    for lhs, rhs in zip(left_parts, right_parts, strict=False):
        if lhs != rhs:
            break
        common += 1
    denominator = len(left_parts) + len(right_parts)
    return 0.0 if denominator == 0 else 2.0 * common / denominator


def aggregate_directed_relations(
    relations: Iterable[FileRelation],
    relation_weights: Mapping[str, float] | None = None,
) -> dict[DirectedPair, float]:
    """Roll up typed, directed file relations without losing direction.

    ``FileRelation`` inputs are expected to have already been resolved from ENRE
    entities to their owning files.  Self relations and zero-weight relations are
    excluded because ArchGen uses cross-file evidence only.
    """

    weights = dict(relation_weights or {})
    for relation_type, weight in weights.items():
        _finite_nonnegative(weight, label=f"relation weight {relation_type!r}")
    result: dict[DirectedPair, float] = {}
    for relation in relations:
        count = _finite_nonnegative(relation.count, label="relation count")
        if relation.source == relation.target or count == 0:
            continue
        weight = weights.get(relation.relation_type, 1.0)
        contribution = _finite_nonnegative(count * weight, label="weighted relation contribution")
        if contribution <= 0:
            continue
        key = (relation.source, relation.target)
        result[key] = _finite_nonnegative(
            result.get(key, 0.0) + contribution,
            label="aggregated directed relation count",
        )
    return dict(sorted(result.items()))


def canonical_relation_evidence(relations: Iterable[FileRelation]) -> tuple[FileRelation, ...]:
    """Return stable, typed, positive cross-file evidence for provenance.

    ENRE adapters normally aggregate entity relations before this boundary, but
    accepting duplicate ``FileRelation`` records is useful for tests and lexical
    fallbacks.  Canonicalization merges only records with the same direction and
    relation type; it never symmetrizes them.
    """

    counts: dict[tuple[str, str, str], float] = {}
    for relation in relations:
        count = _finite_nonnegative(relation.count, label="relation count")
        relation_type = relation.relation_type.strip()
        if not relation_type:
            raise ValueError("relation type cannot be empty")
        if relation.source == relation.target or count == 0:
            continue
        key = (relation.source, relation.target, relation_type)
        counts[key] = _finite_nonnegative(counts.get(key, 0.0) + count, label="aggregated relation count")
    return tuple(
        FileRelation(source, target, relation_type, count)
        for (source, target, relation_type), count in sorted(counts.items())
    )


def normalize_relation_scores(files: Iterable[str], directed_counts: Mapping[DirectedPair, float]) -> dict[Pair, float]:
    """Symmetrize directed counts and apply the paper's log normalization."""

    paths = _normalise_files(files)
    path_set = set(paths)
    for pair, count in directed_counts.items():
        if len(pair) != 2:
            raise ValueError("directed relation keys must be source-target pairs")
        if pair[0] not in path_set or pair[1] not in path_set:
            raise ValueError("directed relation endpoints must be repository files")
        _finite_nonnegative(count, label=f"directed relation count {pair!r}")
    logged: dict[Pair, float] = {}
    for left, right in combinations(paths, 2):
        raw = _finite_nonnegative(
            directed_counts.get((left, right), 0.0) + directed_counts.get((right, left), 0.0),
            label="symmetrized relation count",
        )
        if raw > 0:
            logged[(left, right)] = math.log1p(raw)
    denominator = max(logged.values(), default=0.0)
    if denominator <= 0:
        return {}
    return {pair: value / denominator for pair, value in sorted(logged.items())}


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity with a deterministic zero-vector convention."""

    if len(left) != len(right):
        raise ValueError("embedding dimensions do not match")
    if not left:
        return 0.0
    left_values = tuple(float(value) for value in left)
    right_values = tuple(float(value) for value in right)
    if any(not math.isfinite(value) for value in (*left_values, *right_values)):
        raise ValueError("embeddings must contain only finite values")
    numerator = math.fsum(a * b for a, b in zip(left_values, right_values, strict=True))
    left_norm = math.sqrt(math.fsum(value**2 for value in left_values))
    right_norm = math.sqrt(math.fsum(value**2 for value in right_values))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    # Protect threshold comparisons from tiny floating-point excursions.
    return max(-1.0, min(1.0, numerator / (left_norm * right_norm)))


def sparsify_semantic_similarity(
    embeddings: Mapping[str, Sequence[float]],
    *,
    files: Iterable[str] | None = None,
    mode: str = "knn",
    k: int = 10,
    cosine_threshold: float = 0.2,
) -> dict[Pair, float]:
    """Create a sparse semantic candidate graph using raw cosine scores.

    Modes are:

    ``threshold``
        Keep every pair whose raw cosine meets ``cosine_threshold``.
    ``knn``
        Keep the union of each file's top-``k`` qualifying neighbors.
    ``topk``
        Keep the globally strongest ``k`` qualifying pairs.

    Stable path ordering resolves score ties.  Returned values are raw cosine
    similarities; conversion to ``(1 + cosine) / 2`` happens only during fusion.
    """

    if mode not in {"threshold", "knn", "topk"}:
        raise ValueError(f"unsupported semantic sparsification mode: {mode!r}")
    if k < 0:
        raise ValueError("k cannot be negative")
    if not -1.0 <= cosine_threshold <= 1.0:
        raise ValueError("cosine_threshold must be in [-1, 1]")

    selected_files = _normalise_files(files if files is not None else embeddings.keys())
    available = tuple(path for path in selected_files if path in embeddings)
    candidates: dict[Pair, float] = {}
    for left, right in combinations(available, 2):
        score = cosine_similarity(embeddings[left], embeddings[right])
        if score >= cosine_threshold:
            candidates[(left, right)] = score

    if mode == "threshold":
        return dict(sorted(candidates.items()))
    if k == 0:
        return {}
    if mode == "topk":
        ranked = sorted(candidates.items(), key=lambda item: (-item[1], item[0]))
        return dict(sorted(ranked[:k]))

    # Union-kNN: a pair survives if either endpoint selected the other.
    incident: dict[str, list[tuple[str, float, Pair]]] = {path: [] for path in available}
    for pair, score in candidates.items():
        left, right = pair
        incident[left].append((right, score, pair))
        incident[right].append((left, score, pair))
    retained: set[Pair] = set()
    for path in available:
        incident_ranked = sorted(incident[path], key=lambda item: (-item[1], item[0]))
        retained.update(item[2] for item in incident_ranked[:k])
    return {pair: candidates[pair] for pair in sorted(retained)}


@dataclass(frozen=True, slots=True)
class FusionConfig:
    directory_weight: float = 1.0 / 3.0
    relation_weight: float = 1.0 / 3.0
    semantic_weight: float = 1.0 / 3.0
    relation_type_weights: Mapping[str, float] = field(
        default_factory=lambda: {relation_type: 1.0 for relation_type in sorted(DEFAULT_RELATION_TYPES)}
    )
    semantic_mode: str = "knn"
    semantic_k: int = 10
    semantic_cosine_threshold: float = 0.2
    resolution: float = 1.0

    def __post_init__(self) -> None:
        signal_weights = (
            self.directory_weight,
            self.relation_weight,
            self.semantic_weight,
        )
        if any(not math.isfinite(value) or value < 0 for value in signal_weights):
            raise ValueError("fusion weights must be finite and non-negative")
        if not math.isclose(sum(signal_weights), 1.0, abs_tol=1e-9):
            raise ValueError("fusion weights must sum to one")
        if not math.isfinite(self.resolution) or self.resolution <= 0:
            raise ValueError("community resolution must be finite and positive")
        if any(not math.isfinite(value) or value < 0 for value in self.relation_type_weights.values()):
            raise ValueError("relation type weights must be finite and non-negative")
        if set(self.relation_type_weights) != DEFAULT_RELATION_TYPES:
            raise ValueError("relation type weights must exactly cover the six ArchGen ENRE relation types")
        # Validate semantic controls even when no embeddings are supplied.
        if self.semantic_mode not in {"threshold", "knn", "topk"}:
            raise ValueError("semantic_mode must be threshold, knn, or topk")
        if self.semantic_k < 0:
            raise ValueError("semantic_k cannot be negative")
        if not -1.0 <= self.semantic_cosine_threshold <= 1.0:
            raise ValueError("semantic_cosine_threshold must be in [-1, 1]")
        object.__setattr__(self, "relation_type_weights", MappingProxyType(dict(self.relation_type_weights)))


@dataclass(frozen=True, slots=True)
class FusionResult:
    graph: nx.Graph
    directed_relations: Mapping[DirectedPair, float]
    directory_scores: Mapping[Pair, float]
    relation_scores: Mapping[Pair, float]
    semantic_scores: Mapping[Pair, float]
    relation_evidence: tuple[FileRelation, ...] = ()


def build_fusion_graph(
    files: Iterable[str],
    relations: Iterable[FileRelation] = (),
    embeddings: Mapping[str, Sequence[float]] | None = None,
    config: FusionConfig | None = None,
) -> FusionResult:
    """Build the sparse undirected file graph used only for clustering."""

    config = config or FusionConfig()
    paths = _normalise_files(files)
    relation_evidence = canonical_relation_evidence(relations)
    path_set = set(paths)
    if any(relation.source not in path_set or relation.target not in path_set for relation in relation_evidence):
        raise ValueError("relation endpoints must be present in the file graph")
    unexpected_types = {relation.relation_type for relation in relation_evidence}.difference(
        config.relation_type_weights
    )
    if unexpected_types:
        raise ValueError(f"unsupported relation types: {sorted(unexpected_types)}")
    directed = aggregate_directed_relations(relation_evidence, config.relation_type_weights)
    relation_scores = normalize_relation_scores(paths, directed)
    raw_semantic = sparsify_semantic_similarity(
        embeddings or {},
        files=paths,
        mode=config.semantic_mode,
        k=config.semantic_k,
        cosine_threshold=config.semantic_cosine_threshold,
    )
    semantic_scores = {pair: (1.0 + score) / 2.0 for pair, score in sorted(raw_semantic.items())}

    graph = nx.Graph()
    graph.add_nodes_from(paths)
    directory_scores: dict[Pair, float] = {}
    for left, right in combinations(paths, 2):
        pair = (left, right)
        directory = directory_similarity(left, right)
        if directory > 0:
            directory_scores[pair] = directory
        relation = relation_scores.get(pair, 0.0)
        semantic = semantic_scores.get(pair, 0.0)
        fused = (
            config.directory_weight * directory + config.relation_weight * relation + config.semantic_weight * semantic
        )
        if fused > 0:
            graph.add_edge(
                left,
                right,
                weight=fused,
                directory=directory,
                relation=relation,
                semantic=semantic,
            )
    return FusionResult(
        graph=graph,
        directed_relations=MappingProxyType(dict(directed)),
        directory_scores=MappingProxyType(directory_scores),
        relation_scores=MappingProxyType(dict(relation_scores)),
        semantic_scores=MappingProxyType(semantic_scores),
        relation_evidence=relation_evidence,
    )


def recover_communities(graph: nx.Graph, *, resolution: float = 1.0) -> tuple[tuple[str, ...], ...]:
    """Run NetworkX CNM with deterministic behavior for degenerate graphs."""

    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("resolution must be finite and positive")
    nodes = tuple(sorted(str(node) for node in graph.nodes))
    if not nodes:
        return ()
    if len(nodes) == 1:
        return ((nodes[0],),)

    # CNM is undefined for a zero-size graph.  Singleton modules are the only
    # evidence-neutral and stable result for a graph without positive edges.
    positive_edges: list[tuple[str, str, float]] = []
    for left, right, data in graph.edges(data=True):
        weight = _finite_nonnegative(data.get("weight", 1.0), label="fusion edge weight")
        if weight > 0:
            positive_edges.append((str(left), str(right), weight))
    if not positive_edges:
        return tuple((node,) for node in nodes)

    stable_graph = nx.Graph()
    stable_graph.add_nodes_from(nodes)
    for left, right, weight in sorted(positive_edges, key=lambda item: (_ordered_pair(item[0], item[1]), item[2])):
        stable_graph.add_edge(left, right, weight=weight)
    communities = nx.community.greedy_modularity_communities(stable_graph, weight="weight", resolution=resolution)
    normalized = [tuple(sorted(str(node) for node in community)) for community in communities]
    return tuple(sorted(normalized))


def stable_module_id(member_files: Iterable[str], *, length: int = 16) -> str:
    """Derive an order-independent module ID from its exact member path set."""

    if length < 8 or length > 64:
        raise ValueError("module hash length must be between 8 and 64")
    members = _normalise_files(member_files)
    if not members:
        raise ValueError("a module must contain at least one file")
    digest = sha256("\0".join(members).encode("utf-8")).hexdigest()[:length]
    return f"module-{digest}"


def _module_mapping(
    modules: Mapping[str, Iterable[str]] | Iterable[Iterable[str]],
) -> dict[str, tuple[str, ...]]:
    if isinstance(modules, Mapping):
        result = {str(module_id): _normalise_files(files) for module_id, files in modules.items()}
    else:
        result = {}
        for files in modules:
            members = _normalise_files(files)
            result[stable_module_id(members)] = members
    if any(not members for members in result.values()):
        raise ValueError("modules cannot be empty")
    seen: dict[str, str] = {}
    for module_id, members in result.items():
        for path in members:
            if path in seen:
                raise ValueError(f"file belongs to multiple modules: {path}")
            seen[path] = module_id
    return dict(sorted(result.items()))


def aggregate_module_dependencies(
    modules: Mapping[str, Iterable[str]] | Iterable[Iterable[str]],
    directed_relations: Mapping[DirectedPair, float] | Iterable[FileRelation],
    *,
    relation_weights: Mapping[str, float] | None = None,
) -> nx.DiGraph:
    """Aggregate original directed file relations into normalized module edges."""

    module_members = _module_mapping(modules)
    file_to_module = {path: module_id for module_id, members in module_members.items() for path in members}
    if isinstance(directed_relations, Mapping):
        directed = {
            pair: _finite_nonnegative(count, label=f"directed relation count {pair!r}")
            for pair, count in directed_relations.items()
        }
    else:
        directed = aggregate_directed_relations(directed_relations, relation_weights)

    unknown_endpoints = {path for source_target in directed for path in source_target if path not in file_to_module}
    if unknown_endpoints:
        raise ValueError(
            f"directed relations reference files outside the module partition: {sorted(unknown_endpoints)}"
        )

    totals: dict[tuple[str, str], float] = {}
    for (source, target), count in directed.items():
        source_module = file_to_module.get(source)
        target_module = file_to_module.get(target)
        if count <= 0 or source_module is None or target_module is None or source_module == target_module:
            continue
        key = (source_module, target_module)
        totals[key] = _finite_nonnegative(
            totals.get(key, 0.0) + float(count),
            label="aggregated module relation count",
        )

    densities: dict[tuple[str, str], float] = {}
    for (source_module, target_module), total in totals.items():
        denominator = len(module_members[source_module]) * len(module_members[target_module])
        densities[(source_module, target_module)] = _finite_nonnegative(
            total / denominator,
            label="module dependency density",
        )
    maximum = max(densities.values(), default=0.0)

    graph = nx.DiGraph()
    for module_id, members in module_members.items():
        graph.add_node(module_id, member_files=members)
    if maximum > 0:
        for (source, target), density in sorted(densities.items()):
            graph.add_edge(source, target, weight=density / maximum, raw_density=density)
    return graph


def representative_paths(fusion_graph: nx.Graph, member_files: Iterable[str], *, limit: int = 5) -> tuple[str, ...]:
    """Select module-internal weighted-degree representatives stably."""

    if limit < 0:
        raise ValueError("representative limit cannot be negative")
    members = _normalise_files(member_files)
    missing = set(members).difference(str(node) for node in fusion_graph.nodes)
    if missing:
        raise ValueError(f"module members missing from fusion graph: {sorted(missing)}")
    subgraph = fusion_graph.subgraph(members)
    for _left, _right, data in subgraph.edges(data=True):
        _finite_nonnegative(data.get("weight", 1.0), label="fusion edge weight")
    ranked = sorted(
        members,
        key=lambda path: (
            -float(subgraph.degree(path, weight="weight")),
            len(PurePosixPath(path).parts),
            path,
        ),
    )
    return tuple(ranked[:limit])


@dataclass(frozen=True, slots=True)
class RecoveredArchitecture:
    fusion: FusionResult
    module_members: Mapping[str, tuple[str, ...]]
    file_to_module: Mapping[str, str]
    module_graph: nx.DiGraph


def recover_architecture(
    files: Iterable[str],
    relations: Iterable[FileRelation] = (),
    embeddings: Mapping[str, Sequence[float]] | None = None,
    config: FusionConfig | None = None,
) -> RecoveredArchitecture:
    """Execute information fusion, CNM discovery, and directed aggregation."""

    config = config or FusionConfig()
    # Materialize generators once because both fusion and directed aggregation use
    # the same relations.
    materialized_relations = tuple(relations)
    fusion = build_fusion_graph(files, materialized_relations, embeddings, config)
    communities = recover_communities(fusion.graph, resolution=config.resolution)
    module_members = {stable_module_id(community): community for community in communities}
    module_members = dict(sorted(module_members.items()))
    file_to_module = {path: module_id for module_id, members in module_members.items() for path in members}
    module_graph = aggregate_module_dependencies(module_members, fusion.directed_relations)
    return RecoveredArchitecture(
        fusion=fusion,
        module_members=MappingProxyType(module_members),
        file_to_module=MappingProxyType(file_to_module),
        module_graph=module_graph,
    )


__all__ = [
    "FusionConfig",
    "FusionResult",
    "RecoveredArchitecture",
    "DEFAULT_RELATION_TYPES",
    "aggregate_directed_relations",
    "aggregate_module_dependencies",
    "build_fusion_graph",
    "canonical_relation_evidence",
    "cosine_similarity",
    "directory_similarity",
    "normalize_relation_scores",
    "recover_architecture",
    "recover_communities",
    "representative_paths",
    "sparsify_semantic_similarity",
    "stable_module_id",
]
