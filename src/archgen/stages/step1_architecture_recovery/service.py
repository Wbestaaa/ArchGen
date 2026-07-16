"""Stage 1 service: safe file abstraction and architecture recovery."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType

from ...recovery import FusionConfig, recover_architecture
from ...types import FileRelation
from ..contracts import ArchitectureRecoveryOutput, EmbedOne, FileSummarizer


def run_architecture_recovery(
    files: Sequence[str],
    relations: Sequence[FileRelation],
    skeletons: Mapping[str, str],
    *,
    opaque_paths: frozenset[str],
    fusion_config: FusionConfig,
    summarize_file: FileSummarizer,
    embed_one: EmbedOne,
) -> ArchitectureRecoveryOutput:
    """Recover the shared architecture without reading opaque target content."""

    normalized_files = tuple(
        sorted({FileRelation(path, path, "path", 0.0).source for path in files})
    )
    normalized_opaque = frozenset(
        FileRelation(path, path, "path", 0.0).source for path in opaque_paths
    )
    unknown_opaque = normalized_opaque.difference(normalized_files)
    if unknown_opaque:
        raise ValueError(f"opaque paths are not repository files: {sorted(unknown_opaque)}")

    unsafe_relations = [
        relation
        for relation in relations
        if relation.source in normalized_opaque or relation.target in normalized_opaque
    ]
    if unsafe_relations:
        raise ValueError(
            "shared architecture cannot consume relations touching opaque benchmark targets"
        )
    external_relations = [
        relation
        for relation in relations
        if relation.source not in normalized_files or relation.target not in normalized_files
    ]
    if external_relations:
        raise ValueError("file relations must resolve to files in the repository view")

    safe_skeletons = {
        path: (
            f"Benchmark target path (content intentionally withheld): {path}"
            if path in normalized_opaque
            else str(skeletons.get(path, ""))
        )
        for path in normalized_files
    }
    responsibilities: dict[str, str] = {}
    embeddings: dict[str, Sequence[float]] = {}
    for path in normalized_files:
        if path in normalized_opaque:
            continue
        skeleton = safe_skeletons[path]
        summary = summarize_file(path, skeleton).strip()
        responsibilities[path] = summary
        if summary:
            vector = tuple(float(value) for value in embed_one(summary))
            if any(not math.isfinite(value) for value in vector):
                raise ValueError("file embedding contains non-finite values")
            embeddings[path] = vector

    architecture = recover_architecture(
        normalized_files,
        relations,
        embeddings,
        fusion_config,
    )
    return ArchitectureRecoveryOutput(
        architecture=architecture,
        skeletons=MappingProxyType(safe_skeletons),
        file_responsibilities=MappingProxyType(responsibilities),
        opaque_paths=normalized_opaque,
    )


__all__ = ["run_architecture_recovery"]
