from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, get_type_hints

from archgen.coarse import CoarseConfig
from archgen.indexing import build_module_index
from archgen.pipeline import (
    ArchitectureBundle,
    build_architecture_bundle,
    bundle_as_dict,
    coarse_scope,
    select_related_modules,
)
from archgen.recovery import FusionConfig, recover_architecture
from archgen.stages import (
    STAGE_DEFINITIONS,
    ArchitectureRecoveryOutput,
    ModuleIndexBundle,
    ModuleIndexOutput,
    StageId,
)
from archgen.stages.step1_architecture_recovery import run_architecture_recovery
from archgen.stages.step2_module_indexing import run_module_indexing
from archgen.stages.step3_coarse_retrieval import (
    run_coarse_retrieval,
)
from archgen.stages.step3_coarse_retrieval import (
    select_related_modules as stage_select_related_modules,
)
from archgen.types import CandidateScope, CompletionTask, FileRelation

FILES = ("pkg/a.py", "pkg/b.py", "target.py")
RELATIONS = (FileRelation("pkg/a.py", "pkg/b.py", "Use", 2.0),)
SKELETONS = {
    "pkg/a.py": "Path: pkg/a.py\nFunction: alpha",
    "pkg/b.py": "Path: pkg/b.py\nFunction: beta",
    "target.py": "MUST_NOT_SURVIVE_OPAQUE_MASKING",
}
OPAQUE_PATHS = frozenset(("target.py",))
FUSION_CONFIG = FusionConfig(semantic_mode="knn", semantic_k=10)


def _summarize_file(path: str, skeleton: str) -> str:
    return f"responsibility:{path}:{skeleton}"


def _summarize_module(summary_input: str) -> str:
    return summary_input


def _embed_one(text: str) -> tuple[float, float, float]:
    checksum = sum(text.encode("utf-8"))
    return (float(checksum % 7), float(checksum % 11), float(checksum % 13))


def _legacy_bundle(
    files: Sequence[str],
    relations: Sequence[FileRelation],
    skeletons: Mapping[str, str],
    *,
    opaque_paths: frozenset[str],
    fusion_config: FusionConfig,
    summarize_file: Callable[[str, str], str],
    summarize_module: Callable[[str], str],
    embed_one: Callable[[str], Sequence[float]],
    summary_token_budget: int,
) -> ArchitectureBundle:
    """The pre-refactor composition retained here as a byte-level oracle."""

    normalized_files = tuple(
        sorted({FileRelation(path, path, "path", 0.0).source for path in files})
    )
    normalized_opaque = frozenset(
        FileRelation(path, path, "path", 0.0).source for path in opaque_paths
    )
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
        summary = summarize_file(path, safe_skeletons[path]).strip()
        responsibilities[path] = summary
        if summary:
            embeddings[path] = tuple(float(value) for value in embed_one(summary))
    architecture = recover_architecture(
        normalized_files,
        relations,
        embeddings,
        fusion_config,
    )
    modules = build_module_index(
        architecture.module_members,
        architecture.fusion.graph,
        architecture.module_graph,
        responsibilities,
        summarize=summarize_module,
        embed=embed_one,
        token_budget=summary_token_budget,
    )
    return ArchitectureBundle(
        architecture=architecture,
        modules=modules,
        skeletons=MappingProxyType(safe_skeletons),
        file_responsibilities=MappingProxyType(responsibilities),
        opaque_paths=normalized_opaque,
    )


def _artifact_bytes(bundle: ArchitectureBundle) -> bytes:
    return (
        json.dumps(
            bundle_as_dict(bundle),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=str,
        )
        + "\n"
    ).encode("utf-8")


def test_pipeline_delegation_preserves_architecture_artifact_bytes() -> None:
    expected = _legacy_bundle(
        FILES,
        RELATIONS,
        SKELETONS,
        opaque_paths=OPAQUE_PATHS,
        fusion_config=FUSION_CONFIG,
        summarize_file=_summarize_file,
        summarize_module=_summarize_module,
        embed_one=_embed_one,
        summary_token_budget=2048,
    )
    actual = build_architecture_bundle(
        FILES,
        RELATIONS,
        SKELETONS,
        opaque_paths=OPAQUE_PATHS,
        fusion_config=FUSION_CONFIG,
        summarize_file=_summarize_file,
        summarize_module=_summarize_module,
        embed_one=_embed_one,
        summary_token_budget=2048,
    )

    assert _artifact_bytes(actual) == _artifact_bytes(expected)
    assert actual.skeletons["target.py"] == (
        "Benchmark target path (content intentionally withheld): target.py"
    )
    assert "target.py" not in actual.file_responsibilities


def test_explicit_stage_chain_matches_pipeline_contracts() -> None:
    recovery = run_architecture_recovery(
        FILES,
        RELATIONS,
        SKELETONS,
        opaque_paths=OPAQUE_PATHS,
        fusion_config=FUSION_CONFIG,
        summarize_file=_summarize_file,
        embed_one=_embed_one,
    )
    indexed = run_module_indexing(
        recovery,
        summarize_module=_summarize_module,
        embed_one=_embed_one,
        summary_token_budget=2048,
    )

    assert isinstance(recovery, ArchitectureRecoveryOutput)
    assert isinstance(indexed, ModuleIndexOutput)
    assert isinstance(indexed, ModuleIndexBundle)
    task = CompletionTask("task-1", "repo", "python", "target.py", "value = ")
    intent = "complete the target using neighboring modules"
    intent_embedding = _embed_one(intent)
    config = CoarseConfig(budget_mode="fixed", fixed_k=2)
    stage_scope = run_coarse_retrieval(
        task,
        indexed,
        intent=intent,
        intent_embedding=intent_embedding,
        config=config,
    )
    compatibility_bundle = ArchitectureBundle(
        architecture=indexed.architecture,
        modules=indexed.modules,
        skeletons=indexed.skeletons,
        file_responsibilities=indexed.file_responsibilities,
        opaque_paths=indexed.opaque_paths,
    )

    assert isinstance(stage_scope, CandidateScope)
    assert stage_scope == coarse_scope(
        task,
        compatibility_bundle,
        intent=intent,
        intent_embedding=intent_embedding,
        config=config,
    )
    current_id = indexed.architecture.file_to_module[task.file_path]
    assert stage_select_related_modules(indexed, current_id) == select_related_modules(
        compatibility_bundle,
        current_id,
    )


def test_stage_registry_is_complete_ordered_and_evaluator_free() -> None:
    assert tuple(definition.order for definition in STAGE_DEFINITIONS) == (1, 2, 3, 4, 5)
    assert tuple(definition.stage_id for definition in STAGE_DEFINITIONS) == tuple(StageId)
    assert STAGE_DEFINITIONS[-1].output_contract == "Prediction"

    functions = (
        run_architecture_recovery,
        run_module_indexing,
        run_coarse_retrieval,
        stage_select_related_modules,
    )
    forbidden = {"evaluation_label", "groundtruth", "right_context", "suffix"}
    for function in functions:
        assert forbidden.isdisjoint(inspect.signature(function).parameters)
        rendered_hints = repr(get_type_hints(function))
        assert "EvaluationLabel" not in rendered_hints

    module_globals: list[Mapping[str, Any]] = [
        inspect.getmodule(function).__dict__  # type: ignore[union-attr]
        for function in functions
    ]
    assert all("EvaluationLabel" not in namespace for namespace in module_globals)
