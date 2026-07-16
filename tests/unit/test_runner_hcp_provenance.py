from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from archgen.config import DatasetConfig, ExperimentConfig, MethodSpec, RuntimeConfig, StaticAnalysisConfig
from archgen.datasets import benchmark_targets, load_crosscodeeval
from archgen.models import DeterministicEmbedder, MockCodeGenerator
from archgen.pipeline import ArchitectureBundle
from archgen.recovery import recover_architecture
from archgen.runner import (
    ExperimentRunner,
    HCPDependencyProvenanceError,
    RunOptions,
    _java_tree_sitter_dependencies,
    validate_experiment,
)
from archgen.task_view import SharedSafeRepository, TaskVisibleRepository
from archgen.timing import SpanRecorder

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from fixtures.mini_repositories import create_mini_project  # noqa: E402


def _formal_java_runner(tmp_path: Path) -> tuple[ExperimentRunner, MethodSpec, Any]:
    project = create_mini_project(tmp_path, "java")
    spec = MethodSpec(
        name="hcp",
        profile="java_enre_tree_sitter",
        fidelity="faithful_port",
        retrieval_top_k=5,
        options={"top_p": 0.1},
    )
    config = ExperimentConfig(
        experiment_name="java-hcp-provenance-test",
        dataset=DatasetConfig(
            language="java",
            task_file=project.task_file.relative_to(tmp_path).as_posix(),
            repositories_root=(tmp_path / "data/repositories").relative_to(tmp_path).as_posix(),
            expected_tasks=1,
        ),
        static_analysis=StaticAnalysisConfig(run_enre=True),
        methods=(spec,),
        runtime=RuntimeConfig(no_api=True, max_cost_usd=0.0),
    )
    runner = ExperimentRunner(config, project_root=tmp_path, options=RunOptions(no_api=True))
    return runner, spec, project


def _opaque_bundle(base: SharedSafeRepository, target_path: str) -> ArchitectureBundle:
    architecture = recover_architecture(base.paths())
    return ArchitectureBundle(
        architecture=architecture,
        modules=(),
        skeletons={},
        file_responsibilities={},
        opaque_paths=frozenset({target_path}),
    )


def test_java_tree_sitter_resolver_uses_import_ast_and_stable_repository_paths() -> None:
    dependencies = _java_tree_sitter_dependencies(
        """
        package app;
        import lib.Service;
        import static lib.Helper.adjust;
        import extra.*;
        public class Target { void incomplete() {
        """,
        (
            "app/Target.java",
            "lib/Service.java",
            "lib/Helper.java",
            "extra/Noise.java",
            "src/main/java/extra/Data.java",
        ),
        target_path="app/Target.java",
    )
    assert dependencies == (
        "extra/Noise.java",
        "lib/Helper.java",
        "lib/Service.java",
        "src/main/java/extra/Data.java",
    )


def test_formal_java_hcp_requires_enre_bundle_then_passes_tree_sitter_provenance(tmp_path: Path) -> None:
    runner, spec, project = _formal_java_runner(tmp_path)
    base = SharedSafeRepository(
        project.repository_root,
        repository=project.repository_name,
        language="java",
        opaque_paths=(project.task.file_path,),
    )
    view = TaskVisibleRepository(base, project.task)
    bundle = _opaque_bundle(base, project.task.file_path)

    with pytest.raises(HCPDependencyProvenanceError, match="verified ENRE architecture bundle"):
        runner._hcp_dependency_inputs(spec, project.task, view, None)
    with pytest.raises(HCPDependencyProvenanceError, match="lacks ENRE provenance"):
        runner._hcp_dependency_inputs(spec, project.task, view, bundle)

    runner._architecture_sources[project.repository_name] = "enre"
    graph, source = runner._hcp_dependency_inputs(spec, project.task, view, bundle)
    assert graph == {project.task.file_path: ("lib/Service.java",)}
    assert source == "tree-sitter-java"
    # The repository contains label/suffix canaries, whereas the capability
    # consumed by the resolver is exactly the safe prefix overlay.
    assert view.read_text(project.task.file_path) == project.task.cursor_prefix

    method = runner._make_method(
        spec,
        MockCodeGenerator("java"),
        DeterministicEmbedder(),
        dependency_graph=graph,
        dependency_source=source,
    )
    evidence = tuple(method.retrieve(project.task, view))
    assert any(fragment.path == "lib/Service.java" and fragment.provider == "hcp_dependency" for fragment in evidence)
    assert method.retrieval_metadata[project.task.task_id]["dependency_source"] == "tree-sitter-java"


def test_formal_java_hcp_validation_rejects_disabled_enre_before_execution(tmp_path: Path) -> None:
    runner, _spec, _project = _formal_java_runner(tmp_path)
    config = runner.config.model_copy(update={"static_analysis": StaticAnalysisConfig(run_enre=False)})
    validation = validate_experiment(config, project_root=tmp_path, options=RunOptions(no_api=True))
    assert "Java HCP faithful_port requires ENRE architecture recovery" in validation["errors"]


def test_validation_only_can_audit_formal_config_without_claiming_no_api_execution(tmp_path: Path) -> None:
    runner, _spec, project = _formal_java_runner(tmp_path)
    validation = validate_experiment(
        runner.config,
        project_root=tmp_path,
        options=RunOptions(no_api=True, validation_only=True),
    )
    assert not any("--no-api execution cannot claim formal fidelity" in error for error in validation["errors"])
    subset = validate_experiment(
        runner.config,
        project_root=tmp_path,
        options=RunOptions(no_api=True, validation_only=True, task_ids=(project.task.task_id,)),
    )
    assert "--task-ids is restricted to smoke/adapted configurations" in subset["errors"]


def test_formal_hcp_offline_prewarm_does_not_claim_dependency_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, spec, project = _formal_java_runner(tmp_path)
    selected = load_crosscodeeval(project.task_file, language="java")
    targets = benchmark_targets(selected)
    captured: list[tuple[object, object]] = []
    original = runner._make_method

    def recording_make_method(
        method_spec: MethodSpec,
        generator: Any,
        embedder: Any,
        dependency_graph: Any = None,
        dependency_source: Any = None,
        baseline_adapters: Any = None,
        shared_shards: Any = None,
        shared_function_shards: Any = None,
        request_metadata: Any = None,
    ) -> Any:
        captured.append((dependency_graph, dependency_source))
        return original(
            method_spec,
            generator,
            embedder,
            dependency_graph=dependency_graph,
            dependency_source=dependency_source,
            baseline_adapters=baseline_adapters,
            shared_shards=shared_shards,
            shared_function_shards=shared_function_shards,
            request_metadata=request_metadata,
        )

    monkeypatch.setattr(runner, "_make_method", recording_make_method)
    runner._prepare_method_offline(
        spec,
        selected,
        targets,
        tmp_path / "offline-run",
        SpanRecorder(strict_names=True),
        "offline-test",
    )
    assert captured
    assert all(graph is None and source is None for graph, source in captured)
