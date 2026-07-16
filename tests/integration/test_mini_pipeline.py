from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from fixtures.mini_repositories import (  # noqa: E402
    DeterministicTestEmbedder,
    MiniProject,
    RecordingTestGenerator,
    all_canaries,
    create_mini_project,
)

from archgen.coarse import CoarseConfig, retrieve_candidate_scope  # noqa: E402
from archgen.evaluation import evaluate_completion  # noqa: E402
from archgen.methods import METHOD_ORDER, build_method_registry  # noqa: E402
from archgen.pipeline import (  # noqa: E402
    ArchitectureBundle,
    build_architecture_bundle,
    bundle_as_dict,
    bundle_from_dict,
)
from archgen.recovery import FusionConfig  # noqa: E402
from archgen.static_analysis import lexical_relations, safe_source_skeleton  # noqa: E402
from archgen.task_view import (  # noqa: E402
    OpaqueTargetError,
    SharedSafeRepository,
    TaskVisibleRepository,
)
from archgen.types import ArchGenMode, FileRelation  # noqa: E402


class RecordingGenerator(RecordingTestGenerator):
    """Named alias kept local so failure output remains easy to read."""


class _FixtureEvaluator:
    """Evaluator-owned fixture capability; methods never receive its label."""

    def __init__(self, project: MiniProject) -> None:
        self._project = project

    def score(self, prediction):
        if prediction.task_id != self._project.task.task_id:
            raise ValueError("prediction task identity mismatch")
        return evaluate_completion(
            prediction.text,
            self._project.label.groundtruth,
            self._project.task.language,
            prefix=self._project.task.prefix,
        )


def build_safe_bundle(
    project: MiniProject,
) -> tuple[SharedSafeRepository, ArchitectureBundle, tuple[FileRelation, ...]]:
    base = SharedSafeRepository(
        project.repository_root,
        repository=project.repository_name,
        language=project.task.language,
        opaque_paths=(project.task.file_path,),
    )
    skeletons = {
        path: (
            base.path_only_description(path)
            if base.is_opaque(path)
            else safe_source_skeleton(base.language, path, base.read_text(path))
        )
        for path in base.paths()
    }
    lexical = tuple(lexical_relations(base))
    explicit = FileRelation(
        project.ordinary_paths[0],
        project.ordinary_paths[-1],
        "Use",
        2.0,
    )
    relations = (*lexical, explicit)
    embedder = DeterministicTestEmbedder(dimensions=24)
    bundle = build_architecture_bundle(
        base.paths(),
        relations,
        skeletons,
        opaque_paths=base.opaque_paths,
        fusion_config=FusionConfig(
            semantic_mode="knn",
            semantic_k=10,
            semantic_cosine_threshold=0.2,
        ),
        summarize_file=lambda path, skeleton: f"Safe responsibility for {path}: {skeleton}",
        summarize_module=lambda summary_input: summary_input,
        embed_one=lambda text: embedder.embed([text])[0],
        summary_token_budget=2048,
    )
    return base, bundle, relations


class MiniPipelineIntegrationTests(unittest.TestCase):
    def test_python_and_java_safe_pipeline_all_methods_and_modes(self) -> None:
        for language in ("python", "java"):
            with self.subTest(language=language), tempfile.TemporaryDirectory() as temporary:
                project = create_mini_project(Path(temporary), language)
                base, bundle, relations = build_safe_bundle(project)

                self.assertIn(project.task.file_path, base.paths())
                self.assertTrue(base.is_opaque(project.task.file_path))
                with self.assertRaises(OpaqueTargetError):
                    base.read_text(project.task.file_path)
                self.assertEqual(
                    base.path_only_description(project.task.file_path),
                    f"Benchmark target path (content intentionally withheld): {project.task.file_path}",
                )

                view = TaskVisibleRepository(base, project.task)
                self.assertEqual(view.read_text(project.task.file_path), project.task.prefix)
                self.assertNotIn(project.task.file_path, view.non_target_paths())

                self.assertEqual(bundle.opaque_paths, frozenset((project.task.file_path,)))
                self.assertNotIn(project.task.file_path, bundle.file_responsibilities)
                self.assertIn(project.task.file_path, bundle.architecture.file_to_module)
                self.assertTrue(bundle.modules)

                explicit = relations[-1]
                directed = bundle.architecture.fusion.directed_relations
                self.assertIn((explicit.source, explicit.target), directed)
                self.assertNotIn((explicit.target, explicit.source), directed)
                for relation in relations[:-1]:
                    self.assertNotEqual(relation.source, project.task.file_path)
                    self.assertNotEqual(relation.target, project.task.file_path)

                serialized = bundle_as_dict(bundle)
                restored = bundle_from_dict(json.loads(json.dumps(serialized)))
                self.assertEqual(
                    restored.architecture.file_to_module,
                    bundle.architecture.file_to_module,
                )
                self.assertEqual(
                    tuple(module.module_id for module in restored.modules),
                    tuple(module.module_id for module in bundle.modules),
                )

                intent = "complete the computation using the repository service"
                intent_vector = DeterministicTestEmbedder(dimensions=24).embed([intent])[0]
                for ranking_mode in ("semantic", "structural", "hybrid"):
                    with self.subTest(language=language, ranking_mode=ranking_mode):
                        ranked_scope = retrieve_candidate_scope(
                            project.task,
                            bundle.modules,
                            intent_vector,
                            bundle.architecture.module_graph,
                            intent=intent,
                            config=CoarseConfig(
                                ranking_mode=ranking_mode,
                                archgen_mode=ArchGenMode.SCOPE_ONLY,
                            ),
                        )
                        self.assertEqual(ranked_scope.task_id, project.task.task_id)
                        self.assertEqual(
                            ranked_scope.current_module_id,
                            bundle.architecture.file_to_module[project.task.file_path],
                        )
                        self.assertIn(project.task.file_path, ranked_scope.allowed_files)
                        self.assertLessEqual(
                            ranked_scope.external_budget,
                            max(0, len(bundle.modules) - 1),
                        )

                for mode in ArchGenMode:
                    with self.subTest(language=language, mode=mode.value):
                        scope = retrieve_candidate_scope(
                            project.task,
                            bundle.modules,
                            intent_vector,
                            bundle.architecture.module_graph,
                            intent=intent,
                            config=CoarseConfig(archgen_mode=mode),
                        )
                        final_generator = RecordingGenerator(language)
                        draft_generator = RecordingGenerator(language)
                        methods = build_method_registry(
                            generator=final_generator,
                            draft_generator=draft_generator,
                            seed=2026,
                            random_context_tokens=600,
                        )
                        self.assertEqual(tuple(methods), METHOD_ORDER)
                        for name, method in methods.items():
                            prediction = method.run(project.task, view, scope)
                            self.assertEqual(prediction.task_id, project.task.task_id)
                            self.assertEqual(prediction.method, name)
                            self.assertEqual(
                                set(
                                    method.evaluate(
                                        prediction,
                                        _FixtureEvaluator(project),
                                    )
                                ),
                                {"EM", "ES", "ID-Precision", "ID-Recall", "ID-F1"},
                            )
                            haystacks = [
                                prediction.prompt,
                                prediction.text,
                                *(fragment.content for fragment in prediction.evidence),
                            ]
                            for canary in all_canaries(project.task):
                                self.assertTrue(
                                    all(canary not in value for value in haystacks),
                                    f"{name} exposed {canary} in {language}/{mode.value}",
                                )
                            index = getattr(method, "_index", None)
                            if index is not None:
                                self.assertNotIn(project.task.file_path, index.loaded_paths)
                            if name.endswith("+ArchGen"):
                                if mode is ArchGenMode.FULL_ARCHGEN:
                                    self.assertIn("<ARCHGEN>", prediction.prompt)
                                    self.assertIn(intent, prediction.prompt)
                                else:
                                    self.assertNotIn("<ARCHGEN>", prediction.prompt)
                                    self.assertNotIn(intent, prediction.prompt)

                        for call in (*final_generator.calls, *draft_generator.calls):
                            prompt = call["prompt"]
                            for canary in all_canaries(project.task):
                                self.assertNotIn(canary, prompt)

                        metrics = evaluate_completion(
                            "pass" if language == "python" else ";",
                            project.label.groundtruth,
                            language,
                            prefix=project.task.prefix,
                        )
                        self.assertEqual(
                            set(metrics),
                            {"EM", "ES", "ID-Precision", "ID-Recall", "ID-F1"},
                        )


if __name__ == "__main__":
    unittest.main()
