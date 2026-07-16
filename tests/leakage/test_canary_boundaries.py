from __future__ import annotations

import json
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path

import pytest

pytestmark = pytest.mark.leakage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from fixtures.mini_repositories import (  # noqa: E402
    FULL_TARGET_CANARY,
    GROUNDTRUTH_CANARY,
    RIGHT_CONTEXT_CANARY,
    DeterministicTestEmbedder,
    RecordingTestGenerator,
    all_canaries,
    create_mini_project,
)

from archgen.coarse import CoarseConfig, retrieve_candidate_scope  # noqa: E402
from archgen.leakage import LeakageDetected, LeakageGuard  # noqa: E402
from archgen.methods import build_method_registry  # noqa: E402
from archgen.pipeline import build_architecture_bundle, bundle_as_dict  # noqa: E402
from archgen.recovery import FusionConfig  # noqa: E402
from archgen.static_analysis import lexical_relations, safe_source_skeleton  # noqa: E402
from archgen.task_view import SharedSafeRepository, TaskVisibleRepository  # noqa: E402
from archgen.types import ArchGenMode, FileRelation  # noqa: E402


def record_file_summary(inputs: list[str], path: str, skeleton: str) -> str:
    value = f"Responsibility for {path}: {skeleton}"
    inputs.append(value)
    return value


def record_module_summary(inputs: list[str], summary_input: str) -> str:
    inputs.append(summary_input)
    return summary_input


def record_embedding(inputs: list[str], embedder: DeterministicTestEmbedder, text: str) -> list[float]:
    inputs.append(text)
    return embedder.embed([text])[0]


class CanaryLeakageTests(unittest.TestCase):
    def test_target_and_evaluator_canaries_never_cross_method_boundary(self) -> None:
        for language in ("python", "java"):
            with self.subTest(language=language), tempfile.TemporaryDirectory() as temporary:
                project = create_mini_project(Path(temporary), language)
                base = SharedSafeRepository(
                    project.repository_root,
                    repository=project.repository_name,
                    language=language,
                    opaque_paths=(project.task.file_path,),
                )
                skeletons = {
                    path: (
                        base.path_only_description(path)
                        if base.is_opaque(path)
                        else safe_source_skeleton(language, path, base.read_text(path))
                    )
                    for path in base.paths()
                }
                summary_inputs: list[str] = []
                embedding_inputs: list[str] = []
                embedder = DeterministicTestEmbedder(dimensions=16)

                relations = tuple(lexical_relations(base)) + (
                    FileRelation(project.ordinary_paths[0], project.ordinary_paths[-1], "Use"),
                )
                bundle = build_architecture_bundle(
                    base.paths(),
                    relations,
                    skeletons,
                    opaque_paths=base.opaque_paths,
                    fusion_config=FusionConfig(),
                    summarize_file=partial(record_file_summary, summary_inputs),
                    summarize_module=partial(record_module_summary, summary_inputs),
                    embed_one=partial(record_embedding, embedding_inputs, embedder),
                    summary_token_budget=2048,
                )

                guard = LeakageGuard.for_task(
                    project.task,
                    project.label,
                    canaries=(
                        GROUNDTRUTH_CANARY,
                        RIGHT_CONTEXT_CANARY,
                        FULL_TARGET_CANARY,
                    ),
                )
                artifact = bundle_as_dict(bundle)
                guard.audit_object(artifact, location="module_artifact")
                guard.audit_object(skeletons, location="safe_skeletons")
                guard.audit_object(summary_inputs, location="summary_inputs")
                guard.audit_object(embedding_inputs, location="embedding_inputs")
                self.assertNotIn(project.task.file_path, bundle.file_responsibilities)
                target_description = skeletons[project.task.file_path]
                self.assertIn("content intentionally withheld", target_description)

                serialized = json.dumps(
                    {
                        "artifact": artifact,
                        "skeletons": skeletons,
                        "summary_inputs": summary_inputs,
                        "embedding_inputs": embedding_inputs,
                    },
                    ensure_ascii=False,
                    default=str,
                )
                for canary in (GROUNDTRUTH_CANARY, RIGHT_CONTEXT_CANARY, FULL_TARGET_CANARY):
                    self.assertNotIn(canary, serialized)

                intent = "use a safe service API"
                scope = retrieve_candidate_scope(
                    project.task,
                    bundle.modules,
                    embedder.embed([intent])[0],
                    bundle.architecture.module_graph,
                    intent=intent,
                    config=CoarseConfig(archgen_mode=ArchGenMode.FULL_ARCHGEN),
                )
                repository = TaskVisibleRepository(base, project.task)
                final_generator = RecordingTestGenerator(language)
                draft_generator = RecordingTestGenerator(language)
                methods = build_method_registry(
                    generator=final_generator,
                    draft_generator=draft_generator,
                    seed=77,
                )
                for name, method in methods.items():
                    prediction = method.run(project.task, repository, scope)
                    guard.audit_text(prediction.prompt, location=f"{name}:final_prompt")
                    guard.audit_object(
                        [{"path": fragment.path, "content": fragment.content} for fragment in prediction.evidence],
                        location=f"{name}:provider_evidence",
                    )
                    index = getattr(method, "_index", None)
                    if index is not None:
                        self.assertNotIn(
                            project.task.file_path,
                            index.loaded_paths,
                            f"{name} loaded the current target shard",
                        )

                for call in (*final_generator.calls, *draft_generator.calls):
                    guard.audit_text(call["prompt"], location="provider_prompt")
                    for canary in all_canaries(project.task):
                        self.assertNotIn(canary, call["prompt"])

    def test_guard_fails_closed_for_raw_and_whitespace_derived_canaries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = create_mini_project(Path(temporary), "python")
            guard = LeakageGuard.for_task(
                project.task,
                project.label,
                canaries=(FULL_TARGET_CANARY,),
            )
            with self.assertRaises(LeakageDetected):
                guard.audit_text(project.label.groundtruth, location="raw_groundtruth")
            with self.assertRaises(LeakageDetected):
                guard.audit_text(
                    project.label.right_context.replace("_", "_\n"),
                    location="normalized_suffix",
                )
            with self.assertRaises(LeakageDetected):
                guard.audit_text(f"prefix {FULL_TARGET_CANARY} suffix", location="canary")


if __name__ == "__main__":
    unittest.main()
