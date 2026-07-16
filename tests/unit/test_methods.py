from __future__ import annotations

import sys
import unittest
from inspect import signature
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from archgen.evaluation import evaluate_completion  # noqa: E402
from archgen.fine_retrieval import FineIndex, function_records  # noqa: E402
from archgen.methods import (  # noqa: E402
    METHOD_ORDER,
    HCPMethod,
    InferComMethod,
    InFileOnlyMethod,
    ReACCArchGenMethod,
    ReACCMethod,
    ZeroShotMethod,
    build_method_registry,
)
from archgen.prompts import postprocess_code_only  # noqa: E402
from archgen.protocols import CompletionMethod  # noqa: E402
from archgen.types import (  # noqa: E402
    ArchGenMode,
    CandidateModule,
    CandidateScope,
    CompletionTask,
    Prediction,
)

CANARY = "RIGHT_CONTEXT_CANARY_7f3996"


class TrackingRepository:
    def __init__(self, files: dict[str, str]) -> None:
        self.root = ROOT
        self.files = files
        self.reads: list[str] = []

    def paths(self) -> tuple[str, ...]:
        return tuple(sorted(self.files))

    def read_text(self, path: str) -> str:
        self.reads.append(path)
        return self.files[path]


class RecordingGenerator:
    model_id = "mock/recording"

    def __init__(self, response: str = "```python\nreturn result\n```") -> None:
        self.response = response
        self.calls: list[tuple[str, dict[str, object]]] = []

    def generate(self, prompt: str, *, request_metadata=None) -> str:
        self.calls.append((prompt, dict(request_metadata or {})))
        return self.response


class KeywordEmbedder:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id

    def embed(self, texts):
        return [
            [
                float(text.lower().count("useful")),
                float(text.lower().count("noise")),
                1.0,
            ]
            for text in texts
        ]


class OfficialReACCSparseArtifact:
    backend_id = "beir-elasticsearch-bm25"
    source_revision = "5d998ffdf5599cbd1ed36bf56adeadb573eb8c78"

    def score(self, query, chunks):
        query_terms = set(query.lower().split())
        return [float(sum(term in chunk.normalized_content.lower() for term in query_terms)) for chunk in chunks]

    def returned_indices(self, query, chunks, candidate_depth):
        scores = self.score(query, chunks)
        return sorted(range(len(chunks)), key=lambda index: (-scores[index], chunks[index].path))[
            :candidate_depth
        ]

class OfficialReACCDenseArtifact:
    backend_id = "faiss-index-flat-ip-max8"
    model_id = "microsoft/reacc-py-retriever"
    source_revision = "5d998ffdf5599cbd1ed36bf56adeadb573eb8c78"
    vector_count = 8

    def score(self, query, chunks):
        query_terms = set(query.lower().split())
        return [float(sum(term in chunk.normalized_content.lower() for term in query_terms)) for chunk in chunks]

    def returned_indices(self, query, chunks, vector_limit):
        scores = self.score(query, chunks)
        return sorted(range(len(chunks)), key=lambda index: (-scores[index], chunks[index].path))[:vector_limit]


class OfficialInferComSummaryArtifact:
    model_id = "InferCom/Llama3-function-summary-artifact"
    source_revision = "423e8c63ce16ca7122f27bc8a03659b4ccfa268d"

    def function_summary(self, record):
        return f"API function {record.qualified_name}"

    def summarize_query(self, task_id, code):
        return f"{task_id} API intent {code}"


def task(
    prefix: str = "from pkg.helper import useful\nvalue = useful(",
    *,
    cursor_prefix: str | None = None,
) -> CompletionTask:
    complete_prefix = prefix if cursor_prefix is None else cursor_prefix
    return CompletionTask(
        task_id="task-001",
        repository="fixture",
        language="python",
        file_path="src/target.py",
        prefix=prefix,
        cursor_prefix=complete_prefix,
    )


def scope(mode: ArchGenMode, allowed: tuple[str, ...] = ("src/a.py", "src/b.py")) -> CandidateScope:
    return CandidateScope(
        task_id="task-001",
        current_module_id="module-current-secret",
        modules=(
            CandidateModule(
                module_id="module-current-secret",
                score=1.0,
                semantic_score=1.0,
                structural_score=1.0,
                member_files=allowed,
                summary="ARCHITECTURE_SUMMARY_SECRET",
                is_current=True,
            ),
        ),
        allowed_files=allowed,
        intent="INTENT_SECRET useful factory",
        external_budget=2,
        mode=mode,
    )


class MethodProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        useful = "def useful(value):\n    return value\n"
        self.repository = TrackingRepository(
            {
                "src/target.py": task().prefix + CANARY,
                "src/a.py": useful + " ".join(f"token{i}" for i in range(340)),
                "src/b.py": "def unrelated():\n    return None\n",
            }
        )

    def test_registry_has_locked_order_and_protocol(self) -> None:
        registry = build_method_registry()
        self.assertEqual(tuple(registry), METHOD_ORDER)
        for method in registry.values():
            self.assertIsInstance(method, CompletionMethod)

    def test_all_methods_never_load_target_shard_or_emit_canary(self) -> None:
        final_generator = RecordingGenerator()
        draft_generator = RecordingGenerator("useful(value)")
        registry = build_method_registry(
            generator=final_generator,
            draft_generator=draft_generator,
            seed=9,
        )
        current_task = task()
        candidate_scope = scope(ArchGenMode.SCOPE_ONLY)
        for method in registry.values():
            prediction = method.run(current_task, self.repository, candidate_scope)
            self.assertNotIn(CANARY, prediction.prompt, method.name)
            self.assertNotIn(CANARY, prediction.text, method.name)
            self.assertTrue(all(CANARY not in fragment.content for fragment in prediction.evidence))
        self.assertNotIn(current_task.file_path, self.repository.reads)
        self.assertTrue(final_generator.calls)
        self.assertTrue(draft_generator.calls)

    def test_random_all_is_seeded_and_without_replacement(self) -> None:
        one = build_method_registry(seed=17, random_context_tokens=1_000)["Random-All"]
        two = build_method_registry(seed=17, random_context_tokens=1_000)["Random-All"]
        first = tuple(one.retrieve(task(), self.repository))
        second = tuple(two.retrieve(task(), self.repository))
        first_keys = tuple((item.path, item.metadata["chunk_index"]) for item in first)
        second_keys = tuple((item.path, item.metadata["chunk_index"]) for item in second)
        self.assertEqual(first_keys, second_keys)
        self.assertEqual(len(first_keys), len(set(first_keys)))
        self.assertNotIn("src/target.py", self.repository.reads)

    def test_random_all_packs_seeded_blocks_by_context_budget(self) -> None:
        repository = TrackingRepository(
            {
                "src/target.py": task().prefix + CANARY,
                "src/a.py": "a1 a2 a3 a4",
                "src/b.py": "b1 b2 b3 b4",
            }
        )
        method = build_method_registry(
            seed=23,
            chunk_size=2,
            random_context_tokens=4,
            token_counter=lambda text: len(text.split()),
        )["Random-All"]
        evidence = tuple(method.retrieve(task(), repository))
        self.assertEqual(len(evidence), 2)
        self.assertEqual(sum(item.metadata["block_tokens"] for item in evidence), 4)
        self.assertEqual(len({(item.path, item.metadata["chunk_index"]) for item in evidence}), 2)
        self.assertTrue(all(len(item.content.split()) <= 2 for item in evidence))
        self.assertEqual(method.retrieval_metadata["task-001"]["context_token_budget"], 4)
        self.assertEqual(method.retrieval_metadata["task-001"]["chunk_tokens"], 2)

    def test_zero_shot_and_infile_use_distinct_prefix_capabilities(self) -> None:
        current = task("value = useful(", cursor_prefix="HEADER_ONLY_FOR_INFILE\nvalue = useful(")
        zero_prompt = ZeroShotMethod().construct_prompt(current, ())
        infile = InFileOnlyMethod()
        evidence = tuple(infile.retrieve(current, self.repository))
        infile_prompt = infile.construct_prompt(current, evidence)
        self.assertNotIn("HEADER_ONLY_FOR_INFILE", zero_prompt)
        self.assertIn("HEADER_ONLY_FOR_INFILE", infile_prompt)
        self.assertEqual(evidence[0].content, current.cursor_prefix)
        self.assertEqual(evidence[0].metadata["prefix_view"], "cursor_prefix")

    def test_infile_fails_closed_without_complete_cursor_prefix(self) -> None:
        current = CompletionTask(
            task_id="missing-prefix",
            repository="fixture",
            language="python",
            file_path="src/target.py",
            prefix="value = useful(",
        )
        with self.assertRaisesRegex(ValueError, "complete cursor prefix is unavailable"):
            InFileOnlyMethod().retrieve(current, self.repository)

    def test_method_spec_controls_reach_retrievers(self) -> None:
        registry = build_method_registry(
            chunk_size=17,
            random_context_tokens=123,
            infercom_per_channel=2,
            hcp_top_k=3,
            hcp_top_p=0.25,
        )
        self.assertEqual(registry["Random-All"].chunk_size, 17)
        self.assertEqual(registry["Random-All"].context_token_budget, 123)
        self.assertEqual(registry["InferCom"].per_channel, 2)
        self.assertEqual(registry["HCP"].top_k, 3)
        self.assertEqual(registry["HCP"].top_p, 0.25)

    def test_reacc_returns_primary_and_same_file_continuation(self) -> None:
        query = "needle " * 20
        repository = TrackingRepository(
            {
                "src/target.py": query + CANARY,
                "src/match.py": ("needle " * 300) + ("continuation " * 300),
                "src/noise.py": "noise " * 300,
            }
        )
        evidence = tuple(ReACCMethod().retrieve(task(query), repository))
        self.assertEqual(len(evidence), 2)
        self.assertEqual(evidence[0].path, "src/match.py")
        self.assertEqual(evidence[0].metadata["role"], "primary")
        self.assertEqual(evidence[1].metadata["role"], "continuation")
        self.assertEqual(evidence[1].metadata["chunk_index"], evidence[0].metadata["chunk_index"] + 1)
        self.assertNotIn("\n", evidence[0].content)
        self.assertEqual(evidence[0].metadata["chunk_serialization"], "official_whitespace_join")
        self.assertNotIn("src/target.py", repository.reads)

    def test_reacc_upstream_fails_closed_without_exact_score_artifacts(self) -> None:
        method = ReACCMethod(profile="upstream")
        with self.assertRaisesRegex(RuntimeError, "exact official dense"):
            method.retrieve(task(), self.repository)

    def test_reacc_upstream_runs_with_locked_score_artifact_adapters(self) -> None:
        method = ReACCMethod(
            profile="upstream",
            dense_adapter=OfficialReACCDenseArtifact(),
            sparse_adapter=OfficialReACCSparseArtifact(),
        )
        evidence = tuple(method.retrieve(task(), self.repository))
        self.assertTrue(evidence)
        self.assertTrue(all(item.metadata["fidelity"] == "upstream" for item in evidence))
        self.assertEqual(method.retrieval_metadata["task-001"]["dense_vector_candidate_limit"], 100)
        self.assertEqual(method.retrieval_metadata["task-001"]["sparse_candidate_limit"], 1000)

    def test_infercom_runs_draft_then_two_top_four_channels(self) -> None:
        files = {"src/target.py": task().prefix + CANARY}
        files.update({f"src/api_{index}.py": f"def useful_{index}(value):\n    return value\n" for index in range(6)})
        repository = TrackingRepository(files)
        draft = RecordingGenerator("useful_3(value)")
        method = InferComMethod(draft_generator=draft, per_channel=4)
        evidence = tuple(method.retrieve(task(), repository))
        self.assertEqual(len(draft.calls), 1)
        self.assertEqual(sum(item.provider == "infercom_uer" for item in evidence), 4)
        self.assertEqual(sum(item.provider == "infercom_fsr" for item in evidence), 4)
        self.assertEqual(method.retrieval_metadata["task-001"]["draft"], "useful_3(value)")
        self.assertTrue(all(item.metadata["retrieval_unit"] == "function_api_record" for item in evidence))
        self.assertTrue(all("function_id" in item.metadata for item in evidence))
        self.assertTrue(all("return value" not in item.content for item in evidence))
        self.assertNotIn("src/target.py", repository.reads)

    def test_infercom_upstream_fails_closed_without_summary_database(self) -> None:
        method = InferComMethod(
            profile="upstream",
            draft_generator=RecordingGenerator("useful(value)"),
            embedder=KeywordEmbedder("microsoft/unixcoder-base"),
        )
        with self.assertRaisesRegex(RuntimeError, "configured offline Llama"):
            method.retrieve(task(), self.repository)

    def test_infercom_upstream_runs_with_locked_summary_artifact_adapter(self) -> None:
        method = InferComMethod(
            profile="upstream",
            draft_generator=RecordingGenerator("useful(value)"),
            embedder=KeywordEmbedder("microsoft/unixcoder-base"),
            summary_adapter=OfficialInferComSummaryArtifact(),
        )
        evidence = tuple(method.retrieve(task(), self.repository))
        self.assertTrue(evidence)
        self.assertTrue(all(item.metadata["fidelity"] == "upstream" for item in evidence))
        self.assertEqual(
            method.retrieval_metadata["task-001"]["summary_artifact_model_id"],
            "InferCom/Llama3-function-summary-artifact",
        )

    def test_hcp_dependency_ranking_compression_and_fidelity(self) -> None:
        repository = TrackingRepository(
            {
                "src/target.py": task().prefix + CANARY,
                "pkg/helper.py": "def useful(value):\n    internal = value + 1\n    return internal\n",
                "pkg/noise.py": "def noise():\n    return 0\n",
            }
        )
        method = HCPMethod(profile="adapted", top_k=1, top_p=0.1)
        evidence = tuple(method.retrieve(task(), repository))
        self.assertEqual(len(evidence), 2)
        dependency = next(item for item in evidence if item.metadata["direct_dependency"])
        candidate = next(item for item in evidence if not item.metadata["direct_dependency"])
        self.assertEqual(dependency.path, "pkg/helper.py")
        self.assertEqual(dependency.provider, "hcp_dependency")
        self.assertEqual(candidate.path, "pkg/noise.py")
        self.assertTrue(all(item.metadata["hierarchically_compressed"] for item in evidence))
        self.assertTrue(all(item.metadata["selection_unit"] == "function" for item in evidence))
        self.assertTrue(all(item.metadata["fidelity"] == "adapted" for item in evidence))
        self.assertEqual(
            method.retrieval_metadata["task-001"]["dependency_source"],
            "safe_prefix_tree_sitter_import_resolution",
        )
        self.assertNotIn("src/target.py", repository.reads)

    def test_hcp_top_k_and_top_p_select_functions_not_files_or_chunks(self) -> None:
        repository = TrackingRepository(
            {
                "src/target.py": "result = useful(" + CANARY,
                "pkg/a.py": (
                    "def useful_one():\n    return 1\n\ndef useful_two():\n    return 2\n\ndef other():\n    return 3\n"
                ),
                "pkg/b.py": "def noise():\n    return 0\n",
            }
        )
        evidence = tuple(
            HCPMethod(profile="adapted", top_k=1, top_p=1.0).retrieve(task("result = useful("), repository)
        )
        selected = [entry for item in evidence for entry in item.metadata["selected_functions"]]
        self.assertEqual(sum(entry["role"] == "high" for entry in selected), 1)
        self.assertEqual(sum(entry["role"] == "medium" for entry in selected), 3)
        self.assertTrue(all("selected_chunks" not in item.metadata for item in evidence))
        self.assertIn("# Omitting the implementation details", "\n".join(item.content for item in evidence))

    def test_hcp_upstream_profile_requires_distinct_embedding_service(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "text-embedding-ada-002"):
            HCPMethod(profile="upstream").retrieve(task(), self.repository)

    def test_hcp_java_formal_profile_rejects_unverified_dependency_mapping(self) -> None:
        java_task = CompletionTask(
            task_id="java-task",
            repository="fixture",
            language="java",
            file_path="src/Target.java",
            prefix="import pkg.Helper;\nclass Target { void run() { Helper.",
            cursor_prefix="import pkg.Helper;\nclass Target { void run() { Helper.",
        )
        repository = TrackingRepository(
            {
                "src/Target.java": java_task.prefix + CANARY,
                "pkg/Helper.java": "package pkg; class Helper { static void useful() {} }",
            }
        )
        method = HCPMethod(
            profile="faithful_port",
            dependency_graph={"src/Target.java": ("pkg/Helper.java",)},
        )
        with self.assertRaisesRegex(RuntimeError, "explicit tree-sitter/ENRE provenance"):
            method.retrieve(java_task, repository)

    def test_python_and_java_function_indexes_are_target_excluding(self) -> None:
        python_repository = TrackingRepository(
            {
                "src/target.py": task().prefix + CANARY,
                "src/api.py": "class API:\n    @staticmethod\n    def useful(value: int):\n        return value\n",
            }
        )
        python_records = function_records(
            FineIndex.from_repository(python_repository),
            language="python",
            target_path="src/target.py",
        )
        self.assertEqual([record.qualified_name for record in python_records], ["API.useful"])
        self.assertEqual(python_records[0].parser_backend, "tree-sitter-python")
        self.assertNotIn("src/target.py", python_repository.reads)

        java_repository = TrackingRepository(
            {
                "src/Target.java": "class Target { void leaked() { " + CANARY + " } }",
                "src/API.java": 'class API { static String useful(int value) { return "x"; } }',
            }
        )
        java_records = function_records(
            FineIndex.from_repository(java_repository),
            language="java",
            target_path="src/Target.java",
        )
        self.assertEqual([record.qualified_name for record in java_records], ["API.useful"])
        self.assertEqual(java_records[0].parser_backend, "tree-sitter-java")
        self.assertNotIn("src/Target.java", java_repository.reads)

    def test_archgen_scope_restricts_only_augmented_retriever(self) -> None:
        query = "needle " * 10
        repository = TrackingRepository(
            {
                "src/target.py": query + CANARY,
                "src/a.py": "needle " * 300,
                "src/b.py": "unrelated " * 300,
            }
        )
        restricted = scope(ArchGenMode.SCOPE_ONLY, allowed=("src/b.py",))
        baseline = tuple(ReACCMethod().retrieve(task(query), repository, restricted))
        augmented = tuple(ReACCArchGenMethod().retrieve(task(query), repository, restricted))
        self.assertEqual(baseline[0].path, "src/a.py")
        self.assertEqual(augmented[0].path, "src/b.py")

    def test_augmented_method_fails_closed_without_scope(self) -> None:
        with self.assertRaisesRegex(ValueError, "CandidateScope"):
            ReACCArchGenMethod().retrieve(task(), self.repository)

    def test_archgen_modes_isolate_final_prompt(self) -> None:
        method = ReACCArchGenMethod()
        current_task = task()
        scope_only_prompt = method.construct_prompt(current_task, (), scope(ArchGenMode.SCOPE_ONLY))
        scope_intent_prompt = method.construct_prompt(current_task, (), scope(ArchGenMode.SCOPE_INTENT))
        full_prompt = method.construct_prompt(current_task, (), scope(ArchGenMode.FULL_ARCHGEN))
        for prompt in (scope_only_prompt, scope_intent_prompt):
            self.assertNotIn("INTENT_SECRET", prompt)
            self.assertNotIn("module-current-secret", prompt)
            self.assertNotIn("ARCHITECTURE_SUMMARY_SECRET", prompt)
        self.assertIn("INTENT_SECRET", full_prompt)
        self.assertIn("module-current-secret", full_prompt)
        self.assertIn("ARCHITECTURE_SUMMARY_SECRET", full_prompt)

        # With identical evidence, scope-only +ArchGen keeps the baseline final
        # prompt byte-for-byte identical; only candidate visibility may differ.
        baseline_prompt = ReACCMethod().construct_prompt(current_task, (), scope(ArchGenMode.FULL_ARCHGEN))
        self.assertEqual(scope_only_prompt, baseline_prompt)

    def test_code_only_postprocessing(self) -> None:
        self.assertEqual(postprocess_code_only("```java\nreturn value;\n```"), "return value;")
        self.assertEqual(postprocess_code_only("Answer:\n    return value"), "    return value")

    def test_method_evaluate_uses_official_metric_keys(self) -> None:
        prediction = Prediction(task_id="task-001", method="ReACC", text="return value")

        class EvaluatorCapability:
            @staticmethod
            def score(value: Prediction):
                return evaluate_completion(value.text, "return value", "python")

        metrics = ReACCMethod().evaluate(prediction, EvaluatorCapability())
        self.assertEqual(
            set(metrics),
            {"EM", "ES", "ID-Precision", "ID-Recall", "ID-F1"},
        )
        self.assertNotIn("reference", signature(ReACCMethod.evaluate).parameters)
        self.assertNotIn("groundtruth", signature(ReACCMethod.evaluate).parameters)


if __name__ == "__main__":
    unittest.main()
