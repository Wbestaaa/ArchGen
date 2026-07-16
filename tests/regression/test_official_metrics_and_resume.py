from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pytest

pytestmark = pytest.mark.regression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from fixtures.mini_repositories import create_mini_project  # noqa: E402

from archgen.artifacts import RequestLedger, fingerprint  # noqa: E402
from archgen.datasets import load_crosscodeeval  # noqa: E402
from archgen.evaluation import CCEVAL_COMMIT, evaluate_completion  # noqa: E402
from archgen.methods import RandomAllMethod, ZeroShotMethod  # noqa: E402
from archgen.task_view import SharedSafeRepository, TaskVisibleRepository  # noqa: E402


class OfficialMetricsAndResumeRegressionTests(unittest.TestCase):
    def test_pinned_official_metric_cases(self) -> None:
        fixture = ROOT / "tests" / "fixtures" / "official_metric_cases.json"
        cases = json.loads(fixture.read_text(encoding="utf-8"))
        self.assertEqual(CCEVAL_COMMIT, "40c68d2b7ca2a8eae95d901ac80e6a540a84a53d")
        for case in cases:
            with self.subTest(case=case["name"]):
                actual = evaluate_completion(
                    case["prediction"],
                    case["reference"],
                    case["language"],
                    postprocess_prediction=case["postprocess_prediction"],
                    use_tree_sitter=False,
                )
                self.assertEqual(set(actual), set(case["expected"]))
                for name, expected in case["expected"].items():
                    self.assertAlmostEqual(actual[name], expected)

    def test_random_all_repeats_exactly_for_the_same_seed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = create_mini_project(Path(temporary), "python")
            base = SharedSafeRepository(
                project.repository_root,
                repository=project.repository_name,
                language="python",
                opaque_paths=(project.task.file_path,),
            )
            view = TaskVisibleRepository(base, project.task)
            first = RandomAllMethod(seed=314159, context_token_budget=1_200)
            second = RandomAllMethod(seed=314159, context_token_budget=1_200)
            first_evidence = tuple(first.retrieve(project.task, view))
            second_evidence = tuple(second.retrieve(project.task, view))
            first_identity = tuple((item.path, item.metadata["chunk_index"], item.content) for item in first_evidence)
            second_identity = tuple((item.path, item.metadata["chunk_index"], item.content) for item in second_evidence)
            self.assertEqual(first_identity, second_identity)
            self.assertEqual(len(first_identity), len(set(first_identity)))

    def test_successful_request_fingerprint_is_returned_without_duplicate_call(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            ledger_path = Path(temporary) / "requests.jsonl"
            ledger = RequestLedger(ledger_path)
            prompt = "complete safe code"
            metadata = {"task_id": "resume-task", "stage": "final"}
            request_fingerprint = fingerprint(
                "deepseek-v4-pro",
                prompt,
                metadata,
                {
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "max_tokens": 32,
                    "thinking": "disabled",
                },
            )
            ledger.append(
                {
                    "request_fingerprint": request_fingerprint,
                    "status": "success",
                    "model_id": "deepseek-v4-pro",
                    "response": "cached_result()",
                    "attempts": 1,
                }
            )
            original_lines = ledger_path.read_text(encoding="utf-8").splitlines()

            resumed_ledger = RequestLedger(ledger_path)
            cached = resumed_ledger.successful(request_fingerprint)
            self.assertIsNotNone(cached)
            self.assertEqual(cached["response"], "cached_result()")
            self.assertEqual(
                ledger_path.read_text(encoding="utf-8").splitlines(),
                original_lines,
            )
            self.assertEqual(resumed_ledger.successful(request_fingerprint)["attempts"], 1)

    def test_legacy_task_schema_is_parsed_read_only_with_label_separation(self) -> None:
        fixture = ROOT / "tests" / "fixtures" / "legacy_crosscodeeval_task.jsonl"
        before = fixture.read_bytes()
        records = load_crosscodeeval(fixture, language="python")
        after = fixture.read_bytes()
        self.assertEqual(before, after)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record.task.task_id, "legacy-task-001")
        self.assertEqual(record.task.prefix, "def compute(value):\n    return ")
        self.assertFalse(hasattr(record.task, "groundtruth"))
        self.assertFalse(hasattr(record.task, "right_context"))
        self.assertEqual(record.label.groundtruth, "helper(value)")
        self.assertNotIn("groundtruth_end_lineno", record.task.metadata)
        self.assertNotIn("right_context_start_lineno", record.task.metadata)
        prompt = ZeroShotMethod().construct_prompt(record.task, ())
        self.assertNotIn(record.label.groundtruth, prompt)


if __name__ == "__main__":
    unittest.main()
