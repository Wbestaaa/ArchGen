from __future__ import annotations

import unittest

from archgen.evaluation import (
    CCEVAL_COMMIT,
    CCEVAL_RUNTIME_SHA256,
    OfficialEvaluatorUnavailable,
    evaluate_batch,
    evaluate_completion,
    evaluate_completion_legacy_v0,
    extract_identifiers,
    fuzzy_ratio,
    identifier_metrics,
    postprocess_statement,
    remove_comments,
    score_completion,
)


class _Node:
    type = "module"
    children: tuple[()] = ()


class _Tree:
    root_node = _Node()


class _AlwaysValidParser:
    def parse(self, source: bytes) -> _Tree:
        return _Tree()


class EvaluationTests(unittest.TestCase):
    def test_evaluator_revision_is_pinned(self) -> None:
        self.assertEqual(CCEVAL_COMMIT, "40c68d2b7ca2a8eae95d901ac80e6a540a84a53d")
        self.assertRegex(CCEVAL_RUNTIME_SHA256, r"^[0-9a-f]{64}$")

    def test_java_statement_matches_upstream_raw_delimiter_scan(self) -> None:
        self.assertEqual(
            postprocess_statement('call(";"); trailing();', "java", use_tree_sitter=False),
            'call(";',
        )
        # The pinned upstream helper treats index zero as false.
        self.assertEqual(
            postprocess_statement("; trailing", "java", use_tree_sitter=False),
            "; trailing",
        )

    def test_python_parser_returns_first_valid_line(self) -> None:
        result = postprocess_statement(
            "value = compute()\nsecond()",
            "python",
            prefix="def f():\n    ",
            parser=_AlwaysValidParser(),
        )
        self.assertEqual(result, "value = compute()")

    def test_python_profile_fails_closed_when_tree_sitter_is_disabled(self) -> None:
        with self.assertRaisesRegex(OfficialEvaluatorUnavailable, "cannot disable Tree-sitter"):
            postprocess_statement(
                "make(\n  item,\n)\nsecond()",
                "python",
                prefix="value = ",
                use_tree_sitter=False,
            )

    def test_comment_removal_is_commit_compatible(self) -> None:
        # This surprising behavior is intentional: the pinned evaluator uses
        # two language-agnostic regexes rather than a lexer.
        self.assertEqual(remove_comments('url = "http://host" # note', "python"), 'url = "http:')
        self.assertEqual(remove_comments("x = 1 // note\ny = 2", "java"), "x = 1 \ny = 2")

    def test_em_uses_stripped_nonempty_lines_but_es_uses_raw_text(self) -> None:
        scores = score_completion(
            "a\n\nb",
            "a\nb",
            "python",
            postprocess_prediction=False,
            use_tree_sitter=False,
        )
        self.assertEqual(scores.exact_match, 1.0)
        self.assertEqual(scores.edit_similarity, 86.0)

    def test_comments_are_removed_before_all_metrics(self) -> None:
        metrics = evaluate_completion(
            "foo(x) # generated comment",
            "foo(x) # reference comment",
            "python",
            postprocess_prediction=False,
            use_tree_sitter=False,
        )
        self.assertEqual(metrics["EM"], 1.0)
        self.assertEqual(metrics["ES"], 100.0)
        self.assertEqual(metrics["ID-F1"], 1.0)

    def test_fuzzy_ratio_matches_fuzzywuzzy_scale_and_empty_values(self) -> None:
        self.assertEqual(fuzzy_ratio("abcd", "abce"), 75.0)
        self.assertEqual(fuzzy_ratio("", ""), 100.0)
        self.assertEqual(fuzzy_ratio("", "x"), 0.0)

    def test_identifier_extraction_matches_official_string_and_keyword_rules(self) -> None:
        # extract_identifiers itself intentionally does not remove comments;
        # process_examples/identifier_metrics does so first.
        identifiers = extract_identifiers('return foo(foo, "bar") # comment_name', "python")
        self.assertEqual(identifiers, frozenset({"foo", "comment_name"}))
        # True/False are deliberately excluded from the upstream Python keyword
        # set for cross-language consistency.
        self.assertEqual(extract_identifiers("True False None", "python"), frozenset({"True", "False"}))

    def test_identifier_scores_are_set_based_and_empty_denominator_is_zero(self) -> None:
        scores = identifier_metrics("foo(foo) # hidden", "foo(bar)", "python")
        self.assertEqual(scores.predicted, frozenset({"foo"}))
        self.assertEqual(scores.reference, frozenset({"foo", "bar"}))
        self.assertEqual(scores.precision, 1.0)
        self.assertEqual(scores.recall, 0.5)
        self.assertAlmostEqual(scores.f1, 2 / 3)
        empty = identifier_metrics("1 + 2", "3 + 4", "python")
        self.assertEqual((empty.precision, empty.recall, empty.f1), (0.0, 0.0, 0.0))

    def test_batch_uses_official_aggregate_percentage_units(self) -> None:
        report = evaluate_batch(
            [
                ("foo(x)", "foo(x)", "python"),
                ("bar(x)", "foo(x)", "python"),
            ],
            postprocess_prediction=False,
            use_tree_sitter=False,
        )
        self.assertEqual(report["count"], 2)
        self.assertEqual(report["evaluator_commit"], CCEVAL_COMMIT)
        self.assertEqual(report["evaluator_runtime_sha256"], CCEVAL_RUNTIME_SHA256)
        self.assertEqual(report["metrics"]["EM"], 50.0)
        self.assertEqual(report["sample_means"]["EM"], 0.5)
        self.assertGreaterEqual(report["metrics"]["ES"], 0.0)
        self.assertLessEqual(report["metrics"]["ES"], 100.0)

    def test_legacy_v0_remains_explicit_and_has_legacy_units(self) -> None:
        metrics = evaluate_completion_legacy_v0("a b", "ab")
        self.assertEqual(metrics["EM"], 1.0)
        self.assertLessEqual(metrics["ES"], 1.0)
        self.assertEqual(evaluate_completion_legacy_v0("1", "2")["ID-F1"], 1.0)


if __name__ == "__main__":
    unittest.main()
