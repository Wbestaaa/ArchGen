from __future__ import annotations

import unittest

import networkx as nx

from archgen.coarse import (
    CoarseConfig,
    auto_external_budget,
    fixed_external_budget,
    rank_modules,
    retrieve_candidate_scope,
    semantic_relevance,
    structural_relevance_scores,
)
from archgen.types import ArchGenMode, CompletionTask, ModuleRecord


def _module(module_id: str, path: str, embedding: tuple[float, ...]) -> ModuleRecord:
    return ModuleRecord(
        module_id=module_id,
        member_files=(path,),
        summary=f"Summary for {module_id}",
        embedding=embedding,
    )


class CoarseRetrievalTests(unittest.TestCase):
    def test_auto_budget_formula_and_caps(self) -> None:
        self.assertEqual(auto_external_budget(0, 0), 0)
        self.assertEqual(auto_external_budget(1, 0), 0)
        # The proportional floor is intentionally authoritative for tiny graphs.
        self.assertEqual(auto_external_budget(2, 0), 0)
        self.assertEqual(auto_external_budget(3, 0), 1)
        self.assertEqual(auto_external_budget(10, 10), 4)
        self.assertEqual(fixed_external_budget(3, 5), 2)
        self.assertEqual(fixed_external_budget(3, 0), 0)

    def test_semantic_and_bidirectional_structural_scores(self) -> None:
        self.assertEqual(semantic_relevance((), (1.0,)), 0.0)
        self.assertAlmostEqual(semantic_relevance((1.0, 0.0), (1.0, 0.0)), 1.0)
        self.assertAlmostEqual(semantic_relevance((1.0, 0.0), (-1.0, 0.0)), 0.0)

        graph = nx.DiGraph()
        graph.add_edge("current", "a", weight=0.6)
        graph.add_edge("a", "current", weight=0.4)
        graph.add_edge("current", "b", weight=0.5)
        scores = structural_relevance_scores("current", ("b", "a"), graph)
        self.assertEqual(scores["a"], 1.0)
        self.assertEqual(scores["b"], 0.5)

    def test_ranking_modes_and_ties_are_stable(self) -> None:
        modules = (
            _module("current", "current.py", (1.0, 0.0)),
            _module("a", "a.py", (-1.0, 0.0)),
            _module("b", "b.py", (1.0, 0.0)),
        )
        graph = nx.DiGraph()
        graph.add_nodes_from(("current", "a", "b"))
        graph.add_edge("current", "a", weight=1.0)

        tied = rank_modules(
            modules,
            "current",
            (1.0, 0.0),
            graph,
            CoarseConfig(lambda_weight=0.5),
        )
        self.assertEqual(tuple(item.module_id for item in tied), ("a", "b"))
        semantic_first = rank_modules(
            reversed(modules),
            "current",
            (1.0, 0.0),
            graph,
            CoarseConfig(lambda_weight=0.8),
        )
        self.assertEqual(semantic_first[0].module_id, "b")
        structural_first = rank_modules(
            modules,
            "current",
            (1.0, 0.0),
            graph,
            CoarseConfig(ranking_mode="structural"),
        )
        self.assertEqual(structural_first[0].module_id, "a")

    def test_candidate_scope_always_contains_current_and_fixed_external(self) -> None:
        modules = (
            _module("current", "pkg/current.py", (1.0, 0.0)),
            _module("a", "pkg/a.py", (0.0, 1.0)),
            _module("b", "pkg/b.py", (1.0, 0.0)),
        )
        graph = nx.DiGraph()
        graph.add_nodes_from(("current", "a", "b"))
        task = CompletionTask(
            task_id="t1",
            repository="fixture",
            language="python",
            file_path="pkg/current.py",
            prefix="value = ",
        )
        scope = retrieve_candidate_scope(
            task,
            modules,
            (1.0, 0.0),
            graph,
            intent="Complete the value assignment.",
            config=CoarseConfig(
                budget_mode="fixed",
                fixed_k=1,
                archgen_mode=ArchGenMode.SCOPE_INTENT,
            ),
        )
        self.assertEqual(scope.current_module_id, "current")
        self.assertTrue(scope.modules[0].is_current)
        self.assertEqual(tuple(item.module_id for item in scope.modules), ("current", "b"))
        self.assertEqual(scope.allowed_files, ("pkg/b.py", "pkg/current.py"))
        self.assertEqual(scope.external_budget, 1)
        self.assertEqual(scope.mode, ArchGenMode.SCOPE_INTENT)

    def test_single_module_and_empty_index_are_safe(self) -> None:
        task = CompletionTask("t", "repo", "java", "A.java", "class A {")
        one = (_module("only", "A.java", (1.0,)),)
        graph = nx.DiGraph()
        graph.add_node("only")
        scope = retrieve_candidate_scope(task, one, (1.0,), graph)
        self.assertEqual(tuple(item.module_id for item in scope.modules), ("only",))
        self.assertEqual(scope.external_budget, 0)
        empty = retrieve_candidate_scope(task, (), (), nx.DiGraph())
        self.assertIsNone(empty.current_module_id)
        self.assertEqual(empty.modules, ())

    def test_missing_target_fails_closed(self) -> None:
        task = CompletionTask("t", "repo", "python", "missing.py", "")
        with self.assertRaisesRegex(ValueError, "not assigned"):
            retrieve_candidate_scope(
                task,
                (_module("m", "present.py", (1.0,)),),
                (1.0,),
                nx.DiGraph(),
            )


if __name__ == "__main__":
    unittest.main()
