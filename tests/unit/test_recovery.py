from __future__ import annotations

import math
import unittest

import networkx as nx

from archgen.indexing import build_module_index, stable_truncate, strongest_neighbors
from archgen.recovery import (
    FusionConfig,
    aggregate_directed_relations,
    aggregate_module_dependencies,
    build_fusion_graph,
    directory_similarity,
    normalize_relation_scores,
    recover_architecture,
    recover_communities,
    representative_paths,
    sparsify_semantic_similarity,
    stable_module_id,
)
from archgen.types import FileRelation


class RecoveryTests(unittest.TestCase):
    def test_directory_similarity_uses_parent_components(self) -> None:
        self.assertEqual(directory_similarity("a.py", "b.py"), 1.0)
        self.assertEqual(directory_similarity("src/a.py", "src/b.py"), 1.0)
        self.assertEqual(directory_similarity("src/x/a.py", "src/y/b.py"), 0.5)
        self.assertEqual(directory_similarity("src/a.py", "tests/b.py"), 0.0)

    def test_directed_relation_rollup_and_log_normalization(self) -> None:
        relations = [
            FileRelation("a.py", "b.py", "Use", 3),
            FileRelation("b.py", "a.py", "Import", 1),
            FileRelation("a.py", "c.py", "Use", 2),
            FileRelation("a.py", "a.py", "Define", 99),
        ]
        directed = aggregate_directed_relations(relations, {"Use": 0.5})
        self.assertEqual(directed[("a.py", "b.py")], 1.5)
        self.assertEqual(directed[("b.py", "a.py")], 1.0)
        self.assertNotIn(("a.py", "a.py"), directed)
        scores = normalize_relation_scores(("a.py", "b.py", "c.py"), directed)
        self.assertEqual(scores[("a.py", "b.py")], 1.0)
        self.assertAlmostEqual(scores[("a.py", "c.py")], math.log(2) / math.log(3.5))

    def test_semantic_sparsification_modes_and_stable_union_knn(self) -> None:
        embeddings = {
            "a.py": (1.0, 0.0),
            "b.py": (0.9, 0.1),
            "c.py": (0.8, 0.2),
            "opposite.py": (-1.0, 0.0),
        }
        threshold = sparsify_semantic_similarity(embeddings, mode="threshold", cosine_threshold=0.2)
        self.assertEqual(
            set(threshold),
            {("a.py", "b.py"), ("a.py", "c.py"), ("b.py", "c.py")},
        )
        union_knn = sparsify_semantic_similarity(embeddings, mode="knn", k=1, cosine_threshold=0.2)
        self.assertEqual(set(union_knn), {("a.py", "b.py"), ("b.py", "c.py")})
        global_top = sparsify_semantic_similarity(embeddings, mode="topk", k=1, cosine_threshold=0.2)
        self.assertEqual(tuple(global_top), (("a.py", "b.py"),))
        self.assertEqual(sparsify_semantic_similarity(embeddings, mode="knn", k=0), {})

    def test_fusion_uses_equal_signals_and_preserves_directed_counts(self) -> None:
        result = build_fusion_graph(
            ("src/a.py", "tests/b.py"),
            (FileRelation("src/a.py", "tests/b.py", "Use", 1),),
            {"src/a.py": (1.0, 0.0), "tests/b.py": (1.0, 0.0)},
        )
        edge = result.graph["src/a.py"]["tests/b.py"]
        self.assertEqual(edge["directory"], 0.0)
        self.assertAlmostEqual(edge["relation"], 1.0)
        self.assertAlmostEqual(edge["semantic"], 1.0)
        self.assertAlmostEqual(edge["weight"], 2.0 / 3.0)
        self.assertEqual(result.directed_relations[("src/a.py", "tests/b.py")], 1.0)
        self.assertNotIn(("tests/b.py", "src/a.py"), result.directed_relations)

    def test_community_detection_handles_empty_single_and_no_edge_graphs(self) -> None:
        self.assertEqual(recover_communities(nx.Graph()), ())
        one = nx.Graph()
        one.add_node("only.py")
        self.assertEqual(recover_communities(one), (("only.py",),))
        none = nx.Graph()
        none.add_nodes_from(("b.py", "a.py"))
        self.assertEqual(recover_communities(none), (("a.py",), ("b.py",)))

        separated = nx.Graph()
        separated.add_edge("b.py", "a.py", weight=1.0)
        separated.add_edge("d.py", "c.py", weight=1.0)
        self.assertEqual(
            recover_communities(separated),
            (("a.py", "b.py"), ("c.py", "d.py")),
        )

    def test_empty_and_evidence_free_repositories_are_explicit(self) -> None:
        empty = recover_architecture(())
        self.assertEqual(empty.fusion.graph.number_of_nodes(), 0)
        self.assertEqual(dict(empty.module_members), {})
        self.assertEqual(empty.module_graph.number_of_nodes(), 0)

        evidence_free = build_fusion_graph(("left/a.py", "right/b.py"))
        self.assertEqual(evidence_free.graph.number_of_nodes(), 2)
        self.assertEqual(evidence_free.graph.number_of_edges(), 0)
        self.assertEqual(
            recover_communities(evidence_free.graph),
            (("left/a.py",), ("right/b.py",)),
        )

    def test_stable_module_id_and_representative_order(self) -> None:
        self.assertEqual(stable_module_id(("b.py", "a.py")), stable_module_id(("a.py", "b.py")))
        graph = nx.Graph()
        graph.add_edge("deep/a.py", "b.py", weight=2.0)
        graph.add_edge("b.py", "c.py", weight=1.0)
        self.assertEqual(
            representative_paths(graph, ("deep/a.py", "b.py", "c.py")),
            ("b.py", "deep/a.py", "c.py"),
        )

    def test_module_dependencies_reaggregate_original_direction_and_density(self) -> None:
        modules = {"m1": ("a.py", "b.py"), "m2": ("c.py",)}
        relations = {
            ("a.py", "c.py"): 4.0,
            ("c.py", "b.py"): 1.0,
            ("a.py", "b.py"): 100.0,
        }
        graph = aggregate_module_dependencies(modules, relations)
        self.assertAlmostEqual(graph["m1"]["m2"]["raw_density"], 2.0)
        self.assertAlmostEqual(graph["m1"]["m2"]["weight"], 1.0)
        self.assertAlmostEqual(graph["m2"]["m1"]["raw_density"], 0.5)
        self.assertAlmostEqual(graph["m2"]["m1"]["weight"], 0.25)

    def test_end_to_end_recovery_keeps_path_nodes_and_directed_module_graph(self) -> None:
        recovered = recover_architecture(
            ("left/a.py", "right/b.py"),
            (FileRelation("left/a.py", "right/b.py", "Import", 2),),
            config=FusionConfig(semantic_k=0),
        )
        self.assertEqual(set(recovered.file_to_module), {"left/a.py", "right/b.py"})
        # Depending on CNM, one positive edge may form one module; importantly no
        # synthetic reverse dependency can ever be introduced.
        self.assertLessEqual(recovered.module_graph.number_of_edges(), 1)
        for source, target in recovered.module_graph.edges:
            self.assertNotEqual(source, target)


class IndexingTests(unittest.TestCase):
    def test_stable_truncate_enforces_budget(self) -> None:
        parts = ("one two", "three four", "five six")
        first = stable_truncate(parts, 3)
        self.assertLessEqual(len(first.split()), 3)
        self.assertEqual(first, stable_truncate(parts, 3))
        self.assertTrue(first.startswith("one two"))

    def test_neighbor_and_index_order_are_stable_and_callbacks_are_auditable(self) -> None:
        fusion = nx.Graph()
        fusion.add_edge("a.py", "b.py", weight=1.0)
        fusion.add_node("c.py")
        dependencies = nx.DiGraph()
        dependencies.add_nodes_from(("m", "x", "y"))
        dependencies.add_edge("m", "x", weight=0.4)
        dependencies.add_edge("x", "m", weight=0.6)
        dependencies.add_edge("m", "y", weight=0.8)
        self.assertEqual(
            tuple(item.module_id for item in strongest_neighbors(dependencies, "m")),
            ("x", "y"),
        )

        observed: list[str] = []

        def summarize(value: str) -> str:
            observed.append(value)
            return "Provides fixture behavior."

        records = build_module_index(
            {"m": ("b.py", "a.py"), "x": ("c.py",)},
            fusion,
            dependencies,
            {"a.py": "Handles A.", "b.py": "Handles B.", "c.py": "Handles C."},
            summarize=summarize,
            embed=lambda _: (3.0, 4.0),
            token_budget=30,
        )
        self.assertEqual(tuple(record.module_id for record in records), ("m", "x"))
        self.assertEqual(records[0].representative_paths, ("a.py", "b.py"))
        self.assertEqual(records[0].summary, "Provides fixture behavior.")
        self.assertEqual(records[0].embedding, (3.0, 4.0))
        self.assertEqual(records[0].evidence["summary_input"], observed[0])
        self.assertLessEqual(records[0].evidence["summary_input_token_count"], 30)


if __name__ == "__main__":
    unittest.main()
