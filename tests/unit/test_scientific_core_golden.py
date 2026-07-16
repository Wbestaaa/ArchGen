from __future__ import annotations

import math

import networkx as nx
import pytest

from archgen.coarse import CoarseConfig, auto_external_budget, rank_modules, retrieve_candidate_scope
from archgen.indexing import build_module_index, strongest_neighbors
from archgen.pipeline import (
    ArchitectureBundle,
    build_architecture_bundle,
    bundle_as_dict,
    bundle_from_dict,
    select_related_modules,
)
from archgen.recovery import (
    FusionConfig,
    RecoveredArchitecture,
    build_fusion_graph,
    recover_architecture,
    representative_paths,
)
from archgen.types import CompletionTask, FileRelation, ModuleRecord


def _module(module_id: str, path: str, embedding: tuple[float, ...]) -> ModuleRecord:
    return ModuleRecord(module_id=module_id, member_files=(path,), summary=module_id, embedding=embedding)


def test_paper_fusion_equations_golden_values_and_typed_direction() -> None:
    files = ("pkg/a.py", "pkg/b.py", "other/c.py")
    relations = (
        FileRelation("pkg/a.py", "other/c.py", "Import", 2.0),
        FileRelation("other/c.py", "pkg/a.py", "Use", 1.0),
        FileRelation("pkg/a.py", "pkg/b.py", "Define", 1.0),
    )
    result = build_fusion_graph(
        files,
        relations,
        {
            "pkg/a.py": (1.0, 0.0),
            "pkg/b.py": (1.0, 0.0),
            "other/c.py": (0.0, 1.0),
        },
        FusionConfig(),
    )

    # D(a,b)=1; R(a,b)=log(2)/log(4); S(a,b)=(1+1)/2=1.
    expected_ab = (1.0 + math.log(2.0) / math.log(4.0) + 1.0) / 3.0
    assert result.graph["pkg/a.py"]["pkg/b.py"]["weight"] == pytest.approx(expected_ab)
    # a<->c has no directory/semantic candidate and is the relation maximum.
    assert result.graph["pkg/a.py"]["other/c.py"]["weight"] == pytest.approx(1.0 / 3.0)
    assert result.directed_relations == {
        ("other/c.py", "pkg/a.py"): 1.0,
        ("pkg/a.py", "other/c.py"): 2.0,
        ("pkg/a.py", "pkg/b.py"): 1.0,
    }
    assert tuple((item.source, item.target, item.relation_type) for item in result.relation_evidence) == (
        ("other/c.py", "pkg/a.py", "Use"),
        ("pkg/a.py", "other/c.py", "Import"),
        ("pkg/a.py", "pkg/b.py", "Define"),
    )


def test_directed_module_density_uses_original_relations_not_fusion_edges() -> None:
    architecture = recover_architecture(
        ("a/one.py", "a/two.py", "b/three.py"),
        (
            FileRelation("a/one.py", "b/three.py", "Import", 4.0),
            FileRelation("b/three.py", "a/two.py", "Use", 1.0),
        ),
        config=FusionConfig(directory_weight=1.0, relation_weight=0.0, semantic_weight=0.0),
    )
    modules = {tuple(members): module_id for module_id, members in architecture.module_members.items()}
    left = modules[("a/one.py", "a/two.py")]
    right = modules[("b/three.py",)]
    assert architecture.module_graph[left][right]["raw_density"] == pytest.approx(2.0)
    assert architecture.module_graph[right][left]["raw_density"] == pytest.approx(0.5)
    assert architecture.module_graph[left][right]["weight"] == pytest.approx(1.0)
    assert architecture.module_graph[right][left]["weight"] == pytest.approx(0.25)


def test_representative_and_neighbor_ties_are_path_stable_and_positive_only() -> None:
    fusion = nx.Graph()
    fusion.add_nodes_from(("deep/z.py", "b.py", "a.py"))
    assert representative_paths(fusion, fusion.nodes) == ("a.py", "b.py", "deep/z.py")

    dependencies = nx.DiGraph()
    dependencies.add_nodes_from(("m", "a", "b", "zero"))
    dependencies.add_edge("m", "a", weight=0.5)
    dependencies.add_edge("b", "m", weight=0.5)
    dependencies.add_edge("m", "zero", weight=0.0)
    assert tuple(item.module_id for item in strongest_neighbors(dependencies, "m")) == ("a", "b")


def test_empty_summary_does_not_call_embedder() -> None:
    graph = nx.Graph()
    graph.add_node("only.py")
    calls: list[str] = []
    records = build_module_index(
        {"m": ("only.py",)},
        graph,
        nx.DiGraph(),
        {},
        embed=lambda text: calls.append(text) or (1.0,),
    )
    assert records[0].summary == ""
    assert records[0].embedding == ()
    assert calls == []


def test_shared_bundle_rejects_opaque_relations_and_scrubs_supplied_skeleton() -> None:
    files = ("target.py", "safe.py")
    kwargs = {
        "opaque_paths": frozenset(("target.py",)),
        "fusion_config": FusionConfig(),
        "summarize_file": lambda path, skeleton: f"{path}: {skeleton}",
        "summarize_module": lambda evidence: evidence,
        "embed_one": lambda _text: (1.0, 0.0),
        "summary_token_budget": 100,
    }
    with pytest.raises(ValueError, match="opaque benchmark targets"):
        build_architecture_bundle(
            files,
            (FileRelation("safe.py", "target.py", "Use"),),
            {"target.py": "SECRET_SUFFIX", "safe.py": "safe skeleton"},
            **kwargs,
        )

    bundle = build_architecture_bundle(
        files,
        (),
        {"target.py": "SECRET_SUFFIX", "safe.py": "safe skeleton", "extra.py": "SECRET_EXTRA"},
        **kwargs,
    )
    assert "SECRET_SUFFIX" not in bundle.skeletons["target.py"]
    assert "extra.py" not in bundle.skeletons


def test_architecture_artifact_round_trip_keeps_all_formula_evidence() -> None:
    bundle = build_architecture_bundle(
        ("pkg/a.py", "pkg/b.py"),
        (FileRelation("pkg/a.py", "pkg/b.py", "Import", 2.0),),
        {"pkg/a.py": "class A", "pkg/b.py": "class B"},
        opaque_paths=frozenset(),
        fusion_config=FusionConfig(),
        summarize_file=lambda path, _skeleton: f"Responsibility {path}",
        summarize_module=lambda evidence: evidence.splitlines()[0],
        embed_one=lambda text: (float(len(text)), 1.0),
        summary_token_budget=100,
    )
    serialized = bundle_as_dict(bundle)
    restored = bundle_from_dict(serialized)
    assert restored.architecture.fusion.directed_relations == bundle.architecture.fusion.directed_relations
    assert restored.architecture.fusion.directory_scores == bundle.architecture.fusion.directory_scores
    assert restored.architecture.fusion.relation_scores == bundle.architecture.fusion.relation_scores
    assert restored.architecture.fusion.semantic_scores == bundle.architecture.fusion.semantic_scores
    assert restored.architecture.fusion.relation_evidence == bundle.architecture.fusion.relation_evidence


def test_related_modules_are_real_graph_neighbors_not_zero_strength_fillers() -> None:
    records = (
        _module("current", "current.py", (1.0,)),
        _module("linked", "linked.py", (1.0,)),
        _module("unlinked", "unlinked.py", (1.0,)),
    )
    graph = nx.DiGraph()
    graph.add_nodes_from(record.module_id for record in records)
    graph.add_edge("linked", "current", weight=0.8)
    architecture = RecoveredArchitecture(
        fusion=build_fusion_graph(()),
        module_members={record.module_id: record.member_files for record in records},
        file_to_module={record.member_files[0]: record.module_id for record in records},
        module_graph=graph,
    )
    bundle = ArchitectureBundle(architecture, records, {}, {}, frozenset())
    assert tuple(module.module_id for module in select_related_modules(bundle, "current")) == ("linked",)


def test_coarse_formula_boundaries_candidate_shortage_and_nonfinite_rejection() -> None:
    assert auto_external_budget(10, 10) == 4
    assert auto_external_budget(2, 0) == 0
    with pytest.raises(ValueError):
        CoarseConfig(lambda_weight=math.nan)
    with pytest.raises(ValueError):
        auto_external_budget(3, 0, rho=math.inf)

    modules = (
        _module("current", "current.py", (1.0, 0.0)),
        _module("a", "a.py", (0.0, 1.0)),
        _module("b", "b.py", (0.0, 1.0)),
    )
    graph = nx.DiGraph()
    graph.add_nodes_from(("current", "a", "b"))
    ranking = rank_modules(modules, "current", (1.0, 0.0), graph)
    assert tuple(candidate.module_id for candidate in ranking) == ("a", "b")

    task = CompletionTask("t", "repo", "python", "current.py", "x = ")
    scope = retrieve_candidate_scope(
        task,
        modules,
        (1.0, 0.0),
        graph,
        config=CoarseConfig(budget_mode="fixed", fixed_k=99),
    )
    assert scope.external_budget == 2
    assert tuple(module.module_id for module in scope.modules) == ("current", "a", "b")
