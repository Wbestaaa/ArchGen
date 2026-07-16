from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from archgen.static_analysis import parse_safe_enre, run_enre
from archgen.task_view import SharedSafeRepository

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(
    shutil.which("java") is None or not (ROOT / "utils/ENRE-java/enre_java.jar").is_file(),
    reason="local Java ENRE runtime is unavailable",
)
def test_real_java_enre_jar_uses_masked_project_layout(tmp_path: Path) -> None:
    source = ROOT / "tests/fixtures/enre_java/src"
    repository_root = tmp_path / "enre-java-fixture"
    shutil.copytree(source, repository_root)
    repository = SharedSafeRepository(
        repository_root,
        repository="enre-java-fixture",
        language="java",
        opaque_paths=(),
    )

    execution = run_enre(
        repository,
        project_root=ROOT,
        output_dir=tmp_path / "output",
        java_jar="utils/ENRE-java/enre_java.jar",
    )
    relations, skeletons = parse_safe_enre(execution, repository)

    assert execution.report_path.is_file()
    assert "--output" in execution.command
    assert set(skeletons) == {"demo/A.java", "lib/B.java"}
    assert (
        skeletons["demo/A.java"]
        == """Path: demo/A.java
Import: lib.B
Class: A
Method: public A.value(String prefix, int limit) -> String
Attribute: A.helper: lib.B
Relation: demo.A.java -[Contain]-> demo.A
Relation: demo.A -[Define]-> demo.A.helper
Relation: demo.A -[Define]-> demo.A.value"""
    )
    assert (
        skeletons["lib/B.java"]
        == """Path: lib/B.java
Class: B implements LabelProvider
Interface: LabelProvider
Method: public B.join(String prefix, int limit) -> String
Method: public B.label(String prefix) -> String
Method: LabelProvider.label(String prefix) -> String
Attribute: B.VALUE: java.lang.String
Attribute: B.count: int
Relation: lib.B.java -[Contain]-> lib.B
Relation: lib.B.java -[Contain]-> lib.LabelProvider
Relation: lib.B -[Define]-> lib.B.VALUE
Relation: lib.B -[Define]-> lib.B.count
Relation: lib.B -[Define]-> lib.B.join
Relation: lib.B -[Define]-> lib.B.label
Relation: lib.LabelProvider -[Define]-> lib.LabelProvider.label
Relation: lib.B -[Implement]-> lib.LabelProvider"""
    )
    assert "JAVA_METHOD_BODY_MUST_NOT_APPEAR" not in skeletons["demo/A.java"]
    assert "JAVA_PROVIDER_BODY_MUST_NOT_APPEAR" not in skeletons["lib/B.java"]
    assert "JAVA_JOIN_BODY_MUST_NOT_APPEAR" not in skeletons["lib/B.java"]
    assert "bodyCanary" not in skeletons["demo/A.java"]
    assert "bodyCanary" not in skeletons["lib/B.java"]
    assert any(
        relation.source == "demo/A.java"
        and relation.target == "lib/B.java"
        and relation.relation_type in {"Import", "Use"}
        for relation in relations
    )
