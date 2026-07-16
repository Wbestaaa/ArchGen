from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from archgen.static_analysis import parse_safe_enre, run_enre
from archgen.task_view import SharedSafeRepository

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(
    not (ROOT / "utils/ENRE-py/enre").is_dir(),
    reason="local Python ENRE frontend is unavailable",
)
def test_real_python_enre_frontend_masks_target_before_analysis(tmp_path: Path) -> None:
    repository_root = tmp_path / "enre-python-fixture"
    shutil.copytree(ROOT / "tests/fixtures/enre_python", repository_root)
    repository = SharedSafeRepository(
        repository_root,
        repository="enre-python-fixture",
        language="python",
        opaque_paths=("pkg/b.py",),
    )

    execution = run_enre(
        repository,
        project_root=ROOT,
        output_dir=tmp_path / "output",
        python_command=("python", "-m", "enre"),
    )
    relations, skeletons = parse_safe_enre(execution, repository)

    assert execution.report_path.is_file()
    assert set(skeletons) == {"pkg/__init__.py", "pkg/a.py", "pkg/b.py"}
    assert skeletons["pkg/b.py"] == "Benchmark target path (content intentionally withheld): pkg/b.py"
    assert (
        skeletons["pkg/a.py"]
        == """Path: pkg/a.py
Import: from .b import VALUE as SHARED_VALUE
Class: Formatter
Function: value(prefix: str='item', count: int=1) -> str
Method: Formatter.render(self, value: str, *, upper: bool=False) -> str
Attribute: Formatter.label: str
Attribute: Formatter.runtime_label: str
Global: GLOBAL_LIMIT: int
Relation: pkg.a -[Define]-> pkg.a.Formatter
Relation: pkg.a -[Define]-> pkg.a.value
Relation: pkg.a.Formatter -[Define]-> pkg.a.Formatter.render
Relation: pkg.a.Formatter.render -[Use]-> pkg.a.Formatter.label"""
    )
    assert "PYTHON_METHOD_BODY_MUST_NOT_APPEAR" not in skeletons["pkg/a.py"]
    assert "PYTHON_FUNCTION_BODY_MUST_NOT_APPEAR" not in skeletons["pkg/a.py"]
    assert "body_canary" not in skeletons["pkg/a.py"]
    masked_target = execution.report_path.parents[1] / "masked-source/enre-python-fixture/pkg/b.py"
    assert masked_target.read_text(encoding="utf-8") == ""
    assert all(relation.source != "pkg/b.py" and relation.target != "pkg/b.py" for relation in relations)
