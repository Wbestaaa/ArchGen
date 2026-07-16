from __future__ import annotations

import json

import pytest

from archgen.cli import main


def test_stage_cli_lists_the_fixed_five_stage_order(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["stages", "--json"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert [row["order"] for row in payload] == [1, 2, 3, 4, 5]
    assert [row["stage_id"] for row in payload] == [
        "architecture_recovery",
        "module_indexing",
        "coarse_retrieval",
        "fine_retrieval",
        "code_generation",
    ]
    assert all(row["package"].startswith("archgen.stages.step") for row in payload)
