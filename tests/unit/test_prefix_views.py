from __future__ import annotations

import json
from pathlib import Path

import pytest

from archgen.config import (
    DatasetConfig,
    ExperimentConfig,
    MethodSpec,
    RuntimeConfig,
    StaticAnalysisConfig,
)
from archgen.datasets import dataset_manifest, load_crosscodeeval
from archgen.runner import RunOptions, validate_experiment


def _write_task(
    path: Path,
    *,
    context_start: int | None,
    cursor_prefix: str | None = None,
) -> None:
    metadata: dict[str, object] = {
        "task_id": "prefix-task",
        "repository": "demo",
        "file": "src/target.py",
        "groundtruth_start_lineno": 3,
        "right_context_start_lineno": 4,
    }
    if context_start is not None:
        metadata["context_start_lineno"] = context_start
    payload: dict[str, object] = {
        "prompt": "value = helper(",
        "groundtruth": "value)",
        "right_context": "\n",
        "metadata": metadata,
    }
    if cursor_prefix is not None:
        payload["cursor_prefix"] = cursor_prefix
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def test_context_start_zero_proves_query_is_complete_cursor_prefix(tmp_path: Path) -> None:
    task_file = tmp_path / "tasks.jsonl"
    _write_task(task_file, context_start=0)
    records = load_crosscodeeval(task_file, language="python")
    task = records[0].task

    assert task.query_prefix == "value = helper("
    assert task.cursor_prefix == task.query_prefix
    assert task.metadata["archgen_query_prefix_source"] == "prompt"
    assert task.metadata["archgen_cursor_prefix_source"] == "prompt:context_start_lineno=0"

    manifest = dataset_manifest(task_file, "python", records)
    assert manifest.cursor_prefix_explicit_tasks == 0
    assert manifest.cursor_prefix_query_equivalent_tasks == 1
    assert manifest.cursor_prefix_missing_tasks == 0


def test_explicit_complete_cursor_prefix_is_kept_separate(tmp_path: Path) -> None:
    task_file = tmp_path / "tasks.jsonl"
    _write_task(
        task_file,
        context_start=7,
        cursor_prefix="from helper import helper\nvalue = helper(",
    )
    task = load_crosscodeeval(task_file, language="python")[0].task
    assert task.query_prefix == "value = helper("
    assert task.cursor_prefix == "from helper import helper\nvalue = helper("
    assert task.metadata["archgen_cursor_prefix_source"] == "cursor_prefix"


def test_ambiguous_prefix_view_is_recorded_and_infile_validation_fails_closed(tmp_path: Path) -> None:
    task_file = tmp_path / "tasks.jsonl"
    _write_task(task_file, context_start=7)
    repositories = tmp_path / "repositories"
    (repositories / "demo").mkdir(parents=True)
    config = ExperimentConfig(
        dataset=DatasetConfig(
            language="python",
            task_file=str(task_file),
            repositories_root=str(repositories),
            expected_tasks=1,
        ),
        static_analysis=StaticAnalysisConfig(run_enre=False),
        methods=(MethodSpec(name="infile_only", profile="prefix_only", fidelity="native"),),
        runtime=RuntimeConfig(no_api=True),
    )

    records = load_crosscodeeval(task_file, language="python")
    assert records[0].task.cursor_prefix is None
    assert dataset_manifest(task_file, "python", records).cursor_prefix_missing_tasks == 1
    validation = validate_experiment(
        config,
        project_root=tmp_path,
        options=RunOptions(no_api=True),
    )
    assert validation["valid"] is False
    assert validation["cursor_prefix_missing_tasks"] == 1
    assert any("InFile-Only requires" in error for error in validation["errors"])


def test_explicit_cursor_prefix_must_end_with_original_query(tmp_path: Path) -> None:
    task_file = tmp_path / "tasks.jsonl"
    _write_task(task_file, context_start=7, cursor_prefix="different cursor text")
    with pytest.raises(ValueError, match="does not end with prompt"):
        load_crosscodeeval(task_file, language="python")


def test_unknown_metadata_cannot_cross_the_method_capability_boundary(tmp_path: Path) -> None:
    task_file = tmp_path / "tasks.jsonl"
    _write_task(task_file, context_start=0)
    payload = json.loads(task_file.read_text(encoding="utf-8"))
    payload["metadata"]["derived_completion"] = "label-like data"
    task_file.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"unsupported CrossCodeEval metadata fields.*1 field"):
        load_crosscodeeval(task_file, language="python")
