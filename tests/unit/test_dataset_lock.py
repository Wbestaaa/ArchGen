from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from archgen.config import DatasetConfig, ExperimentConfig, MethodSpec, RuntimeConfig, StaticAnalysisConfig
from archgen.dataset_lock import (
    DATASET_SOURCE_REVISION_PREFIX,
    DatasetLockError,
    build_dataset_source_entry,
    dataset_lock_document,
    repository_tree_lock,
    verify_dataset_source,
)
from archgen.datasets import load_crosscodeeval
from archgen.runner import RunOptions, _dataset_manifest_payload, validate_experiment


def _write_task(path: Path, *, language: str, repository: str, target: str) -> None:
    suffix = ")" if language == "python" else ");"
    payload = {
        "prompt": "return helper(",
        "groundtruth": suffix,
        "right_context": "\n}",
        "metadata": {
            "task_id": f"{language}-task",
            "repository": repository,
            "file": target,
            "context_start_lineno": 0,
            "groundtruth_start_lineno": 1,
            "right_context_start_lineno": 2,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def _snapshot(tmp_path: Path, language: str) -> tuple[dict[str, object], dict[str, object]]:
    repository = f"{language}-repo"
    target = "src/target.py" if language == "python" else "src/Target.java"
    task_file = f"tasks/{language}.jsonl"
    repositories_root = "repositories"
    _write_task(
        tmp_path / task_file,
        language=language,
        repository=repository,
        target=target,
    )
    source_root = tmp_path / repositories_root / repository / "src"
    source_root.mkdir(parents=True, exist_ok=True)
    (source_root / Path(target).name).write_text("visible source\n", encoding="utf-8")
    (source_root / "helper.txt").write_text("helper bytes\n", encoding="utf-8")
    config: dict[str, object] = {
        "language": language,
        "task_file": task_file,
        "repositories_root": repositories_root,
        "expected_tasks": 1,
    }
    entry = build_dataset_source_entry(project_root=tmp_path, **config)  # type: ignore[arg-type]
    return config, entry


def _write_lock(tmp_path: Path, entries: dict[str, dict[str, object]]) -> None:
    payload = dataset_lock_document(entries)
    (tmp_path / "dataset-lock.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def test_content_revision_is_stable_and_verifiable(tmp_path: Path) -> None:
    python_config, python_entry = _snapshot(tmp_path, "python")
    java_config, java_entry = _snapshot(tmp_path, "java")
    _write_lock(tmp_path, {"python": python_entry, "java": java_entry})

    os.utime(tmp_path / "repositories/python-repo/src/helper.txt", (1, 1))
    rebuilt = build_dataset_source_entry(project_root=tmp_path, **python_config)  # type: ignore[arg-type]
    assert rebuilt == python_entry
    assert str(python_entry["source_revision"]).startswith(DATASET_SOURCE_REVISION_PREFIX)

    verified = verify_dataset_source(
        project_root=tmp_path,
        expected_source_revision=str(python_entry["source_revision"]),
        **python_config,  # type: ignore[arg-type]
    )
    assert verified.entry == python_entry
    assert verified.repository_count == 1
    assert len(verified.lock_sha256) == 64

    assert java_entry["source_revision"] != python_entry["source_revision"]
    assert java_config["language"] == "java"


def test_changed_repository_byte_invalidates_the_lock(tmp_path: Path) -> None:
    python_config, python_entry = _snapshot(tmp_path, "python")
    _, java_entry = _snapshot(tmp_path, "java")
    _write_lock(tmp_path, {"python": python_entry, "java": java_entry})
    (tmp_path / "repositories/python-repo/src/helper.txt").write_text("changed\n", encoding="utf-8")

    with pytest.raises(DatasetLockError, match="do not match"):
        verify_dataset_source(
            project_root=tmp_path,
            expected_source_revision=str(python_entry["source_revision"]),
            **python_config,  # type: ignore[arg-type]
        )


def test_runner_preflight_verifies_a_claimed_content_revision(tmp_path: Path) -> None:
    python_config, python_entry = _snapshot(tmp_path, "python")
    _, java_entry = _snapshot(tmp_path, "java")
    _write_lock(tmp_path, {"python": python_entry, "java": java_entry})
    config = ExperimentConfig(
        dataset=DatasetConfig(
            name="crosscodeeval",
            language="python",
            task_file=str(python_config["task_file"]),
            repositories_root=str(python_config["repositories_root"]),
            expected_tasks=1,
            source_revision=str(python_entry["source_revision"]),
        ),
        static_analysis=StaticAnalysisConfig(run_enre=False),
        methods=(MethodSpec(name="zero_shot", profile="task_original_prefix", fidelity="native"),),
        runtime=RuntimeConfig(no_api=True),
    )

    valid = validate_experiment(config, project_root=tmp_path, options=RunOptions(no_api=True))
    assert valid["valid"] is True
    assert valid["dataset_lock"]["source_revision"] == python_entry["source_revision"]

    (tmp_path / "repositories/python-repo/src/helper.txt").write_text("changed\n", encoding="utf-8")
    invalid = validate_experiment(config, project_root=tmp_path, options=RunOptions(no_api=True))
    assert invalid["valid"] is False
    assert "dataset snapshot does not match" in invalid["errors"][0]


def test_run_manifest_rehashes_source_bytes_after_preflight(tmp_path: Path) -> None:
    python_config, python_entry = _snapshot(tmp_path, "python")
    _, java_entry = _snapshot(tmp_path, "java")
    _write_lock(tmp_path, {"python": python_entry, "java": java_entry})
    config = ExperimentConfig(
        dataset=DatasetConfig(
            name="crosscodeeval",
            language="python",
            task_file=str(python_config["task_file"]),
            repositories_root=str(python_config["repositories_root"]),
            expected_tasks=1,
            source_revision=str(python_entry["source_revision"]),
        ),
        static_analysis=StaticAnalysisConfig(run_enre=False),
        methods=(MethodSpec(name="zero_shot", profile="task_original_prefix", fidelity="native"),),
        runtime=RuntimeConfig(no_api=True),
    )
    task_file = tmp_path / str(python_config["task_file"])
    records = load_crosscodeeval(task_file, language="python")
    payload = _dataset_manifest_payload(
        tmp_path,
        config,
        task_file,
        records,
        source_records=records,
    )
    assert payload["path"] == "tasks/python.jsonl"
    assert not Path(str(payload["path"])).is_absolute()
    assert payload["sha256"] == hashlib.sha256(task_file.read_bytes()).hexdigest()
    assert payload["source_lock"]["snapshot"]["repositories_root"] == "repositories"

    (tmp_path / "repositories/python-repo/src/helper.txt").write_text("changed\n", encoding="utf-8")
    with pytest.raises(DatasetLockError, match="do not match"):
        _dataset_manifest_payload(
            tmp_path,
            config,
            task_file,
            records,
            source_records=records,
        )


def test_configured_revision_must_equal_observed_revision(tmp_path: Path) -> None:
    python_config, python_entry = _snapshot(tmp_path, "python")
    _, java_entry = _snapshot(tmp_path, "java")
    _write_lock(tmp_path, {"python": python_entry, "java": java_entry})

    with pytest.raises(DatasetLockError, match="source_revision"):
        verify_dataset_source(
            project_root=tmp_path,
            expected_source_revision=f"{DATASET_SOURCE_REVISION_PREFIX}{'0' * 64}",
            **python_config,  # type: ignore[arg-type]
        )


def test_repository_symlink_is_hashed_by_target_without_following(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("first\n", encoding="utf-8")
    (repository / "link").symlink_to(outside)

    first = repository_tree_lock(repository, "demo")
    outside.write_text("second\n", encoding="utf-8")
    second = repository_tree_lock(repository, "demo")
    assert first == second
    assert first["symbolic_links"] == 1

    (repository / "link").unlink()
    (repository / "link").symlink_to("different-target")
    assert repository_tree_lock(repository, "demo")["tree_sha256"] != first["tree_sha256"]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO creation is unavailable")
def test_special_files_fail_closed(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    os.mkfifo(repository / "unsafe.fifo")
    with pytest.raises(DatasetLockError, match="special filesystem entry"):
        repository_tree_lock(repository, "demo")
