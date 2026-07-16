from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from archgen.baseline_artifacts import BASELINE_ARTIFACT_LOCK_SCHEMA
from archgen.config import DatasetConfig, ExperimentConfig, MethodSpec, RuntimeConfig
from archgen.datasets import benchmark_targets, load_crosscodeeval
from archgen.infercom_drafts import InferComDraftReplayError
from archgen.leakage import LeakageDetected, LeakageGuard
from archgen.models import MockCodeGenerator
from archgen.runner import (
    ExperimentRunner,
    RunOptions,
    TaskBaselineAdapters,
    _artifact_template_path,
    _audited_baseline_adapters,
    _LiveVerifiedDraftGenerator,
    _validate_baseline_lock_manifests,
)
from archgen.task_view import TaskVisibleRepository
from archgen.types import EvaluationLabel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from fixtures.mini_repositories import create_mini_project  # noqa: E402


class _DenseArtifact:
    backend_id = "faiss-index-flat-ip-max8"
    model_id = "microsoft/reacc-py-retriever"
    source_revision = "5d998ffdf5599cbd1ed36bf56adeadb573eb8c78"
    vector_count = 8
    artifact_sha256 = "a" * 64

    def score(self, query: str, chunks: Any) -> list[float]:
        del query
        return [1.0] * len(chunks)

    def returned_indices(self, query: str, chunks: Any, vector_limit: int) -> list[int]:
        del query
        return list(range(min(len(chunks), vector_limit)))


class _SparseArtifact:
    backend_id = "beir-elasticsearch-bm25"
    source_revision = "5d998ffdf5599cbd1ed36bf56adeadb573eb8c78"
    artifact_sha256 = "b" * 64

    def score(self, query: str, chunks: Any) -> list[float]:
        del query
        return [1.0] * len(chunks)

    def returned_indices(self, query: str, chunks: Any, candidate_limit: int) -> list[int]:
        del query
        return list(range(min(len(chunks), candidate_limit)))


class _SummaryArtifact:
    model_id = "meta-llama/Llama-3-summary"
    source_revision = "423e8c63ce16ca7122f27bc8a03659b4ccfa268d"
    artifact_sha256 = "c" * 64

    def function_summary(self, record: Any) -> str:
        return record.qualified_name

    def summarize_query(self, task_id: str, code: str) -> str:
        return f"{task_id}:{code}"


def _runner(tmp_path: Path, spec: MethodSpec) -> tuple[ExperimentRunner, Any, Any]:
    project = create_mini_project(tmp_path, "python")
    config = ExperimentConfig(
        experiment_name="baseline-wiring",
        dataset=DatasetConfig(
            language="python",
            task_file=project.task_file.relative_to(tmp_path).as_posix(),
            repositories_root="data/repositories",
            expected_tasks=1,
        ),
        methods=(spec,),
        runtime=RuntimeConfig(no_api=True),
    )
    runner = ExperimentRunner(config, project_root=tmp_path, options=RunOptions(no_api=True))
    records = load_crosscodeeval(project.task_file, language="python")
    targets = benchmark_targets(records)
    base = runner._base_repository(project.repository_name, targets)
    return runner, records[0].task, base


def _write_lock(
    tmp_path: Path,
    task: Any,
    repository_revision: str,
    entries: list[tuple[str, str, str]],
) -> None:
    rows = [
        {
            "artifact_sha256": digest,
            "kind": kind,
            "path": path.format(repository=task.repository, task_id=task.task_id),
            "repository": task.repository,
            "repository_revision": repository_revision,
            "task_id": task.task_id,
        }
        for kind, path, digest in entries
    ]
    rows.sort(key=lambda row: (row["kind"], row["repository"], row["task_id"], row["path"]))
    path = tmp_path / "artifacts" / "artifact-lock.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"entries": rows, "schema": BASELINE_ARTIFACT_LOCK_SCHEMA}, sort_keys=True),
        encoding="utf-8",
    )


def test_reacc_task_artifacts_are_injected_with_exact_revision_and_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = MethodSpec(
        name="reacc",
        profile="official_python",
        fidelity="upstream",
        options={
            "artifact_lock_manifest": "artifacts/artifact-lock.json",
            "dense_artifact": "artifacts/{repository}/{task_id}.dense.json",
            "sparse_artifact": "artifacts/{repository}/{task_id}.sparse.json",
        },
    )
    runner, task, base = _runner(tmp_path, spec)
    _write_lock(
        tmp_path,
        task,
        TaskVisibleRepository(base, task).revision().revision,
        [
            ("reacc-dense-max8", "artifacts/{repository}/{task_id}.dense.json", "a" * 64),
            ("reacc-sparse", "artifacts/{repository}/{task_id}.sparse.json", "b" * 64),
        ],
    )
    calls: list[tuple[str, Path, str]] = []

    def dense_loader(path: Path, *, expected_repository_revision: str, **_kwargs: Any) -> _DenseArtifact:
        calls.append(("dense", path, expected_repository_revision))
        return _DenseArtifact()

    def sparse_loader(path: Path, *, expected_repository_revision: str, **_kwargs: Any) -> _SparseArtifact:
        calls.append(("sparse", path, expected_repository_revision))
        return _SparseArtifact()

    monkeypatch.setattr("archgen.runner.load_reacc_dense_score_artifact", dense_loader)
    monkeypatch.setattr("archgen.runner.load_reacc_sparse_score_artifact", sparse_loader)
    adapters = runner._task_baseline_adapters(spec, task, base)
    assert adapters.reacc_dense is not None and adapters.reacc_sparse is not None
    assert [call[0] for call in calls] == ["dense", "sparse"]
    assert all(call[2] == TaskVisibleRepository(base, task).revision().revision for call in calls)
    assert calls[0][1] == tmp_path / "artifacts" / task.repository / f"{task.task_id}.dense.json"

    method = runner._make_method(
        spec,
        MockCodeGenerator("python"),
        None,
        baseline_adapters=adapters,
    )
    assert method.dense_adapter is adapters.reacc_dense
    assert method.sparse_adapter is adapters.reacc_sparse
    # Baseline and +ArchGen share the same immutable cache family.
    assert runner._task_baseline_adapters(spec, task, base) is adapters
    assert len(calls) == 2

    records = load_crosscodeeval(runner.task_file, language="python")
    targets = benchmark_targets(records)
    contract = runner._execution_contract(records, records, targets)
    lock_snapshot = contract["baseline_artifact_locks"]["artifacts/artifact-lock.json"]
    assert lock_snapshot["sha256"] == contract["baseline_artifacts"]["artifacts/artifact-lock.json"]
    assert [entry["kind"] for entry in lock_snapshot["entries"]] == [
        "reacc-dense-max8",
        "reacc-sparse",
    ]


def test_infercom_summary_artifact_is_injected_and_checksum_is_hard_pinned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = MethodSpec(
        name="infercom",
        profile="draft_uer_fsr_api",
        fidelity="upstream",
        options={
            "artifact_lock_manifest": "artifacts/artifact-lock.json",
            "draft_artifact": "artifacts/draft-replay.json",
            "draft_artifact_sha256": "d" * 64,
            "draft_mode": "live_verify",
            "draft_provider_id": "deepseek-official",
            "summary_artifact": "artifacts/{repository}/{task_id}.summary.json",
        },
    )
    runner, task, base = _runner(tmp_path, spec)
    _write_lock(
        tmp_path,
        task,
        TaskVisibleRepository(base, task).revision().revision,
        [("infercom-summaries", "artifacts/{repository}/{task_id}.summary.json", "0" * 64)],
    )
    monkeypatch.setattr(
        "archgen.runner.load_infercom_summary_artifact",
        lambda path, *, expected_repository_revision, **kwargs: _SummaryArtifact(),
    )
    monkeypatch.setattr("archgen.runner._load_infercom_draft_artifact", lambda spec, project_root: object())
    with pytest.raises(ValueError, match="checksum"):
        runner._task_baseline_adapters(spec, task, base)


def test_artifact_template_cannot_escape_even_with_hostile_identifiers(tmp_path: Path) -> None:
    path = _artifact_template_path(
        tmp_path,
        "artifacts/{repository}/{task_id}.json",
        repository="../../outside",
        task_id="../task",
    )
    assert tmp_path.resolve() in path.parents
    assert ".." not in path.parts


def test_artifact_template_rejects_an_internal_symlink_component(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "linked").symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic links"):
        _artifact_template_path(
            tmp_path,
            "linked/{repository}/{task_id}.json",
            repository="repo",
            task_id="task",
        )


def test_formal_lock_preflight_requires_manifest_and_model_identity_digests(tmp_path: Path) -> None:
    spec = MethodSpec(
        name="reacc",
        profile="official_python",
        fidelity="upstream",
        options={
            "artifact_lock_manifest": "artifacts/artifact-lock.json",
            "dense_artifact": "artifacts/{repository}/{task_id}.dense.json",
            "sparse_artifact": "artifacts/{repository}/{task_id}.sparse.json",
        },
    )
    runner, _task, _base = _runner(tmp_path, spec)
    errors = _validate_baseline_lock_manifests(runner.config, tmp_path)
    assert any("model/backend lock is incomplete" in error for error in errors)
    assert any("configured SHA-256" in error for error in errors)


def test_infercom_derived_summaries_are_audited_before_embedding(tmp_path: Path) -> None:
    spec = MethodSpec(
        name="infercom",
        profile="draft_uer_fsr_api",
        fidelity="upstream",
        options={
            "artifact_lock_manifest": "artifacts/artifact-lock.json",
            "draft_artifact": "artifacts/draft-replay.json",
            "draft_mode": "live_verify",
            "draft_provider_id": "deepseek-official",
            "summary_artifact": "artifacts/{repository}/{task_id}.json",
        },
    )
    runner, task, _base = _runner(tmp_path, spec)
    del runner
    forbidden = "UNIQUE_GROUNDTRUTH_CANARY_4319"

    class LeakingSummary(_SummaryArtifact):
        def summarize_query(self, task_id: str, code: str) -> str:
            del task_id, code
            return forbidden

    adapters = _audited_baseline_adapters(
        TaskBaselineAdapters(infercom_summary=LeakingSummary()),
        LeakageGuard.for_task(task, EvaluationLabel(groundtruth=forbidden)),
    )
    assert adapters.infercom_summary is not None
    with pytest.raises(LeakageDetected):
        adapters.infercom_summary.summarize_query(task.task_id, "safe draft")


class _DiagnosticGenerator:
    model_id = "deepseek-v4-pro"

    def __init__(self, response: str, diagnostics: dict[str, Any]) -> None:
        self.response = response
        self.diagnostics = diagnostics
        self.calls = 0

    def generate(self, prompt: str, *, request_metadata: Any = None) -> str:
        del prompt, request_metadata
        self.calls += 1
        return self.response

    def consume_diagnostics(self) -> dict[str, Any]:
        value = dict(self.diagnostics)
        self.diagnostics = {}
        return value


def test_live_infercom_draft_is_measured_and_bound_to_sealed_result() -> None:
    sealed = _DiagnosticGenerator(
        "return value",
        {"cache_hit": True, "network": False, "retry_count": 0, "replay": True},
    )
    live = _DiagnosticGenerator(
        "```python\nreturn value\n```",
        {"cache_hit": False, "network": True, "retry_count": 2},
    )
    generator = _LiveVerifiedDraftGenerator(live, sealed)

    assert generator.generate("prompt", request_metadata={"task_id": "t", "stage": "draft"}) == "return value"
    assert sealed.calls == live.calls == 1
    diagnostics = generator.consume_diagnostics()
    assert diagnostics["network"] is True
    assert diagnostics["retry_count"] == 2
    assert diagnostics["live_verified"] is True
    assert diagnostics["sealed_replay"]["replay"] is True


def test_live_infercom_draft_mismatch_fails_closed() -> None:
    sealed = _DiagnosticGenerator("expected", {})
    live = _DiagnosticGenerator("different", {})

    with pytest.raises(InferComDraftReplayError, match="differs"):
        _LiveVerifiedDraftGenerator(live, sealed).generate(
            "prompt",
            request_metadata={"task_id": "t", "stage": "draft"},
        )
