from __future__ import annotations

import json
import math
from pathlib import Path

import archgen.runner as runner_module
from archgen.config import DatasetConfig, ExperimentConfig, MethodSpec, RuntimeConfig, StaticAnalysisConfig
from archgen.runner import RunOptions, estimate_experiment


class _OfflineCounter:
    """Small deterministic stand-in; estimator behavior must not need model files."""

    approximate = True

    def __init__(self, _config: object) -> None:
        pass

    @staticmethod
    def count(text: str) -> int:
        return math.ceil(len(text) / 3) if text else 0


def _project(tmp_path: Path) -> tuple[Path, Path]:
    repository = tmp_path / "repositories" / "demo"
    (repository / "pkg").mkdir(parents=True)
    (repository / "target.py").write_text("result = helper()\n", encoding="utf-8")
    (repository / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (repository / "pkg" / "b.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    task_file = tmp_path / "tasks.jsonl"
    task_file.write_text(
        json.dumps(
            {
                "prompt": "result = helper(",
                "groundtruth": ")",
                "right_context": "\n",
                "metadata": {
                    "task_id": "task-1",
                    "repository": "demo",
                    "file": "target.py",
                    "context_start_lineno": 0,
                    "groundtruth_start_lineno": 1,
                    "right_context_start_lineno": 2,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return task_file, repository


def _config(
    tmp_path: Path,
    methods: tuple[MethodSpec, ...],
) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="dry-run-estimator-test",
        dataset=DatasetConfig(
            language="python",
            task_file="tasks.jsonl",
            repositories_root="repositories",
            expected_tasks=1,
        ),
        static_analysis=StaticAnalysisConfig(run_enre=False),
        methods=methods,
        runtime=RuntimeConfig(
            no_api=True,
            dry_run=True,
            max_cost_usd=0.0,
            workers=2,
            warmup_runs=1,
            repetitions=2,
        ),
    )


def _estimate(tmp_path: Path, config: ExperimentConfig, monkeypatch: object) -> dict[str, object]:
    monkeypatch.setattr(runner_module, "DeepSeekTokenCounter", _OfflineCounter)
    return estimate_experiment(config, project_root=tmp_path, options=RunOptions(no_api=True, dry_run=True))


def test_estimator_stats_regular_sources_without_opening_them_or_following_symlinks(
    tmp_path: Path,
    monkeypatch,
) -> None:
    task_file, repository = _project(tmp_path)
    (repository / "linked.py").symlink_to(repository / "pkg" / "a.py")
    (repository / "linked-directory").symlink_to(repository / "pkg", target_is_directory=True)

    original_open = Path.open

    def guarded_open(path: Path, *args: object, **kwargs: object):
        if path == repository or repository in path.parents:
            raise AssertionError(f"dry-run opened repository source: {path}")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    assert task_file.is_file()
    estimate = _estimate(
        tmp_path,
        _config(
            tmp_path,
            (MethodSpec(name="zero_shot", profile="task_original_prefix", fidelity="native"),),
        ),
        monkeypatch,
    )

    assert estimate["source_files"] == 3
    assert estimate["opaque_benchmark_targets"] == 1
    assert estimate["hcp_embedding"]["document_inputs"] == 0


def test_priced_hcp_pair_counts_methods_trials_and_embedding_spend_independently(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _project(tmp_path)
    options = {
        "embedding_model": "text-embedding-ada-002",
        "embedding_api_key_env": "HCP_EMBEDDING_API_KEY",
        "cost_per_million_tokens": 0.1,
        "top_p": 0.1,
    }
    estimate = _estimate(
        tmp_path,
        _config(
            tmp_path,
            (
                MethodSpec(name="hcp", profile="upstream", fidelity="upstream", options=options),
                MethodSpec(name="hcp_archgen", profile="upstream", fidelity="upstream", options=options),
            ),
        ),
        monkeypatch,
    )
    embedding = estimate["hcp_embedding"]

    # Two safe files are embedded once per method; one query is issued for
    # each of two methods and three timing trials.
    assert embedding["document_inputs"] == 4
    assert embedding["query_inputs"] == 6
    assert embedding["document_calls"] == 2
    assert embedding["query_calls"] == 6
    assert embedding["total_calls"] == 8
    assert estimate["calls"]["total_api"] == estimate["calls"]["total_deepseek"] + 8
    assert embedding["estimated_total_cost_usd"] == embedding["priced_subtotal_usd"]
    assert embedding["estimated_total_cost_usd"] > 0
    assert estimate["priced_api_cost_is_complete"] is True
    assert estimate["estimated_total_api_cost_usd_cache_miss"] == estimate[
        "estimated_priced_api_cost_usd_cache_miss"
    ]
    assert estimate["unpriced_api_components"] == []


def test_unpriced_hcp_is_explicit_and_does_not_masquerade_as_a_total_cost(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _project(tmp_path)
    estimate = _estimate(
        tmp_path,
        _config(
            tmp_path,
            (MethodSpec(name="hcp", profile="upstream", fidelity="upstream"),),
        ),
        monkeypatch,
    )
    embedding = estimate["hcp_embedding"]

    assert embedding["total_calls"] == 4
    assert embedding["estimated_total_cost_usd"] is None
    assert embedding["unpriced_methods"] == ["hcp"]
    assert estimate["priced_api_cost_is_complete"] is False
    assert estimate["estimated_total_api_cost_usd_cache_miss"] is None
    assert estimate["estimated_priced_api_cost_usd_cache_miss"] == estimate[
        "estimated_deepseek_cost_usd_cache_miss"
    ]
    assert estimate["unpriced_api_components"] == ["HCP text-embedding-ada-002 (hcp)"]
    assert "not a total or hard upper bound" in estimate["priced_api_cost_note"]


def test_no_upstream_hcp_adds_no_embedding_calls_or_unpriced_api_component(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _project(tmp_path)
    estimate = _estimate(
        tmp_path,
        _config(
            tmp_path,
            (MethodSpec(name="zero_shot", profile="task_original_prefix", fidelity="native"),),
        ),
        monkeypatch,
    )

    assert estimate["hcp_embedding"]["total_calls"] == 0
    assert estimate["hcp_embedding"]["estimated_total_cost_usd"] == 0.0
    assert estimate["calls"]["total_api"] == estimate["calls"]["total_deepseek"]
    assert estimate["priced_api_cost_is_complete"] is True
    assert estimate["unpriced_api_components"] == []


def test_infercom_live_verify_counts_real_trials_and_one_time_draft_staging(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _project(tmp_path)
    common = {
        "artifact_lock_manifest": "artifacts/infercom-lock.json",
        "draft_artifact": "artifacts/infercom-drafts.json",
        "draft_mode": "live_verify",
        "draft_provider_id": "deepseek-official",
        "summary_artifact": "artifacts/{repository}/{task_id}.json",
    }
    estimate = _estimate(
        tmp_path,
        _config(
            tmp_path,
            (
                MethodSpec(
                    name="infercom",
                    profile="draft_uer_fsr_api",
                    fidelity="upstream",
                    options=common,
                ),
                MethodSpec(
                    name="infercom_archgen",
                    profile="draft_uer_fsr_api",
                    fidelity="upstream",
                    options=common,
                ),
            ),
        ),
        monkeypatch,
    )

    # One selected task, two methods, and three warm-up/measured trials.
    assert estimate["calls"]["infercom_drafts"] == 6
    assert estimate["calls"]["infercom_draft_replays"] == 6
    # Baseline and +ArchGen share one sealed task entry prepared outside the
    # experiment; it is not multiplied by method or timing repetition.
    assert estimate["calls"]["infercom_draft_staging_if_missing"] == 1
    assert estimate["infercom_draft_preparation"]["included_in_experiment_cost"] is False


def test_infercom_sealed_replay_is_costed_as_diagnostic_without_live_calls(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _project(tmp_path)
    estimate = _estimate(
        tmp_path,
        _config(
            tmp_path,
            (
                MethodSpec(
                    name="infercom",
                    profile="draft_uer_fsr_api",
                    fidelity="upstream",
                    options={
                        "artifact_lock_manifest": "artifacts/infercom-lock.json",
                        "draft_artifact": "artifacts/infercom-drafts.json",
                        "draft_mode": "sealed_replay",
                        "draft_provider_id": "deepseek-official",
                        "summary_artifact": "artifacts/{repository}/{task_id}.json",
                    },
                ),
            ),
        ),
        monkeypatch,
    )

    assert estimate["calls"]["infercom_drafts"] == 0
    assert estimate["calls"]["infercom_draft_replays"] == 3
    assert estimate["calls"]["infercom_draft_staging_if_missing"] == 1


def test_estimator_is_deterministic(tmp_path: Path, monkeypatch) -> None:
    _project(tmp_path)
    config = _config(
        tmp_path,
        (MethodSpec(name="hcp", profile="upstream", fidelity="upstream"),),
    )

    first = _estimate(tmp_path, config, monkeypatch)
    second = _estimate(tmp_path, config, monkeypatch)

    assert first == second
