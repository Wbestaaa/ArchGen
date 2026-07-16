from __future__ import annotations

from archgen.config import DatasetConfig, ExperimentConfig, MethodSpec, RuntimeConfig
from archgen.runner import ResolvedRuntime, _execution_mode


def _runtime(*, no_api: bool) -> ResolvedRuntime:
    return ResolvedRuntime(
        no_api=no_api,
        dry_run=False,
        seed=42,
        workers=1,
        max_cost_usd=1.0,
        output_dir=RuntimeConfig().output_dir,
        warmup_runs=0,
        repetitions=1,
        fail_fast=True,
    )


def _config(method: MethodSpec) -> ExperimentConfig:
    return ExperimentConfig(
        dataset=DatasetConfig(language="python", task_file="tasks.jsonl", expected_tasks=1),
        methods=(method,),
    )


def test_execution_mode_never_labels_adapted_paid_subset_as_formal() -> None:
    adapted = _config(MethodSpec(name="reacc", profile="adapted", fidelity="adapted"))
    assert _execution_mode(adapted, _runtime(no_api=False)) == "api_pilot"
    assert _execution_mode(adapted, _runtime(no_api=True)) == "no_api_smoke"


def test_execution_mode_labels_upstream_paid_run_as_formal() -> None:
    upstream = _config(
        MethodSpec(
            name="reacc",
            profile="official_python",
            fidelity="upstream",
            options={
                "artifact_lock_manifest": "artifact-lock.json",
                "dense_artifact": "dense.json",
                "sparse_artifact": "sparse.json",
            },
        )
    )
    assert _execution_mode(upstream, _runtime(no_api=False)) == "formal_api"
