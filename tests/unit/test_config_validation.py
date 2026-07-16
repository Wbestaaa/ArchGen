from __future__ import annotations

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from archgen.config import (
    CoarseRetrievalConfig,
    DatasetConfig,
    DeepSeekConfig,
    EmbeddingConfig,
    ExperimentConfig,
    InferComProducerReceiptConfig,
    MethodSpec,
    ReACCProducerReceiptsConfig,
    ReACCRetrieverConfig,
    RecoveryConfig,
    StaticAnalysisConfig,
    load_config,
)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_scientific_controls_are_rejected(value: float) -> None:
    for factory, kwargs in (
        (RecoveryConfig, {"semantic_cosine_threshold": value}),
        (RecoveryConfig, {"resolution": value}),
        (CoarseRetrievalConfig, {"lambda": value}),
        (CoarseRetrievalConfig, {"alpha": value}),
        (CoarseRetrievalConfig, {"rho": value}),
        (DeepSeekConfig, {"temperature": value}),
    ):
        with pytest.raises(ValidationError):
            factory.model_validate(kwargs)


def test_relation_weights_exactly_cover_configured_types() -> None:
    with pytest.raises(ValidationError, match="exactly cover"):
        StaticAnalysisConfig(relation_types=("Import",), relation_weights={"Use": 1.0})
    with pytest.raises(ValidationError, match="finite"):
        StaticAnalysisConfig(
            relation_weights={
                "Import": 1.0,
                "Inherit": 1.0,
                "Implement": 1.0,
                "Contain": 1.0,
                "Define": 1.0,
                "Use": math.nan,
            }
        )


def test_locked_chunk_and_budget_boundaries() -> None:
    with pytest.raises(ValidationError, match="300-whitespace-token"):
        MethodSpec(name="reacc", chunk_tokens=299)
    with pytest.raises(ValidationError, match="fixed coarse budget"):
        CoarseRetrievalConfig(budget=6)
    with pytest.raises(ValidationError, match="batch_size"):
        EmbeddingConfig(batch_size=0)


def test_reacc_checkpoint_identity_is_the_hugging_face_model_revision() -> None:
    checkpoint = ReACCRetrieverConfig()
    assert checkpoint.model_id == "microsoft/reacc-py-retriever"
    assert checkpoint.revision == "de6f2dd28daea74432154cb14d78859e4bda6198"
    with pytest.raises(ValidationError):
        ReACCRetrieverConfig(model_id="microsoft/ReACC-retriever")
    with pytest.raises(ValidationError):
        ReACCRetrieverConfig(revision="5d998ff")


def _dataset(language: str = "python") -> DatasetConfig:
    return DatasetConfig(language=language, task_file="tasks.jsonl", expected_tasks=1)


def test_method_fidelity_order_and_archgen_pair_are_locked() -> None:
    with pytest.raises(ValidationError, match="paper order"):
        ExperimentConfig(
            dataset=_dataset(),
            methods=(
                MethodSpec(
                    name="reacc",
                    profile="official_python",
                    fidelity="upstream",
                    options={
                        "artifact_lock_manifest": "artifact-lock.json",
                        "dense_artifact": "dense.json",
                        "sparse_artifact": "sparse.json",
                    },
                ),
                MethodSpec(name="zero_shot", profile="task_original_prefix", fidelity="native"),
            ),
        )
    with pytest.raises(ValidationError, match="requires fidelity='faithful_port'"):
        ExperimentConfig(
            dataset=_dataset("java"),
            methods=(MethodSpec(name="reacc", profile="java_faithful_port", fidelity="upstream"),),
        )
    with pytest.raises(ValidationError, match="share all retrieval"):
        ExperimentConfig(
            dataset=_dataset(),
            methods=(
                MethodSpec(name="hcp", profile="upstream", fidelity="upstream", retrieval_top_k=5),
                MethodSpec(name="hcp_archgen", profile="upstream", fidelity="upstream", retrieval_top_k=4),
            ),
        )


def test_method_options_reject_unknown_and_cross_method_keys() -> None:
    with pytest.raises(ValidationError, match="unsupported options"):
        MethodSpec(name="random_all", options={"seed": 42})
    with pytest.raises(ValidationError, match="unsupported options"):
        MethodSpec(name="hcp", profile="upstream", fidelity="upstream", options={"dense_artifact": "a.json"})
    with pytest.raises(ValidationError, match="unsupported options"):
        MethodSpec(
            name="reacc",
            profile="java_faithful_port",
            fidelity="faithful_port",
            options={"dense_artifact": "a.json"},
        )


@pytest.mark.parametrize(
    ("option", "value", "message"),
    (
        ("dense_artifact", "/tmp/dense.json", "repository-relative"),
        ("dense_artifact", "artifacts/../dense.json", "repository-relative"),
        ("dense_artifact", 7, "non-empty string"),
        ("dense_artifact", "artifacts/dense.bin", "JSON artifact"),
        ("dense_artifact", "artifacts/{task}/dense.json", "only use repository and task_id"),
        (
            "dense_artifact",
            "artifacts/{repository}/{repository}.json",
            "repository.*at most once",
        ),
        ("dense_artifact_sha256", "A" * 64, "lowercase 64-character"),
        ("dense_artifact_sha256", "a" * 63, "lowercase 64-character"),
    ),
)
def test_reacc_artifact_path_and_sha_are_strict(option: str, value: object, message: str) -> None:
    options: dict[str, object] = {option: value}
    if option.endswith("_sha256"):
        options["dense_artifact"] = "artifacts/baselines/dense.json"
    with pytest.raises(ValidationError, match=message):
        MethodSpec(name="reacc", profile="official_python", fidelity="upstream", options=options)


def test_artifact_sha_requires_its_path_and_lock_options_are_preserved() -> None:
    with pytest.raises(ValidationError, match="requires dense_artifact"):
        MethodSpec(
            name="reacc",
            profile="official_python",
            fidelity="upstream",
            options={"dense_artifact_sha256": "a" * 64},
        )
    options = {
        "artifact_lock_manifest": "artifacts/baselines/infercom/artifact-lock.json",
        "artifact_lock_manifest_sha256": "0" * 64,
        "draft_artifact": "artifacts/baselines/infercom/draft-replay.json",
        "draft_artifact_sha256": "1" * 64,
        "draft_mode": "live_verify",
        "draft_provider_id": "deepseek-official",
        "summary_artifact": "artifacts/baselines/infercom/{repository}/{task_id}.json",
    }
    method = MethodSpec(name="infercom", profile="draft_uer_fsr_api", fidelity="upstream", options=options)
    assert method.options == options


def test_task_templates_require_per_task_lock_entries() -> None:
    with pytest.raises(ValidationError, match="task-templated path"):
        MethodSpec(
            name="infercom",
            profile="draft_uer_fsr_api",
            fidelity="upstream",
            options={
                "artifact_lock_manifest": "artifacts/baselines/artifact-lock.json",
                "draft_artifact": "artifacts/baselines/draft-replay.json",
                "draft_mode": "live_verify",
                "draft_provider_id": "deepseek-official",
                "summary_artifact": "artifacts/{repository}/{task_id}.json",
                "summary_artifact_sha256": "0" * 64,
            },
        )
    with pytest.raises(ValidationError, match="cannot contain task placeholders"):
        MethodSpec(
            name="reacc",
            profile="official_python",
            fidelity="upstream",
            options={
                "artifact_lock_manifest": "artifacts/{repository}/lock.json",
                "dense_artifact": "artifacts/dense.json",
                "sparse_artifact": "artifacts/sparse.json",
            },
        )


def test_upstream_model_identity_locks_are_strict_when_present() -> None:
    with pytest.raises(ValidationError, match="lowercase 64-character"):
        MethodSpec(
            name="reacc",
            profile="official_python",
            fidelity="upstream",
            options={
                "artifact_lock_manifest": "artifacts/lock.json",
                "dense_artifact": "artifacts/dense.json",
                "sparse_artifact": "artifacts/sparse.json",
                "dense_model_checksum_sha256": "NOT-A-DIGEST",
            },
        )


def test_hcp_option_types_are_not_coerced() -> None:
    with pytest.raises(ValidationError, match="top_p must be a number"):
        MethodSpec(name="hcp", profile="adapted", fidelity="adapted", options={"top_p": "0.1"})
    with pytest.raises(ValidationError, match="valid environment variable"):
        MethodSpec(
            name="hcp",
            profile="upstream",
            fidelity="upstream",
            options={"embedding_api_key_env": "bad-name"},
        )


def test_full_python_artifact_options_are_pair_identical() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root / "configs/full/crosscodeeval_python.yaml")
    by_name = {method.name: method for method in config.methods}
    assert by_name["reacc"].options == by_name["reacc_archgen"].options
    assert by_name["infercom"].options == by_name["infercom_archgen"].options
    for name in ("reacc", "infercom"):
        artifact_paths = [
            value
            for key, value in by_name[name].options.items()
            if key in {"dense_artifact", "sparse_artifact", "summary_artifact"}
        ]
        assert artifact_paths
        assert all(path.count("{repository}") == path.count("{task_id}") == 1 for path in artifact_paths)
        assert "artifact_lock_manifest" in by_name[name].options


def test_upstream_receipt_shapes_follow_family_export_granularity() -> None:
    reacc = ReACCProducerReceiptsConfig(
        dependency_id="reacc-py312-lock",
        dependency_lock_sha256="a" * 64,
        producer_receipt="artifacts/reacc/{repository}/{task_id}.producer.json",
        conversion_receipt="artifacts/reacc/{repository}/{task_id}.conversion.json",
        receipt_lock_manifest="artifacts/reacc/receipt-lock.json",
        receipt_lock_manifest_sha256="b" * 64,
    )
    assert "{task_id}" in reacc.producer_receipt
    with pytest.raises(ValidationError, match="repository and task_id"):
        ReACCProducerReceiptsConfig(
            dependency_id="reacc-py312-lock",
            dependency_lock_sha256="a" * 64,
            producer_receipt="artifacts/reacc/all.producer.json",
            conversion_receipt="artifacts/reacc/{repository}/{task_id}.conversion.json",
            receipt_lock_manifest="artifacts/reacc/receipt-lock.json",
            receipt_lock_manifest_sha256="b" * 64,
        )

    infercom = InferComProducerReceiptConfig(
        dependency_id="infercom-py310-lock",
        dependency_lock_sha256="c" * 64,
        producer_receipt="artifacts/infercom/producer.json",
        producer_receipt_sha256="d" * 64,
        conversion_manifest="artifacts/infercom/conversion.json",
        conversion_manifest_sha256="e" * 64,
    )
    assert infercom.producer_receipt_sha256 == "d" * 64
    with pytest.raises(ValidationError, match="full-input-pack"):
        InferComProducerReceiptConfig(
            dependency_id="infercom-py310-lock",
            dependency_lock_sha256="c" * 64,
            producer_receipt="artifacts/infercom/{repository}/{task_id}.json",
            producer_receipt_sha256="d" * 64,
            conversion_manifest="artifacts/infercom/conversion.json",
            conversion_manifest_sha256="e" * 64,
        )


def test_artifact_option_difference_breaks_archgen_pair_parity() -> None:
    with pytest.raises(ValidationError, match="share all retrieval"):
        ExperimentConfig(
            dataset=_dataset(),
            methods=(
                MethodSpec(
                    name="reacc",
                    profile="official_python",
                    fidelity="upstream",
                    options={
                        "artifact_lock_manifest": "artifacts/baselines/artifact-lock.json",
                        "dense_artifact": "artifacts/baselines/a.json",
                        "sparse_artifact": "artifacts/baselines/sparse.json",
                    },
                ),
                MethodSpec(
                    name="reacc_archgen",
                    profile="official_python",
                    fidelity="upstream",
                    options={
                        "artifact_lock_manifest": "artifacts/baselines/artifact-lock.json",
                        "dense_artifact": "artifacts/baselines/b.json",
                        "sparse_artifact": "artifacts/baselines/sparse.json",
                    },
                ),
            ),
        )
