from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from archgen.baseline_artifacts import BaselineArtifactError
from archgen.config import (
    DatasetConfig,
    ExperimentConfig,
    MethodSpec,
    ReACCProducerReceiptsConfig,
    UpstreamProducerReceiptsConfig,
)
from archgen.datasets import DatasetRecord
from archgen.reporting import (
    ManifestValidationError,
    _embedded_json_sha256,
    _require_embedded_json_sha256,
    _required_upstream_producer_families,
    _validate_external_preparation_timing,
    _validate_reacc_receipt_lock_entries,
)
from archgen.runner import (
    UPSTREAM_PRODUCER_RECEIPT_LOCK_SCHEMA,
    _implementation_snapshot,
    _load_reacc_receipt_lock,
    _producer_identity_matches_method,
)
from archgen.types import CompletionTask, EvaluationLabel

ROOT = Path(__file__).resolve().parents[2]


def _builder_module() -> object:
    path = ROOT / "scripts" / "build_upstream_receipt_lock.py"
    spec = importlib.util.spec_from_file_location("_archgen_receipt_lock_builder_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _record(task_id: str = "task-1") -> DatasetRecord:
    return DatasetRecord(
        task=CompletionTask(
            task_id=task_id,
            repository="repo",
            language="python",
            file_path="target.py",
            prefix="return ",
            cursor_prefix="return ",
        ),
        label=EvaluationLabel(groundtruth="value"),
    )


def _manifest(entries: list[dict[str, str]]) -> bytes:
    payload = {
        "schema": UPSTREAM_PRODUCER_RECEIPT_LOCK_SCHEMA,
        "producer_kind": "reacc",
        "entries": entries,
    }
    return (json.dumps(payload, sort_keys=True, separators=(",", ":"), indent=2) + "\n").encode()


def _config(root: Path, digest: str) -> ExperimentConfig:
    del root
    return ExperimentConfig(
        dataset=DatasetConfig(language="python", task_file="tasks.jsonl", expected_tasks=1),
        methods=(MethodSpec(name="zero_shot", profile="task_original_prefix", fidelity="native"),),
        upstream_producer_receipts=UpstreamProducerReceiptsConfig(
            reacc=ReACCProducerReceiptsConfig(
                dependency_id="reacc-fixture-lock",
                dependency_lock_sha256="a" * 64,
                producer_receipt="artifacts/{repository}/{task_id}.producer.json",
                conversion_receipt="artifacts/{repository}/{task_id}.conversion.json",
                receipt_lock_manifest="artifacts/receipt-lock.json",
                receipt_lock_manifest_sha256=digest,
            )
        ),
    )


def test_reacc_receipt_lock_requires_exact_stable_task_coverage(tmp_path: Path) -> None:
    entry = {
        "repository": "repo",
        "task_id": "task-1",
        "producer_receipt_path": "artifacts/repo/task-1.producer.json",
        "producer_receipt_sha256": "b" * 64,
        "conversion_receipt_path": "artifacts/repo/task-1.conversion.json",
        "conversion_receipt_sha256": "c" * 64,
    }
    raw = _manifest([entry])
    path = tmp_path / "artifacts" / "receipt-lock.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    config = _config(tmp_path, hashlib.sha256(raw).hexdigest())
    payload, observed = _load_reacc_receipt_lock(config, tmp_path, [_record()])
    assert payload["entries"] == [entry]
    assert observed == hashlib.sha256(raw).hexdigest()

    with pytest.raises(ValueError, match="exactly cover"):
        _load_reacc_receipt_lock(config, tmp_path, [_record(), _record("task-2")])


def test_receipt_lock_builder_publication_is_write_once(tmp_path: Path) -> None:
    module = _builder_module()
    destination = tmp_path / "receipt-lock.json"
    payload = {"schema": UPSTREAM_PRODUCER_RECEIPT_LOCK_SCHEMA, "producer_kind": "reacc", "entries": []}
    raw = module._canonical_bytes(payload)  # type: ignore[attr-defined]
    assert hashlib.sha256(raw).hexdigest() == _embedded_json_sha256(payload, style="receipt_lock")
    module._publish_exclusive(destination, raw)  # type: ignore[attr-defined]
    assert destination.read_bytes() == raw
    with pytest.raises(ValueError, match="overwrite"):
        module._publish_exclusive(destination, b"second")  # type: ignore[attr-defined]
    assert destination.read_bytes() == raw


@pytest.mark.parametrize(
    ("methods", "expected"),
    (
        ([{"name": "hcp_archgen", "fidelity": "upstream"}], ()),
        ([{"name": "reacc_archgen", "fidelity": "upstream"}], ("reacc",)),
        (
            [
                {"name": "reacc", "fidelity": "upstream"},
                {"name": "infercom_archgen", "fidelity": "upstream"},
            ],
            ("reacc", "infercom"),
        ),
    ),
)
def test_formal_profiles_require_only_their_configured_producer_families(
    methods: list[dict[str, str]],
    expected: tuple[str, ...],
) -> None:
    assert _required_upstream_producer_families(methods) == expected


def test_reporter_replays_receipt_lock_templates_coverage_and_order() -> None:
    config = {
        "producer_receipt": "artifacts/{repository}/{task_id}.producer.json",
        "conversion_receipt": "artifacts/{repository}/{task_id}.conversion.json",
    }
    entries = [
        {
            "repository": repository,
            "task_id": task_id,
            "producer_receipt_path": f"artifacts/{repository}/{task_id}.producer.json",
            "producer_receipt_sha256": digest,
            "conversion_receipt_path": f"artifacts/{repository}/{task_id}.conversion.json",
            "conversion_receipt_sha256": digest,
        }
        for repository, task_id, digest in (("a", "1", "a" * 64), ("b", "2", "b" * 64))
    ]
    _validate_reacc_receipt_lock_entries(entries, config, [("a", "1"), ("b", "2")])
    with pytest.raises(ManifestValidationError, match="coverage/order"):
        _validate_reacc_receipt_lock_entries(list(reversed(entries)), config, [("a", "1"), ("b", "2")])
    tampered = [dict(entries[0]), dict(entries[1])]
    tampered[0]["producer_receipt_path"] = "artifacts/a/wrong.producer.json"
    with pytest.raises(ManifestValidationError, match="entry is malformed"):
        _validate_reacc_receipt_lock_entries(tampered, config, [("a", "1"), ("b", "2")])


def test_external_preparation_timing_cannot_be_reclassified_or_nested() -> None:
    receipt = {
        "timing": {
            "total_wall_seconds": 2.5,
            "producer_wall_seconds": 2.0,
        }
    }
    valid = {
        "external_fine_offline_timing": {
            "classification": "fine_offline_external_preparation",
            "aggregation": "sum_of_independent_receipt_wall_spans",
            "receipt_count": 1,
            "total_wall_seconds": 2.5,
            "producer_wall_seconds": 2.0,
            "included_in_method_fine_retrieval": False,
        }
    }
    _validate_external_preparation_timing("reacc", valid, [receipt])
    valid["external_fine_offline_timing"]["included_in_method_fine_retrieval"] = True
    with pytest.raises(ManifestValidationError, match="timing is inconsistent"):
        _validate_external_preparation_timing("reacc", valid, [receipt])


def test_reporter_rejects_embedded_receipt_tampering_with_an_unchanged_sha() -> None:
    payload = {"status": "success", "producer_kind": "reacc"}
    digest = _embedded_json_sha256(payload, style="producer")
    _require_embedded_json_sha256(payload, digest, style="producer", label="fixture receipt")
    payload["status"] = "failed"
    with pytest.raises(ManifestValidationError, match="embedded bytes drifted"):
        _require_embedded_json_sha256(payload, digest, style="producer", label="fixture receipt")


def test_implementation_snapshot_binds_source_and_resolved_dependency_bytes() -> None:
    snapshot = _implementation_snapshot(ROOT)
    assert snapshot["archgen_source_tree_sha256"] is not None
    assert snapshot["cceval_source_tree_sha256"] is not None
    assert snapshot["resolved_requirements_sha256"] == hashlib.sha256(
        (ROOT / "requirements.lock").read_bytes()
    ).hexdigest()
    assert snapshot["resolved_requirements_sha256"] == snapshot["expected_resolved_requirements_sha256"]


def test_formal_infercom_upstream_rejects_adapted_summary_backend() -> None:
    spec = MethodSpec.model_construct(
        name="infercom",
        profile="upstream",
        fidelity="upstream",
        options={
            "summary_model_id": "reviewed/model",
            "summary_model_revision": "reviewed-revision",
            "summary_model_checksum_sha256": "a" * 64,
            "summary_backend_id": "archgen.infercom.adapted-transformers-local",
            "summary_backend_version": "4.57.3",
            "summary_backend_config_sha256": "b" * 64,
        },
    )
    receipt = {
        "identity": {
            "model": {
                "model_id": "reviewed/model",
                "model_revision": "reviewed-revision",
                "model_checksum_sha256": "a" * 64,
            },
            "backends": [
                {
                    "role": "summary",
                    "backend_id": "archgen.infercom.adapted-transformers-local",
                    "backend_version": "4.57.3",
                    "backend_config_sha256": "b" * 64,
                }
            ],
        }
    }
    with pytest.raises(BaselineArtifactError, match="cannot consume the adapted"):
        _producer_identity_matches_method("infercom", receipt, spec)
