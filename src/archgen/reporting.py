"""Provenance-checked paper artifact generation from immutable run manifests.

This module deliberately has no compatibility reader for the historical
``results/`` tree.  Every input must be a run manifest with a run id and matching
provenance.  Referenced JSON artifacts require an ArtifactStore-style provenance
sidecar whose checksum and run id are verified before use.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .baseline_artifacts import (
    INFERCOM_SOURCE_REVISION,
    INFERCOM_SUMMARY_LOCK_KIND,
    REACC_DENSE_BACKEND_ID,
    REACC_DENSE_LOCK_KIND,
    REACC_DENSE_MODEL_ID,
    REACC_SOURCE_REVISION,
    REACC_SPARSE_BACKEND_ID,
    REACC_SPARSE_LOCK_KIND,
)
from .config import ExperimentConfig
from .dataset_lock import (
    DATASET_LOCK_SCHEMA,
    DATASET_SOURCE_REVISION_PREFIX,
    DEFAULT_DATASET_LOCK_PATH,
    DatasetLockError,
    validate_dataset_source_entry,
)
from .infercom_summary_pipeline import (
    InferComSummaryPipelineError,
    canonical_json_bytes,
    validate_infercom_summary_conversion_manifest,
)
from .protocol import method_safety_deviations, safety_protocol_manifest
from .reacc_input_pack import reacc_scope_protocol_fingerprint
from .reacc_official_results import (
    ReACCOfficialResultError,
    canonical_reacc_conversion_receipt_bytes,
    validate_reacc_conversion_receipt,
)
from .upstream_producer import UpstreamProducerError, validate_upstream_producer_receipt

REPORT_SCHEMA = "archgen.report.v1"
REPORT_PROFILES = ("diagnostic", "formal-main", "formal-ablation")
FORMAL_METHOD_SLUGS = (
    "zero_shot",
    "infile_only",
    "random_all",
    "reacc",
    "infercom",
    "hcp",
    "reacc_archgen",
    "infercom_archgen",
    "hcp_archgen",
)
FORMAL_METHOD_NAMES = (
    "Zero-Shot",
    "InFile-Only",
    "Random-All",
    "ReACC",
    "InferCom",
    "HCP",
    "ReACC+ArchGen",
    "InferCom+ArchGen",
    "HCP+ArchGen",
)
UPSTREAM_PRODUCER_RECEIPT_LOCK_SCHEMA = "archgen.upstream-producer-receipt-lock/v1"
UPSTREAM_SOURCE_ARCHIVES = {
    "reacc": "4da4816c86efdfd1792d90f53ad7106b5b146291dc8af0b4b3c3bcb9dd137274",
    "infercom": "4fff110dcbf136e1a60f7bc2ad7b2e7b77e8a6d4eb02b26c2973951fc4d4108b",
}


class ManifestValidationError(ValueError):
    """A run manifest or linked artifact failed provenance validation."""


class ReportDataError(ValueError):
    """Validated manifests did not contain the data required by a report."""


class OptionalPlotDependencyError(RuntimeError):
    """matplotlib is required only when plot output is requested."""


@dataclass(frozen=True, slots=True)
class RunManifest:
    path: Path
    run_id: str
    provenance: Mapping[str, Any]
    payload: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class ReportRecord:
    run_id: str
    manifest: str
    language: str
    method: str
    config: str
    fidelity: str
    task_count: int
    repository_count: int
    parameters: Mapping[str, Any]
    metrics: Mapping[str, float]
    timings: Mapping[str, Mapping[str, float | int]]


def _portable_manifest_reference(manifest: RunManifest) -> str:
    """Return a non-sensitive, location-independent run-manifest reference.

    Validation continues to use ``RunManifest.path``, which is the resolved
    filesystem path.  Report artifacts only need a traceable presentation
    reference.  Standard run trees retain their project-relative ``runs/...``
    suffix; custom layouts use a run-id URI rather than exposing host paths.
    """

    parts = manifest.path.parts
    run_anchors = [index for index, part in enumerate(parts) if part.casefold() == "runs"]
    if run_anchors:
        return PurePosixPath(*parts[run_anchors[-1] :]).as_posix()
    return f"archgen-run://{manifest.run_id}/{manifest.path.name}"


def _reject_legacy_results(path: Path) -> None:
    if any(part.casefold() == "results" for part in path.resolve().parts):
        raise ManifestValidationError(
            f"legacy results paths are not report inputs; use an immutable run manifest: {path}"
        )


def _read_json_value(path: Path) -> Any:
    _reject_legacy_results(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ManifestValidationError(f"missing report input: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ManifestValidationError(f"invalid JSON report input {path}: {exc}") from exc
    return payload


def _read_json(path: Path) -> Mapping[str, Any]:
    payload = _read_json_value(path)
    if not isinstance(payload, Mapping):
        raise ManifestValidationError(f"JSON report input must be an object: {path}")
    return payload


def discover_run_manifests(inputs: Iterable[str | Path]) -> tuple[Path, ...]:
    """Resolve explicit manifests or discover ``run_manifest.json`` in run dirs."""

    discovered: set[Path] = set()
    for raw_path in inputs:
        path = Path(raw_path).expanduser()
        _reject_legacy_results(path)
        if path.is_dir():
            matches = tuple(path.rglob("run_manifest.json"))
            if not matches and (path / "manifest.json").is_file():
                matches = (path / "manifest.json",)
            if not matches:
                raise ManifestValidationError(f"no run_manifest.json found below {path}")
            for match in matches:
                _reject_legacy_results(match)
                discovered.add(match.resolve())
        elif path.is_file():
            discovered.add(path.resolve())
        else:
            raise ManifestValidationError(f"run manifest input does not exist: {path}")
    if not discovered:
        raise ManifestValidationError("at least one run manifest is required")
    return tuple(sorted(discovered, key=lambda item: item.as_posix()))


def _provenance_run_id(provenance: Mapping[str, Any]) -> str:
    value = provenance.get("run_id", provenance.get("source_run_id", ""))
    return str(value).strip()


def _validate_record_provenance(record: Mapping[str, Any], run_id: str, source: Path) -> None:
    explicit = str(record.get("run_id", run_id)).strip()
    if explicit != run_id:
        raise ManifestValidationError(f"run id mismatch in {source}: expected {run_id!r}, found {explicit!r}")
    if "provenance" in record:
        provenance = record["provenance"]
        if not isinstance(provenance, Mapping):
            raise ManifestValidationError(f"record provenance must be an object in {source}")
        provenance_id = _provenance_run_id(provenance)
        if provenance_id != run_id:
            raise ManifestValidationError(f"record provenance run id mismatch in {source}: {provenance_id!r}")


def _validate_sealed_file(path: Path, run_id: str) -> Mapping[str, Any]:
    sidecar = path.with_suffix(path.suffix + ".provenance.json")
    provenance = _read_json(sidecar)
    if _provenance_run_id(provenance) != run_id:
        raise ManifestValidationError(f"artifact provenance run id mismatch: {path}")
    expected_digest = str(provenance.get("sha256", "")).strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_digest):
        raise ManifestValidationError(f"artifact has no valid sha256 provenance: {path}")
    try:
        actual_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError as exc:
        raise ManifestValidationError(f"sealed artifact is missing: {path}") from exc
    if actual_digest != expected_digest:
        raise ManifestValidationError(f"artifact checksum mismatch: {path}")
    return provenance


def load_run_manifest(path: str | Path, *, require_sidecar: bool = False) -> RunManifest:
    resolved = Path(path).expanduser().resolve()
    payload = _read_json(resolved)
    run_id = str(payload.get("run_id", "")).strip()
    if not run_id:
        raise ManifestValidationError(f"run manifest is missing run_id: {resolved}")
    provenance = payload.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ManifestValidationError(f"run manifest is missing provenance object: {resolved}")
    provenance_id = _provenance_run_id(provenance)
    if provenance_id != run_id:
        raise ManifestValidationError(
            f"manifest/provenance run id mismatch in {resolved}: {run_id!r} != {provenance_id!r}"
        )
    _validate_record_provenance(payload, run_id, resolved)
    if require_sidecar:
        _validate_sealed_file(resolved, run_id)
    return RunManifest(resolved, run_id, dict(provenance), dict(payload))


def load_run_manifests(
    inputs: Iterable[str | Path],
    *,
    require_sidecar: bool = False,
) -> tuple[RunManifest, ...]:
    manifests = tuple(
        load_run_manifest(path, require_sidecar=require_sidecar) for path in discover_run_manifests(inputs)
    )
    identities = [(manifest.run_id, manifest.path.as_posix()) for manifest in manifests]
    if len(identities) != len(set(identities)):
        raise ManifestValidationError("duplicate run manifest input")
    return manifests


def _resolve_linked_artifact(manifest: RunManifest, specification: Any) -> Any:
    if isinstance(specification, str):
        relative = specification
    elif isinstance(specification, Mapping) and isinstance(specification.get("path"), str):
        relative = str(specification["path"])
    else:
        raise ManifestValidationError(f"invalid linked artifact specification in {manifest.path}")
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ManifestValidationError(f"linked artifact escapes run directory: {relative!r}")
    artifact = (manifest.path.parent / relative_path).resolve()
    root = manifest.path.parent.resolve()
    if root != artifact and root not in artifact.parents:
        raise ManifestValidationError(f"linked artifact escapes run directory: {relative!r}")
    _reject_legacy_results(artifact)
    _validate_sealed_file(artifact, manifest.run_id)
    payload = _read_json_value(artifact)
    if isinstance(payload, Mapping):
        _validate_record_provenance(payload, manifest.run_id, artifact)
    return payload


def _artifact_or_embedded(
    manifest: RunManifest,
    key: str,
    record: Mapping[str, Any],
    *,
    allow_embedded: bool = True,
) -> Any:
    if allow_embedded and key in record:
        return record[key]
    artifacts = record.get("artifacts", manifest.payload.get("artifacts", {}))
    if isinstance(artifacts, Mapping) and key in artifacts:
        return _resolve_linked_artifact(manifest, artifacts[key])
    return None


def _unwrap_metrics(value: Any) -> dict[str, float]:
    if not isinstance(value, Mapping):
        return {}
    for wrapper in ("metrics", "aggregate", "summary"):
        nested = value.get(wrapper)
        if isinstance(nested, Mapping) and any(
            name in nested for name in ("EM", "ES", "ID-F1", "exact_match", "identifier_f1")
        ):
            value = nested
            break
    aliases = {
        "exact_match": "EM",
        "edit_similarity": "ES",
        "identifier_precision": "ID-Precision",
        "identifier_recall": "ID-Recall",
        "identifier_f1": "ID-F1",
    }
    result: dict[str, float] = {}
    for raw_name, raw_value in value.items():
        name = aliases.get(str(raw_name), str(raw_name))
        if isinstance(raw_value, bool):
            result[name] = float(raw_value)
        elif isinstance(raw_value, (int, float)) and math.isfinite(float(raw_value)):
            result[name] = float(raw_value)
    return result


def _unwrap_timings(value: Any) -> dict[str, Mapping[str, float | int]]:
    if not isinstance(value, Mapping):
        return {}
    if isinstance(value.get("summary"), Mapping):
        value = value["summary"]
    result: dict[str, Mapping[str, float | int]] = {}
    for name, raw_summary in value.items():
        if isinstance(raw_summary, (int, float)):
            result[str(name)] = {"count": 1, "mean": float(raw_summary)}
            continue
        if not isinstance(raw_summary, Mapping):
            continue
        summary: dict[str, float | int] = {}
        for key, raw_value in raw_summary.items():
            if isinstance(raw_value, bool):
                summary[str(key)] = int(raw_value)
            elif isinstance(raw_value, (int, float)) and math.isfinite(float(raw_value)):
                summary[str(key)] = raw_value
        if "mean" in summary:
            result[str(name)] = summary
    return result


def _nested_value(mapping: Mapping[str, Any], paths: Sequence[Sequence[str]]) -> Any:
    for path in paths:
        value: Any = mapping
        for key in path:
            if not isinstance(value, Mapping) or key not in value:
                break
            value = value[key]
        else:
            return value
    return None


def _parameters(record: Mapping[str, Any], resolved: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    explicit = record.get("parameters")
    if isinstance(explicit, Mapping):
        result.update(explicit)
    lambda_value = _nested_value(
        record,
        (("lambda",), ("lambda_",), ("coarse", "lambda"), ("coarse", "lambda_")),
    )
    if lambda_value is None:
        lambda_value = _nested_value(resolved, (("coarse", "lambda"), ("coarse", "lambda_")))
    if lambda_value is not None:
        result["lambda"] = lambda_value
    k_value = _nested_value(
        record,
        (("K",), ("k",), ("budget",), ("coarse", "budget")),
    )
    if k_value is None:
        k_value = _nested_value(resolved, (("coarse", "budget"),))
    if k_value is not None:
        result["K"] = k_value
    return result


def _require_mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ManifestValidationError(f"{label} must be a JSON object")
    return value


def _artifact_component(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._+-]+", "-", value).strip("-")
    return normalized or "unnamed"


def _render_locked_artifact_path(template: Any, *, repository: str, task_id: str) -> str:
    if not isinstance(template, str):
        raise ManifestValidationError("formal baseline artifact template must be text")
    rendered = template.replace("{repository}", _artifact_component(repository)).replace(
        "{task_id}", _artifact_component(task_id)
    )
    path = Path(rendered)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != rendered or path.suffix != ".json":
        raise ManifestValidationError("formal baseline artifact template resolves to an unsafe path")
    return rendered


def _validate_receipt_model_backend(
    family: str,
    receipt: Mapping[str, Any],
    options: Mapping[str, Any],
) -> None:
    identity = _require_mapping(receipt.get("identity"), label=f"formal {family} producer identity")
    model = _require_mapping(identity.get("model"), label=f"formal {family} producer model")
    raw_backends = identity.get("backends")
    if not isinstance(raw_backends, list):
        raise ManifestValidationError(f"formal {family} producer backends are malformed")
    backends = {
        str(row.get("role")): row
        for row in raw_backends
        if isinstance(row, Mapping)
    }
    if family == "reacc":
        dense = _require_mapping(backends.get("dense"), label="formal ReACC dense backend")
        sparse = _require_mapping(backends.get("sparse"), label="formal ReACC sparse backend")
        valid = (
            model.get("model_id") == REACC_DENSE_MODEL_ID
            and model.get("model_revision") == options.get("dense_model_revision")
            and model.get("model_checksum_sha256") == options.get("dense_model_checksum_sha256")
            and dense.get("backend_id") == REACC_DENSE_BACKEND_ID
            and dense.get("backend_version") == options.get("dense_backend_version")
            and dense.get("backend_config_sha256") is None
            and sparse.get("backend_id") == REACC_SPARSE_BACKEND_ID
            and sparse.get("backend_version") == options.get("sparse_backend_version")
            and sparse.get("backend_config_sha256") == options.get("sparse_backend_config_sha256")
        )
    else:
        summary = _require_mapping(backends.get("summary"), label="formal InferCom summary backend")
        valid = (
            model.get("model_id") == options.get("summary_model_id")
            and model.get("model_revision") == options.get("summary_model_revision")
            and model.get("model_checksum_sha256") == options.get("summary_model_checksum_sha256")
            and summary.get("backend_id") == options.get("summary_backend_id")
            and summary.get("backend_version") == options.get("summary_backend_version")
            and summary.get("backend_config_sha256") == options.get("summary_backend_config_sha256")
        )
    if not valid:
        raise ManifestValidationError(f"formal {family} producer model/backend identity drifted")


def _embedded_json_sha256(payload: Mapping[str, Any], *, style: str) -> str:
    if style == "producer":
        raw = (
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        ).encode("utf-8")
    elif style == "reacc_conversion":
        raw = canonical_reacc_conversion_receipt_bytes(payload)
    elif style == "receipt_lock":
        raw = (
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    elif style == "indented":
        raw = canonical_json_bytes(payload)
    else:  # pragma: no cover - internal closed choice
        raise AssertionError(style)
    return hashlib.sha256(raw).hexdigest()


def _require_embedded_json_sha256(
    payload: Mapping[str, Any],
    expected: Any,
    *,
    style: str,
    label: str,
) -> None:
    if not isinstance(expected, str) or _embedded_json_sha256(payload, style=style) != expected:
        raise ManifestValidationError(f"{label} embedded bytes drifted from the checksum-pinned artifact")


def _validate_external_preparation_timing(
    family: str,
    snapshot: Mapping[str, Any],
    receipts: Sequence[Mapping[str, Any]],
) -> None:
    timing = _require_mapping(
        snapshot.get("external_fine_offline_timing"),
        label=f"formal {family} external preparation timing",
    )
    expected_total = sum(float(receipt["timing"]["total_wall_seconds"]) for receipt in receipts)
    expected_producer = sum(float(receipt["timing"]["producer_wall_seconds"]) for receipt in receipts)
    if (
        set(timing)
        != {
            "classification",
            "aggregation",
            "receipt_count",
            "total_wall_seconds",
            "producer_wall_seconds",
            "included_in_method_fine_retrieval",
        }
        or timing.get("classification") != "fine_offline_external_preparation"
        or timing.get("aggregation") != "sum_of_independent_receipt_wall_spans"
        or timing.get("receipt_count") != len(receipts)
        or timing.get("total_wall_seconds") != expected_total
        or timing.get("producer_wall_seconds") != expected_producer
        or timing.get("included_in_method_fine_retrieval") is not False
    ):
        raise ManifestValidationError(f"formal {family} external preparation timing is inconsistent")


def _required_upstream_producer_families(
    configured_methods: Sequence[Mapping[str, Any]],
) -> tuple[str, ...]:
    required: set[str] = set()
    for method in configured_methods:
        if method.get("fidelity") != "upstream":
            continue
        slug = str(method.get("name", ""))
        if slug.startswith("reacc"):
            required.add("reacc")
        elif slug.startswith("infercom"):
            required.add("infercom")
    return tuple(family for family in ("reacc", "infercom") if family in required)


def _validate_reacc_receipt_lock_entries(
    entries: Sequence[Any],
    family_config: Mapping[str, Any],
    expected_coverage: Sequence[tuple[str, str]],
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    fields = {
        "repository",
        "task_id",
        "producer_receipt_path",
        "producer_receipt_sha256",
        "conversion_receipt_path",
        "conversion_receipt_sha256",
    }
    coverage: list[tuple[str, str]] = []
    producer_locks: set[tuple[str, str]] = set()
    conversion_locks: set[tuple[str, str]] = set()
    for raw in entries:
        row = _require_mapping(raw, label="formal ReACC receipt lock entry")
        repository = str(row.get("repository", ""))
        task_id = str(row.get("task_id", ""))
        if (
            set(row) != fields
            or not repository
            or not task_id
            or row.get("producer_receipt_path")
            != _render_locked_artifact_path(
                family_config.get("producer_receipt"),
                repository=repository,
                task_id=task_id,
            )
            or row.get("conversion_receipt_path")
            != _render_locked_artifact_path(
                family_config.get("conversion_receipt"),
                repository=repository,
                task_id=task_id,
            )
            or re.fullmatch(r"[0-9a-f]{64}", str(row.get("producer_receipt_sha256", ""))) is None
            or re.fullmatch(r"[0-9a-f]{64}", str(row.get("conversion_receipt_sha256", ""))) is None
        ):
            raise ManifestValidationError("formal ReACC receipt lock entry is malformed")
        coverage.append((repository, task_id))
        producer_locks.add((str(row["producer_receipt_path"]), str(row["producer_receipt_sha256"])))
        conversion_locks.add((str(row["conversion_receipt_path"]), str(row["conversion_receipt_sha256"])))
    if (
        coverage != list(expected_coverage)
        or len(producer_locks) != len(entries)
        or len(conversion_locks) != len(entries)
    ):
        raise ManifestValidationError("formal ReACC receipt lock coverage/order is inconsistent")
    return producer_locks, conversion_locks


def _validate_formal_upstream_evidence(
    *,
    resolved: Mapping[str, Any],
    execution: Mapping[str, Any],
    configured_methods: Sequence[Mapping[str, Any]],
    selected_task_set: frozenset[str],
    expected_runtime_artifacts: Sequence[Mapping[str, Any]],
) -> None:
    config_root = _require_mapping(
        resolved.get("upstream_producer_receipts"),
        label="formal upstream producer receipt config",
    )
    evidence = _require_mapping(
        execution.get("upstream_producer_evidence"),
        label="formal upstream producer evidence",
    )
    families = _require_mapping(evidence.get("families"), label="formal upstream producer families")
    required_families = _required_upstream_producer_families(configured_methods)
    if (
        evidence.get("schema_version") != "archgen.upstream-producer-evidence.v1"
        or set(families) != set(required_families)
    ):
        raise ManifestValidationError("formal upstream producer evidence is incomplete")
    task_views = _require_mapping(execution.get("task_views"), label="formal task views")
    expected_coverage = sorted(
        (
            str(_require_mapping(task_views.get(task_id), label="formal task view").get("repository", "")),
            task_id,
        )
        for task_id in selected_task_set
    )
    expected_runtime_by_family = {
        "reacc": sorted(
            (dict(row) for row in expected_runtime_artifacts if str(row.get("kind", "")).startswith("reacc-")),
            key=lambda row: (str(row["repository"]), str(row["task_id"]), str(row["kind"])),
        ),
        "infercom": sorted(
            (dict(row) for row in expected_runtime_artifacts if row.get("kind") == INFERCOM_SUMMARY_LOCK_KIND),
            key=lambda row: (str(row["repository"]), str(row["task_id"]), str(row["kind"])),
        ),
    }
    methods_by_family: dict[str, Mapping[str, Any]] = {}
    for method in configured_methods:
        slug = str(method.get("name", ""))
        family = "reacc" if slug.startswith("reacc") else "infercom" if slug.startswith("infercom") else ""
        if family and method.get("fidelity") == "upstream":
            methods_by_family.setdefault(family, method)

    for family in required_families:
        family_config = _require_mapping(config_root.get(family), label=f"formal {family} producer config")
        snapshot = _require_mapping(families.get(family), label=f"formal {family} producer snapshot")
        method = _require_mapping(methods_by_family.get(family), label=f"formal {family} method")
        options = _require_mapping(method.get("options"), label=f"formal {family} method options")
        if (
            snapshot.get("dependency_id") != family_config.get("dependency_id")
            or snapshot.get("dependency_lock_sha256") != family_config.get("dependency_lock_sha256")
            or re.fullmatch(r"[0-9a-f]{64}", str(snapshot.get("dependency_lock_sha256", ""))) is None
        ):
            raise ManifestValidationError(f"formal {family} producer dependency evidence drifted")
        raw_receipts = snapshot.get("producer_receipts")
        if not isinstance(raw_receipts, list) or not raw_receipts:
            raise ManifestValidationError(f"formal {family} has no producer receipts")
        receipt_payloads: list[Mapping[str, Any]] = []
        for raw_receipt in raw_receipts:
            receipt_entry = _require_mapping(raw_receipt, label=f"formal {family} producer receipt entry")
            if set(receipt_entry) != {"path", "sha256", "payload"} or re.fullmatch(
                r"[0-9a-f]{64}", str(receipt_entry.get("sha256", ""))
            ) is None:
                raise ManifestValidationError(f"formal {family} producer receipt identity is malformed")
            payload = _require_mapping(receipt_entry.get("payload"), label=f"formal {family} receipt payload")
            try:
                validate_upstream_producer_receipt(payload)
            except UpstreamProducerError as error:
                raise ManifestValidationError(f"formal {family} producer receipt is invalid") from error
            _require_embedded_json_sha256(
                payload,
                receipt_entry.get("sha256"),
                style="producer",
                label=f"formal {family} producer receipt",
            )
            source_revision = REACC_SOURCE_REVISION if family == "reacc" else INFERCOM_SOURCE_REVISION
            checkout = _require_mapping(payload.get("checkout"), label=f"formal {family} checkout receipt")
            dependencies = _require_mapping(
                payload.get("dependencies"),
                label=f"formal {family} dependency receipt",
            )
            if (
                payload.get("status") != "success"
                or payload.get("producer_kind") != family
                or checkout.get("expected_revision") != source_revision
                or checkout.get("observed_revision") != source_revision
                or checkout.get("expected_archive_sha256") != UPSTREAM_SOURCE_ARCHIVES[family]
                or checkout.get("observed_archive_sha256") != UPSTREAM_SOURCE_ARCHIVES[family]
                or dependencies.get("dependency_id") != family_config.get("dependency_id")
                or dependencies.get("expected_lock_sha256") != family_config.get("dependency_lock_sha256")
                or dependencies.get("observed_lock_sha256") != family_config.get("dependency_lock_sha256")
            ):
                raise ManifestValidationError(f"formal {family} producer receipt provenance is inconsistent")
            _validate_receipt_model_backend(family, payload, options)
            receipt_payloads.append(payload)

        covered = snapshot.get("covered_tasks")
        if not isinstance(covered, list) or sorted(
            (str(row.get("repository", "")), str(row.get("task_id", "")))
            for row in covered
            if isinstance(row, Mapping)
        ) != expected_coverage or len(covered) != len(expected_coverage):
            raise ManifestValidationError(f"formal {family} receipt coverage is not the complete task set")
        runtime_rows = snapshot.get("runtime_artifacts")
        if not isinstance(runtime_rows, list) or sorted(
            (dict(row) for row in runtime_rows if isinstance(row, Mapping)),
            key=lambda row: (str(row.get("repository", "")), str(row.get("task_id", "")), str(row.get("kind", ""))),
        ) != expected_runtime_by_family[family]:
            raise ManifestValidationError(f"formal {family} producer evidence is not bound to runtime artifacts")
        _validate_external_preparation_timing(family, snapshot, receipt_payloads)

        conversion_raw = snapshot.get("conversion_evidence")
        if family == "reacc":
            lock = _require_mapping(
                snapshot.get("receipt_lock_manifest"),
                label="formal ReACC receipt lock snapshot",
            )
            lock_payload = _require_mapping(lock.get("payload"), label="formal ReACC receipt lock payload")
            if (
                set(lock) != {"path", "sha256", "payload"}
                or lock.get("path") != family_config.get("receipt_lock_manifest")
                or lock.get("sha256") != family_config.get("receipt_lock_manifest_sha256")
                or lock_payload.get("schema") != UPSTREAM_PRODUCER_RECEIPT_LOCK_SCHEMA
                or lock_payload.get("producer_kind") != "reacc"
            ):
                raise ManifestValidationError("formal ReACC receipt lock snapshot is inconsistent")
            _require_embedded_json_sha256(
                lock_payload,
                lock.get("sha256"),
                style="receipt_lock",
                label="formal ReACC receipt lock",
            )
            lock_entries = lock_payload.get("entries")
            if not isinstance(lock_entries, list) or len(lock_entries) != len(expected_coverage):
                raise ManifestValidationError("formal ReACC receipt lock coverage is incomplete")
            if not isinstance(conversion_raw, list) or len(conversion_raw) != len(raw_receipts):
                raise ManifestValidationError("formal ReACC conversion receipt set is incomplete")
            receipt_locks, conversion_locks = _validate_reacc_receipt_lock_entries(
                lock_entries,
                family_config,
                expected_coverage,
            )
            if {(str(row["path"]), str(row["sha256"])) for row in raw_receipts} != receipt_locks:
                raise ManifestValidationError("formal ReACC producer receipts differ from their receipt lock")
            expected_v2 = {
                (str(row["path"]), str(row["sha256"]))
                for row in expected_runtime_by_family["reacc"]
            }
            observed_v2: set[tuple[str, str]] = set()
            for raw_conversion, producer_payload in zip(conversion_raw, receipt_payloads, strict=True):
                conversion_entry = _require_mapping(raw_conversion, label="formal ReACC conversion receipt entry")
                if set(conversion_entry) != {"path", "sha256", "payload"}:
                    raise ManifestValidationError("formal ReACC conversion receipt entry is malformed")
                conversion = _require_mapping(
                    conversion_entry.get("payload"),
                    label="formal ReACC conversion receipt payload",
                )
                try:
                    validate_reacc_conversion_receipt(conversion)
                except ReACCOfficialResultError as error:
                    raise ManifestValidationError("formal ReACC conversion receipt is invalid") from error
                _require_embedded_json_sha256(
                    conversion,
                    conversion_entry.get("sha256"),
                    style="reacc_conversion",
                    label="formal ReACC conversion receipt",
                )
                if (str(conversion_entry["path"]), str(conversion_entry["sha256"])) not in conversion_locks:
                    raise ManifestValidationError("formal ReACC conversion receipt differs from its lock")
                producer_outputs = {
                    str(row["role"]): row
                    for row in producer_payload["outputs"]
                    if isinstance(row, Mapping)
                }
                if (
                    conversion["input_pack"]["sha256"]
                    != producer_payload["input_pack"]["expected_sha256"]
                    or any(
                        conversion["raw_results"][role]["sha256"] != producer_outputs[role]["sha256"]
                        for role in ("dense", "sparse")
                    )
                ):
                    raise ManifestValidationError("formal ReACC producer-to-conversion SHA chain is broken")
                observed_v2.update(
                    (str(row["path"]), str(row["sha256"]))
                    for row in conversion["v2_artifacts"].values()
                )
            if observed_v2 != expected_v2:
                raise ManifestValidationError("formal ReACC conversion receipts differ from runtime v2 artifacts")
        else:
            conversion = _require_mapping(conversion_raw, label="formal InferCom conversion snapshot")
            if (
                set(conversion) != {"path", "sha256", "payload"}
                or conversion.get("path") != family_config.get("conversion_manifest")
                or conversion.get("sha256") != family_config.get("conversion_manifest_sha256")
                or raw_receipts[0].get("path") != family_config.get("producer_receipt")
                or raw_receipts[0].get("sha256") != family_config.get("producer_receipt_sha256")
            ):
                raise ManifestValidationError("formal InferCom producer/conversion config snapshot drifted")
            conversion_payload = _require_mapping(
                conversion.get("payload"),
                label="formal InferCom conversion payload",
            )
            try:
                validate_infercom_summary_conversion_manifest(conversion_payload)
            except InferComSummaryPipelineError as error:
                raise ManifestValidationError("formal InferCom conversion manifest is invalid") from error
            _require_embedded_json_sha256(
                conversion_payload,
                conversion.get("sha256"),
                style="indented",
                label="formal InferCom conversion manifest",
            )
            producer_payload = receipt_payloads[0]
            raw_output = producer_payload["outputs"][0]
            expected_summaries = {
                (str(row["repository"]), str(row["task_id"]), str(row["sha256"]))
                for row in expected_runtime_by_family["infercom"]
            }
            converted_summaries = {
                (str(row["repository"]), str(row["task_id"]), str(row["artifact_sha256"]))
                for row in conversion_payload["tasks"]
            }
            if (
                conversion_payload["input_pack_sha256"]
                != producer_payload["input_pack"]["expected_sha256"]
                or conversion_payload["raw_results_sha256"] != raw_output["sha256"]
                or converted_summaries != expected_summaries
            ):
                raise ManifestValidationError("formal InferCom producer-to-runtime SHA chain is broken")


def _formal_run_artifacts(manifest: RunManifest, profile: str) -> None:
    payload = manifest.payload
    if payload.get("schema_version") != "archgen.run.v1":
        raise ManifestValidationError(f"formal report requires archgen.run.v1: {manifest.path}")
    if payload.get("status") != "complete" or payload.get("failure_count") != 0:
        raise ManifestValidationError(f"formal report rejects incomplete or failed runs: {manifest.path}")
    if payload.get("execution_mode") != "formal_api":
        raise ManifestValidationError(f"formal report rejects smoke/cache-only runs: {manifest.path}")

    artifacts = _require_mapping(payload.get("artifacts"), label="run artifacts")
    required_root = (
        "resolved_config",
        "resolved_execution",
        "dataset_manifest",
        "environment",
        "models",
        "shared_architecture_timings",
    )
    missing_root = [name for name in required_root if name not in artifacts]
    if missing_root:
        raise ManifestValidationError(f"formal run is missing root artifact links: {missing_root}")
    resolved = _require_mapping(_resolve_linked_artifact(manifest, artifacts["resolved_config"]), label="resolved config")
    execution = _require_mapping(
        _resolve_linked_artifact(manifest, artifacts["resolved_execution"]),
        label="resolved execution",
    )
    dataset = _require_mapping(
        _resolve_linked_artifact(manifest, artifacts["dataset_manifest"]),
        label="dataset manifest",
    )
    environment = _require_mapping(
        _resolve_linked_artifact(manifest, artifacts["environment"]),
        label="environment manifest",
    )
    models = _require_mapping(
        _resolve_linked_artifact(manifest, artifacts["models"]),
        label="models manifest",
    )
    shared_timings = _require_mapping(
        _resolve_linked_artifact(manifest, artifacts["shared_architecture_timings"]),
        label="shared architecture timings",
    )
    dependency_lock = _require_mapping(
        environment.get("dependency_lock"),
        label="formal dependency-lock environment evidence",
    )
    if (
        dependency_lock.get("verified") is not True
        or dependency_lock.get("errors") != []
        or dependency_lock.get("profiles") != ["models", "runtime"]
        or dependency_lock.get("manifest_path") != "dependency-lock.json"
        or dependency_lock.get("resolved_lock_path") != "requirements.lock"
        or re.fullmatch(r"[0-9a-f]{64}", str(dependency_lock.get("manifest_sha256", ""))) is None
        or re.fullmatch(r"[0-9a-f]{64}", str(dependency_lock.get("resolved_lock_sha256", ""))) is None
    ):
        raise ManifestValidationError("formal run dependency lock is not verified and checksum-pinned")
    implementation = _require_mapping(
        execution.get("implementation"),
        label="formal implementation snapshot",
    )
    digest_fields = (
        "worktree_state_sha256",
        "archgen_source_tree_sha256",
        "cceval_source_tree_sha256",
        "dependency_lock_manifest_sha256",
        "resolved_requirements_sha256",
        "expected_resolved_requirements_sha256",
        "third_party_lock_sha256",
        "dataset_lock_sha256",
    )
    if (
        implementation.get("git_commit") != environment.get("git_commit")
        or implementation.get("git_dirty") is not False
        or implementation.get("git_dirty") != environment.get("git_dirty")
        or implementation.get("dependency_lock_manifest_path") != dependency_lock.get("manifest_path")
        or implementation.get("dependency_lock_manifest_sha256") != dependency_lock.get("manifest_sha256")
        or implementation.get("resolved_requirements_path") != dependency_lock.get("resolved_lock_path")
        or implementation.get("resolved_requirements_sha256") != dependency_lock.get("resolved_lock_sha256")
        or implementation.get("expected_resolved_requirements_sha256")
        != dependency_lock.get("resolved_lock_sha256")
        or implementation.get("dependency_profiles") != ["models", "runtime"]
        or implementation.get("third_party_lock_path") != "third_party.lock.json"
        or implementation.get("dataset_lock_path") != DEFAULT_DATASET_LOCK_PATH
        or any(
            re.fullmatch(r"[0-9a-f]{64}", str(implementation.get(field, ""))) is None
            for field in digest_fields
        )
    ):
        raise ManifestValidationError("formal implementation/dependency snapshot is absent or inconsistent")
    shared_events = shared_timings.get("events")
    if (
        shared_timings.get("schema_version") != "archgen.timing.v1"
        or not isinstance(shared_events, list)
        or not {"coarse_offline", "total_offline"}.issubset(
            {
                str(event.get("name", ""))
                for event in shared_events
                if isinstance(event, Mapping)
            }
        )
    ):
        raise ManifestValidationError("formal run has no measured shared architecture preprocessing")
    tokenizer_config = _require_mapping(resolved.get("tokenizer"), label="resolved tokenizer config")
    tokenizer_model = _require_mapping(models.get("tokenizer"), label="tokenizer model manifest")
    expected_tokenizer_sha = tokenizer_config.get("snapshot_sha256")
    if (
        not isinstance(expected_tokenizer_sha, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected_tokenizer_sha) is None
        or tokenizer_model.get("observed_snapshot_sha256") != expected_tokenizer_sha
        or tokenizer_model.get("observed_snapshot_revision") != tokenizer_config.get("revision")
    ):
        raise ManifestValidationError("formal DeepSeek tokenizer snapshot is not checksum-pinned and observed")

    runtime = _require_mapping(execution.get("runtime"), label="resolved runtime")
    if runtime.get("no_api") is not False or runtime.get("dry_run") is not False:
        raise ManifestValidationError("formal report requires a real-provider execution contract")
    selection = _require_mapping(execution.get("selection"), label="resolved selection")
    if selection.get("limit") is not None or selection.get("requested_task_ids") not in ([], ()):
        raise ManifestValidationError("formal report rejects task-limited or explicitly selected runs")

    dataset_config = _require_mapping(resolved.get("dataset"), label="resolved dataset config")
    embedding_config = _require_mapping(resolved.get("embedding"), label="resolved embedding config")
    embedding_model = _require_mapping(models.get("embedding"), label="embedding model manifest")
    expected_embedding_sha = embedding_config.get("checkpoint_sha256")
    if (
        not isinstance(expected_embedding_sha, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected_embedding_sha) is None
        or embedding_model.get("weight_sha256") != expected_embedding_sha
        or embedding_model.get("observed_checkpoint_tree_sha256")
        != embedding_config.get("checkpoint_tree_sha256")
        or embedding_model.get("observed_checkpoint_tree_regular") is not True
        or re.fullmatch(
            r"[0-9a-f]{64}",
            str(embedding_config.get("checkpoint_tree_sha256", "")),
        )
        is None
        or embedding_config.get("revision") in (None, "", "local-checkpoint")
    ):
        raise ManifestValidationError("formal UniXcoder checkpoint is not checksum-pinned and observed")
    static_config = _require_mapping(
        resolved.get("static_analysis"),
        label="resolved static-analysis config",
    )
    static_models = _require_mapping(
        models.get("static_analysis"),
        label="static-analysis model manifest",
    )
    language = dataset_config.get("language")
    if language == "python":
        expected_enre_sha = static_config.get("python_source_tree_sha256")
        observed_enre_sha = static_models.get("python_source_tree_sha256")
        observed_enre_regular = static_models.get("python_source_tree_regular")
    else:
        expected_enre_sha = static_config.get("java_jar_sha256")
        observed_enre_sha = static_models.get("java_jar_sha256")
        observed_enre_regular = static_models.get("java_jar_regular")
    if (
        not isinstance(expected_enre_sha, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected_enre_sha) is None
        or observed_enre_sha != expected_enre_sha
        or observed_enre_regular is not True
    ):
        raise ManifestValidationError("formal ENRE frontend is not checksum-pinned and observed")
    if language == "java":
        reacc_config = _require_mapping(
            resolved.get("reacc_retriever"),
            label="resolved ReACC retriever config",
        )
        reacc_model = _require_mapping(models.get("reacc"), label="ReACC model manifest")
        if (
            re.fullmatch(r"[0-9a-f]{64}", str(reacc_config.get("weight_sha256", ""))) is None
            or re.fullmatch(
                r"[0-9a-f]{64}",
                str(reacc_config.get("checkpoint_tree_sha256", "")),
            )
            is None
            or reacc_model.get("observed_weight_sha256") != reacc_config.get("weight_sha256")
            or reacc_model.get("observed_checkpoint_tree_sha256")
            != reacc_config.get("checkpoint_tree_sha256")
            or reacc_model.get("observed_checkpoint_tree_regular") is not True
        ):
            raise ManifestValidationError("formal Java ReACC retriever is not checksum-pinned and observed")
    expected_tasks = dataset_config.get("expected_tasks")
    if not isinstance(expected_tasks, int) or isinstance(expected_tasks, bool) or expected_tasks <= 0:
        raise ManifestValidationError("resolved dataset has no positive expected_tasks")
    dataset_source_revision = dataset_config.get("source_revision")
    if not isinstance(dataset_source_revision, str) or re.fullmatch(
        rf"{re.escape(DATASET_SOURCE_REVISION_PREFIX)}[0-9a-f]{{64}}",
        dataset_source_revision,
    ) is None:
        raise ManifestValidationError("formal report requires a content-addressed dataset revision")
    source_lock = _require_mapping(dataset.get("source_lock"), label="dataset source lock evidence")
    source_snapshot = _require_mapping(
        source_lock.get("snapshot"),
        label="dataset source-lock snapshot",
    )
    try:
        observed_source_revision = validate_dataset_source_entry(source_snapshot)
    except DatasetLockError as error:
        raise ManifestValidationError("formal dataset source-lock snapshot is malformed") from error
    source_repositories = source_snapshot.get("repositories")
    if (
        dataset.get("source_revision") != dataset_source_revision
        or source_lock.get("path") != DEFAULT_DATASET_LOCK_PATH
        or source_lock.get("schema_version") != DATASET_LOCK_SCHEMA
        or source_lock.get("sha256") != implementation.get("dataset_lock_sha256")
        or re.fullmatch(r"[0-9a-f]{64}", str(source_lock.get("sha256", ""))) is None
        or source_snapshot.get("source_revision") != dataset_source_revision
        or observed_source_revision != dataset_source_revision
        or source_snapshot.get("language") != language
        or source_snapshot.get("task_file") != dataset_config.get("task_file")
        or source_snapshot.get("repositories_root") != dataset_config.get("repositories_root")
        or source_snapshot.get("task_sha256") != dataset.get("sha256")
        or source_snapshot.get("task_count") != expected_tasks
        or source_snapshot.get("repository_count") != len(dataset.get("repositories", []))
        or not isinstance(source_repositories, list)
        or sorted(
            str(repository.get("name", ""))
            for repository in source_repositories
            if isinstance(repository, Mapping)
        )
        != sorted(str(repository) for repository in dataset.get("repositories", []))
    ):
        raise ManifestValidationError("formal dataset source-lock evidence is absent or inconsistent")
    task_ids = dataset.get("task_ids")
    if dataset.get("task_count") != expected_tasks or not isinstance(task_ids, list) or len(task_ids) != expected_tasks:
        raise ManifestValidationError("formal report requires the complete declared dataset")
    selected_ids = selection.get("task_ids")
    if not isinstance(selected_ids, list) or len(selected_ids) != expected_tasks:
        raise ManifestValidationError("formal execution selection is not the complete dataset")
    if environment.get("git_dirty") is not False or environment.get("git_commit") in (None, "", "unknown"):
        raise ManifestValidationError("formal report requires a clean, committed implementation snapshot")
    baseline_artifacts = execution.get("baseline_artifacts", {})
    if not isinstance(baseline_artifacts, Mapping) or any(
        not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        for digest in baseline_artifacts.values()
    ):
        raise ManifestValidationError("formal run has missing or unpinned baseline artifacts")
    baseline_lock_snapshots = execution.get("baseline_artifact_locks", {})
    if not isinstance(baseline_lock_snapshots, Mapping):
        raise ManifestValidationError("formal run baseline lock snapshots are malformed")

    configured_methods = resolved.get("methods")
    records = payload.get("records")
    if not isinstance(configured_methods, list) or not isinstance(records, list):
        raise ManifestValidationError("formal run must contain configured methods and run records")
    slugs = tuple(str(method.get("name", "")) for method in configured_methods if isinstance(method, Mapping))
    if len(slugs) != len(configured_methods):
        raise ManifestValidationError("formal method configuration is malformed")
    resolved_config_for_safety = ExperimentConfig.model_validate(dict(resolved))
    expected_safety_protocol = safety_protocol_manifest(
        resolved_config_for_safety.methods,
        language=resolved_config_for_safety.dataset.language,
    )
    if execution.get("safety_protocol") != expected_safety_protocol:
        raise ManifestValidationError("formal run safety-protocol disclosure is absent or inconsistent")
    if dataset_config.get("language") == "python":
        required_by_family = {
            "reacc": {
                "artifact_lock_manifest",
                "artifact_lock_manifest_sha256",
                "dense_artifact",
                "dense_backend_version",
                "dense_model_revision",
                "dense_model_checksum_sha256",
                "sparse_artifact",
                "sparse_backend_version",
                "sparse_backend_config_sha256",
            },
            "infercom": {
                "artifact_lock_manifest",
                "artifact_lock_manifest_sha256",
                "draft_artifact",
                "draft_artifact_sha256",
                "draft_mode",
                "draft_provider_id",
                "summary_artifact",
                "summary_backend_id",
                "summary_backend_version",
                "summary_backend_config_sha256",
                "summary_model_id",
                "summary_model_revision",
                "summary_model_checksum_sha256",
            },
        }
        checked_families: set[str] = set()
        expected_external_artifacts: dict[str, str] = {}
        expected_runtime_artifacts: list[dict[str, Any]] = []
        selected_task_set = frozenset(str(task_id) for task_id in selected_ids)
        needs_scope_replay = any(
            isinstance(method, Mapping)
            and method.get("name") == "reacc_archgen"
            and method.get("fidelity") == "upstream"
            for method in configured_methods
        )
        if needs_scope_replay:
            replay_config = _require_mapping(
                resolved.get("archgen_scope_replay"),
                label="formal ArchGen scope replay config",
            )
            replay_path = replay_config.get("artifact")
            replay_digest = replay_config.get("artifact_sha256")
            if (
                replay_config.get("mode") != "live_verify"
                or not isinstance(replay_path, str)
                or Path(replay_path).is_absolute()
                or ".." in Path(replay_path).parts
                or not isinstance(replay_digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", replay_digest) is None
                or baseline_artifacts.get(replay_path) != replay_digest
            ):
                raise ManifestValidationError(
                    "formal ReACC+ArchGen scope replay is absent or not live-verified"
                )
            scope_snapshot = _require_mapping(
                execution.get("archgen_scope_replay"),
                label="formal ArchGen scope replay snapshot",
            )
            expected_snapshot_fields = {
                "path",
                "sha256",
                "mode",
                "provider_id",
                "scope_protocol_fingerprint",
                "producer_config_fingerprint",
                "dataset_sha256",
                "entries",
            }
            resolved_config = ExperimentConfig.model_validate(dict(resolved))
            expected_scope_protocol = reacc_scope_protocol_fingerprint(resolved_config)
            if (
                set(scope_snapshot) != expected_snapshot_fields
                or scope_snapshot.get("path") != replay_path
                or scope_snapshot.get("sha256") != replay_digest
                or scope_snapshot.get("mode") != "live_verify"
                or scope_snapshot.get("provider_id") != replay_config.get("provider_id")
                or scope_snapshot.get("scope_protocol_fingerprint") != expected_scope_protocol
                or scope_snapshot.get("dataset_sha256") != dataset.get("sha256")
                or re.fullmatch(
                    r"[0-9a-f]{64}",
                    str(scope_snapshot.get("producer_config_fingerprint", "")),
                )
                is None
            ):
                raise ManifestValidationError("formal ArchGen scope replay snapshot is inconsistent")
            scope_entries = scope_snapshot.get("entries")
            if not isinstance(scope_entries, list):
                raise ManifestValidationError("formal ArchGen scope replay entries are malformed")
            task_views = _require_mapping(
                execution.get("task_views"),
                label="formal task-view identities",
            )
            scope_task_ids: set[str] = set()
            for raw_scope in scope_entries:
                scope_entry = _require_mapping(raw_scope, label="formal ArchGen scope replay entry")
                if set(scope_entry) != {
                    "repository",
                    "task_id",
                    "repository_revision",
                    "view_hash",
                    "mode",
                    "current_module_id",
                    "intent",
                    "external_budget",
                    "allowed_files",
                }:
                    raise ManifestValidationError("formal ArchGen scope replay entry fields are malformed")
                repository = str(scope_entry.get("repository", ""))
                task_id = str(scope_entry.get("task_id", ""))
                task_view = _require_mapping(
                    task_views.get(task_id),
                    label="formal task-view identity",
                )
                allowed_files = scope_entry.get("allowed_files")
                if (
                    task_id not in selected_task_set
                    or task_id in scope_task_ids
                    or task_view.get("repository") != repository
                    or scope_entry.get("repository_revision") != task_view.get("repository_revision")
                    or scope_entry.get("view_hash") != task_view.get("view_hash")
                    or re.fullmatch(r"[0-9a-f]{64}", str(scope_entry.get("view_hash", ""))) is None
                    or scope_entry.get("mode") != resolved.get("archgen_mode")
                    or not isinstance(scope_entry.get("intent"), str)
                    or isinstance(scope_entry.get("external_budget"), bool)
                    or not isinstance(scope_entry.get("external_budget"), int)
                    or int(scope_entry["external_budget"]) < 0
                    or not isinstance(allowed_files, list)
                    or any(not isinstance(path, str) or not path for path in allowed_files)
                    or allowed_files != sorted(set(allowed_files))
                ):
                    raise ManifestValidationError("formal ArchGen scope replay entry identity is invalid")
                scope_task_ids.add(task_id)
            if scope_task_ids != selected_task_set:
                raise ManifestValidationError("formal ArchGen scope replay does not cover every task exactly")
            expected_external_artifacts[replay_path] = replay_digest
        for method_value in configured_methods:
            method = _require_mapping(method_value, label="formal Python method config")
            slug = str(method.get("name", ""))
            family = "reacc" if slug.startswith("reacc") else "infercom" if slug.startswith("infercom") else ""
            if not family or family in checked_families or method.get("fidelity") != "upstream":
                continue
            checked_families.add(family)
            options = _require_mapping(method.get("options"), label=f"{family} formal options")
            missing = sorted(required_by_family[family] - options.keys())
            if missing:
                raise ManifestValidationError(f"formal {family} identity/artifact locks are incomplete: {missing}")
            lock_path = options["artifact_lock_manifest"]
            lock_digest = options["artifact_lock_manifest_sha256"]
            if (
                not isinstance(lock_path, str)
                or Path(lock_path).is_absolute()
                or ".." in Path(lock_path).parts
                or baseline_artifacts.get(lock_path) != lock_digest
            ):
                raise ManifestValidationError(f"formal {family} lock manifest is absent or checksum-mismatched")
            snapshot = _require_mapping(
                baseline_lock_snapshots.get(lock_path),
                label=f"formal {family} lock snapshot",
            )
            if set(snapshot) != {"sha256", "entries"} or snapshot.get("sha256") != lock_digest:
                raise ManifestValidationError(f"formal {family} lock snapshot identity is inconsistent")
            raw_entries = snapshot.get("entries")
            if not isinstance(raw_entries, list):
                raise ManifestValidationError(f"formal {family} lock snapshot entries are malformed")
            templates = (
                {
                    REACC_DENSE_LOCK_KIND: options["dense_artifact"],
                    REACC_SPARSE_LOCK_KIND: options["sparse_artifact"],
                }
                if family == "reacc"
                else {INFERCOM_SUMMARY_LOCK_KIND: options["summary_artifact"]}
            )
            entries_by_task: dict[str, set[str]] = {}
            seen_entry_keys: set[tuple[str, str, str]] = set()
            for raw_entry in raw_entries:
                entry = _require_mapping(raw_entry, label=f"formal {family} lock entry")
                expected_fields = {
                    "kind",
                    "repository",
                    "task_id",
                    "repository_revision",
                    "path",
                    "artifact_sha256",
                }
                if set(entry) != expected_fields:
                    raise ManifestValidationError(f"formal {family} lock entry fields are malformed")
                kind = str(entry["kind"])
                repository = str(entry["repository"])
                task_id = str(entry["task_id"])
                repository_revision = str(entry["repository_revision"])
                artifact_path = str(entry["path"])
                artifact_digest = str(entry["artifact_sha256"])
                key = (kind, repository, task_id)
                if (
                    kind not in templates
                    or task_id not in selected_task_set
                    or not repository
                    or not repository_revision
                    or key in seen_entry_keys
                    or re.fullmatch(r"[0-9a-f]{64}", artifact_digest) is None
                ):
                    raise ManifestValidationError(f"formal {family} lock entry identity is invalid")
                expected_path = _render_locked_artifact_path(
                    templates[kind],
                    repository=repository,
                    task_id=task_id,
                )
                if (
                    artifact_path in expected_external_artifacts
                    or artifact_path != expected_path
                    or baseline_artifacts.get(artifact_path) != artifact_digest
                ):
                    raise ManifestValidationError(
                        f"formal {family} task artifact is absent, misplaced, or checksum-mismatched"
                    )
                seen_entry_keys.add(key)
                entries_by_task.setdefault(task_id, set()).add(kind)
                expected_external_artifacts[artifact_path] = artifact_digest
                expected_runtime_artifacts.append(
                    {
                        "kind": kind,
                        "repository": repository,
                        "task_id": task_id,
                        "repository_revision": repository_revision,
                        "path": artifact_path,
                        "sha256": artifact_digest,
                    }
                )
            if set(entries_by_task) != selected_task_set or any(
                kinds != set(templates) for kinds in entries_by_task.values()
            ):
                raise ManifestValidationError(f"formal {family} lock does not cover every selected task exactly")
            expected_external_artifacts[lock_path] = str(lock_digest)
            if family == "infercom":
                if options["draft_mode"] != "live_verify":
                    raise ManifestValidationError(
                        "formal InferCom timing requires live-verified drafts; sealed replay is diagnostic-only"
                    )
                draft_path = options["draft_artifact"]
                draft_digest = options["draft_artifact_sha256"]
                if (
                    not isinstance(draft_path, str)
                    or Path(draft_path).is_absolute()
                    or ".." in Path(draft_path).parts
                    or baseline_artifacts.get(draft_path) != draft_digest
                ):
                    raise ManifestValidationError("formal InferCom sealed drafts are absent or checksum-mismatched")
                expected_external_artifacts[draft_path] = str(draft_digest)
        if profile == "formal-main" and checked_families != {"reacc", "infercom"}:
            raise ManifestValidationError("formal Python main matrix requires upstream ReACC and InferCom locks")
        if dict(baseline_artifacts) != expected_external_artifacts:
            raise ManifestValidationError(
                "formal Python run baseline artifact table differs from its exact lock snapshots"
            )
        _validate_formal_upstream_evidence(
            resolved=resolved,
            execution=execution,
            configured_methods=[
                _require_mapping(method, label="formal configured method")
                for method in configured_methods
            ],
            selected_task_set=selected_task_set,
            expected_runtime_artifacts=expected_runtime_artifacts,
        )
    if profile == "formal-main" and slugs != FORMAL_METHOD_SLUGS:
        raise ManifestValidationError("formal main report requires the locked nine-method matrix")
    if profile == "formal-ablation" and (len(slugs) != 1 or not slugs[0].endswith("_archgen")):
        raise ManifestValidationError("formal ablation report requires one +ArchGen method per run")
    if len(records) != len(configured_methods):
        raise ManifestValidationError("formal run record count does not match configured methods")

    for method_config, record in zip(configured_methods, records, strict=True):
        method = _require_mapping(method_config, label="method config")
        candidate = _require_mapping(record, label="run record")
        slug = str(method.get("name", ""))
        if slug not in FORMAL_METHOD_SLUGS:
            raise ManifestValidationError(f"unknown formal method slug: {slug!r}")
        expected_name = FORMAL_METHOD_NAMES[FORMAL_METHOD_SLUGS.index(slug)]
        expected_deviations = list(method_safety_deviations(slug))
        if candidate.get("method") != expected_name or candidate.get("fidelity") != method.get("fidelity"):
            raise ManifestValidationError("formal record identity/fidelity differs from its resolved method")
        if candidate.get("safety_deviations") != expected_deviations:
            raise ManifestValidationError("formal record omits its locked leakage-safety deviations")
        if candidate.get("fidelity") not in {"native", "upstream", "faithful_port"}:
            raise ManifestValidationError("formal report rejects adapted or legacy fidelity")
        if candidate.get("failure_count") != 0:
            raise ManifestValidationError("formal report rejects method records with failures")
        method_commit = _require_mapping(
            _artifact_or_embedded(manifest, "method_manifest", candidate, allow_embedded=False),
            label="formal method commit",
        )
        if (
            method_commit.get("schema_version") != "archgen.method-commit.v1"
            or method_commit.get("status") != "complete"
            or method_commit.get("run_id") != manifest.run_id
            or method_commit.get("method") != expected_name
            or method_commit.get("fidelity") != method.get("fidelity")
            or method_commit.get("safety_deviations") != expected_deviations
            or method_commit.get("failure_count") != 0
            or set(_require_mapping(method_commit.get("files"), label="method commit files"))
            != {"metrics", "timings", "predictions", "failures", "task_state", "request_ledger"}
        ):
            raise ManifestValidationError("formal method commit manifest is inconsistent")
        metrics = _require_mapping(
            _artifact_or_embedded(manifest, "metrics", candidate, allow_embedded=False),
            label="formal metrics",
        )
        if metrics.get("metric_profile") != "official_cceval" or metrics.get("count") != expected_tasks:
            raise ManifestValidationError("formal metrics are not the complete official evaluator profile")
        failures = _artifact_or_embedded(manifest, "failures", candidate, allow_embedded=False)
        predictions = _artifact_or_embedded(manifest, "predictions", candidate, allow_embedded=False)
        if failures != []:
            raise ManifestValidationError("formal failure artifact is not empty")
        if not isinstance(predictions, list) or len(predictions) != expected_tasks or any(
            not isinstance(prediction, Mapping) or prediction.get("status") != "success"
            for prediction in predictions
        ):
            raise ManifestValidationError("formal predictions are incomplete or contain failed tasks")
        timings = _require_mapping(
            _artifact_or_embedded(manifest, "timings", candidate, allow_embedded=False),
            label="formal timings",
        )
        events = timings.get("events")
        if timings.get("schema_version") != "archgen.timing.v1" or not isinstance(events, list):
            raise ManifestValidationError("formal timings are missing raw canonical events")
        span_names = {
            str(event.get("name", "")) for event in events if isinstance(event, Mapping)
        }
        if "fine_offline_external_preparation" in span_names:
            raise ManifestValidationError(
                "external producer preparation timing cannot masquerade as a per-method span"
            )
        required_spans = {
            "coarse_offline",
            "fine_offline",
            "total_offline",
            "task_view",
            "coarse_retrieval",
            "fine_retrieval",
            "final_generation",
            "total_online",
        }
        if slug.endswith("_archgen"):
            required_spans.update({"intent_api", "intent_embedding", "module_ranking"})
        if not required_spans.issubset(span_names):
            raise ManifestValidationError("formal timings are missing required measured spans")


def collect_report_records(
    manifests: Iterable[RunManifest],
    *,
    profile: str = "diagnostic",
) -> tuple[ReportRecord, ...]:
    if profile not in REPORT_PROFILES:
        raise ValueError(f"unknown report profile: {profile}")
    records: list[ReportRecord] = []
    for manifest in manifests:
        if profile != "diagnostic":
            _formal_run_artifacts(manifest, profile)
        repository_count = 0
        root_artifacts = manifest.payload.get("artifacts")
        if isinstance(root_artifacts, Mapping) and "dataset_manifest" in root_artifacts:
            dataset_value = _resolve_linked_artifact(manifest, root_artifacts["dataset_manifest"])
            if isinstance(dataset_value, Mapping) and isinstance(dataset_value.get("repositories"), list):
                repository_count = len(dataset_value["repositories"])
        raw_records = manifest.payload.get("records", manifest.payload.get("experiments"))
        if raw_records is None:
            candidates = [manifest.payload]
        elif isinstance(raw_records, Sequence) and not isinstance(raw_records, (str, bytes)):
            candidates = list(raw_records)
        else:
            raise ManifestValidationError(f"manifest records must be a list: {manifest.path}")
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                raise ManifestValidationError(f"manifest record must be an object: {manifest.path}")
            _validate_record_provenance(candidate, manifest.run_id, manifest.path)
            allow_embedded = profile == "diagnostic"
            resolved_value = _artifact_or_embedded(
                manifest,
                "resolved_config",
                candidate,
                allow_embedded=allow_embedded,
            )
            resolved = resolved_value if isinstance(resolved_value, Mapping) else {}
            metrics_value = _artifact_or_embedded(
                manifest,
                "metrics",
                candidate,
                allow_embedded=allow_embedded,
            )
            metrics = _unwrap_metrics(metrics_value)
            timings_value = _artifact_or_embedded(
                manifest,
                "timings",
                candidate,
                allow_embedded=allow_embedded,
            )
            if timings_value is None:
                timings_value = _artifact_or_embedded(
                    manifest,
                    "timing",
                    candidate,
                    allow_embedded=allow_embedded,
                )
            timings = _unwrap_timings(timings_value)
            identity = candidate.get("identity", {})
            if not isinstance(identity, Mapping):
                identity = {}
            language = str(candidate.get("language", identity.get("language", "")))
            method = str(candidate.get("method", identity.get("method", "")))
            config = str(
                candidate.get(
                    "config",
                    candidate.get("config_name", identity.get("config", resolved.get("experiment_name", ""))),
                )
            )
            fidelity = str(candidate.get("fidelity", identity.get("fidelity", "")))
            if not language or not method or not config:
                raise ManifestValidationError(
                    f"report record needs language, method and config identity: {manifest.path}"
                )
            if not metrics and not timings:
                raise ReportDataError(f"report record contains neither metrics nor timings: {manifest.path}")
            records.append(
                ReportRecord(
                    run_id=manifest.run_id,
                    manifest=_portable_manifest_reference(manifest),
                    language=language,
                    method=method,
                    config=config,
                    fidelity=fidelity,
                    task_count=(
                        int(metrics_value.get("count", 0))
                        if isinstance(metrics_value, Mapping)
                        and isinstance(metrics_value.get("count"), int)
                        and not isinstance(metrics_value.get("count"), bool)
                        else 0
                    ),
                    repository_count=repository_count,
                    parameters=_parameters(candidate, resolved),
                    metrics=metrics,
                    timings=timings,
                )
            )
    return tuple(sorted(records, key=lambda row: (row.language, row.method, row.config, row.run_id, row.manifest)))


def _csv_text(fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> str:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return output.getvalue()


def metrics_csv(records: Iterable[ReportRecord]) -> str:
    rows = []
    metric_names: set[str] = set()
    records_list = list(records)
    for record in records_list:
        metric_names.update(record.metrics)
    ordered_metrics = [
        name for name in ("EM", "ES", "ID-Precision", "ID-Recall", "ID-F1") if name in metric_names
    ] + sorted(metric_names.difference({"EM", "ES", "ID-Precision", "ID-Recall", "ID-F1"}))
    for record in records_list:
        rows.append(
            {
                "run_id": record.run_id,
                "language": record.language,
                "method": record.method,
                "config": record.config,
                "fidelity": record.fidelity,
                "task_count": record.task_count,
                "repository_count": record.repository_count,
                "lambda": record.parameters.get("lambda", ""),
                "K": record.parameters.get("K", ""),
                **record.metrics,
                "source_manifest": record.manifest,
            }
        )
    fields = [
        "run_id",
        "language",
        "method",
        "config",
        "fidelity",
        "task_count",
        "repository_count",
        "lambda",
        "K",
        *ordered_metrics,
        "source_manifest",
    ]
    return _csv_text(fields, rows)


_TIMING_COLUMNS = (
    "count",
    "mean",
    "sample_std",
    "median",
    "q1",
    "q3",
    "iqr",
    "cache_hits",
    "warmups",
    "network_calls",
    "retries",
    "failures",
)


def efficiency_rows(records: Iterable[ReportRecord]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        for span, summary in sorted(record.timings.items()):
            rows.append(
                {
                    "run_id": record.run_id,
                    "language": record.language,
                    "method": record.method,
                    "config": record.config,
                    "fidelity": record.fidelity,
                    "task_count": record.task_count,
                    "repository_count": record.repository_count,
                    "span": span,
                    "mean_seconds_per_repository": (
                        float(summary.get("mean", 0.0)) / record.repository_count
                        if record.repository_count > 0 and span in {"fine_offline", "total_offline"}
                        else summary.get("mean", "")
                    ),
                    **{column: summary.get(column, "") for column in _TIMING_COLUMNS},
                    "source_manifest": record.manifest,
                }
            )
    return rows


def efficiency_csv(records: Iterable[ReportRecord]) -> str:
    fields = [
        "run_id",
        "language",
        "method",
        "config",
        "fidelity",
        "task_count",
        "repository_count",
        "span",
        "mean_seconds_per_repository",
        *_TIMING_COLUMNS,
        "source_manifest",
    ]
    return _csv_text(fields, efficiency_rows(records))


def _latex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def efficiency_latex(records: Iterable[ReportRecord]) -> str:
    rows = efficiency_rows(records)
    lines = [
        r"\begin{tabular}{lllllrrrrr}",
        r"\hline",
        r"Language & Method & Config & Span & $n$ & Mean & Mean/repo & Std. & Median & IQR \\",
        r"\hline",
    ]
    for row in rows:
        values = (
            row["language"],
            row["method"],
            row["config"],
            row["span"],
            row.get("count", ""),
            _format_number(row.get("mean", "")),
            _format_number(row.get("mean_seconds_per_repository", "")),
            _format_number(row.get("sample_std", "")),
            _format_number(row.get("median", "")),
            _format_number(row.get("iqr", "")),
        )
        lines.append(" & ".join(_latex_escape(value) for value in values) + r" \\")
    lines.extend((r"\hline", r"\end{tabular}"))
    return "\n".join(lines) + "\n"


def _format_number(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.6f}"
    return str(value)


def ablation_rows(
    records: Iterable[ReportRecord],
    parameter: str,
    *,
    metric: str = "ID-F1",
    aggregate_languages: bool = False,
) -> list[dict[str, Any]]:
    if parameter not in {"lambda", "K"}:
        raise ValueError("ablation parameter must be 'lambda' or 'K'")
    rows = []
    for record in records:
        if parameter not in record.parameters or metric not in record.metrics:
            continue
        rows.append(
            {
                "run_id": record.run_id,
                "language": record.language,
                "method": record.method,
                "config": record.config,
                "fidelity": record.fidelity,
                "task_count": record.task_count,
                parameter: record.parameters[parameter],
                "metric": metric,
                "value": record.metrics[metric],
                "source_manifest": record.manifest,
            }
        )

    if aggregate_languages:
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in rows:
            grouped.setdefault((str(row["method"]), str(row[parameter])), []).append(row)
        weighted: list[dict[str, Any]] = []
        for (method, _parameter_value), group in sorted(grouped.items()):
            by_language = {str(row["language"]): row for row in group}
            if set(by_language) != {"python", "java"} or len(group) != 2:
                raise ReportDataError(
                    f"weighted {parameter} ablation requires exactly one complete Python and Java run for {method}"
                )
            total_tasks = sum(int(row["task_count"]) for row in group)
            if total_tasks <= 0:
                raise ReportDataError("weighted ablation rows require positive evaluator task counts")
            weighted.append(
                {
                    "run_id": "+".join(sorted(str(row["run_id"]) for row in group)),
                    "language": "python+java-weighted",
                    "method": method,
                    "config": "weighted-python-java",
                    "fidelity": "+".join(sorted({str(row["fidelity"]) for row in group})),
                    "task_count": total_tasks,
                    parameter: group[0][parameter],
                    "metric": metric,
                    "value": sum(float(row["value"]) * int(row["task_count"]) for row in group) / total_tasks,
                    "source_manifest": ";".join(sorted(str(row["source_manifest"]) for row in group)),
                }
            )
        rows = weighted

    def sort_parameter(value: Any) -> tuple[int, float | str]:
        if isinstance(value, (int, float)):
            return (0, float(value))
        text = str(value)
        try:
            return (0, float(text))
        except ValueError:
            return (1, text.casefold())

    return sorted(
        rows,
        key=lambda row: (
            row["language"],
            row["method"],
            sort_parameter(row[parameter]),
            row["run_id"],
        ),
    )


def _genuine_sweep_rows(
    rows: Sequence[dict[str, Any]],
    parameter: str,
) -> list[dict[str, Any]]:
    """Keep only language/method series with multiple parameter settings.

    A normal experiment still records its default ``lambda`` and ``K`` in the
    resolved configuration.  Treating that single point as an ablation creates
    a plausible-looking but scientifically meaningless table and plot.  A
    series is therefore reportable only when at least two distinct parameter
    values were actually evaluated with the same language, method, and
    fidelity profile.
    """

    def canonical_value(value: Any) -> tuple[str, float | str]:
        text = str(value).strip()
        try:
            numeric = float(text)
        except ValueError:
            return ("text", text.casefold())
        if math.isfinite(numeric):
            return ("number", numeric)
        return ("text", text.casefold())

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["language"]), str(row["method"]), str(row["fidelity"]))
        grouped.setdefault(key, []).append(row)

    reportable: list[dict[str, Any]] = []
    for group in grouped.values():
        distinct = {canonical_value(row[parameter]) for row in group}
        if len(distinct) >= 2:
            reportable.extend(group)
    reportable_ids = {id(row) for row in reportable}
    return [row for row in rows if id(row) in reportable_ids]


def _ablation_csv_from_rows(rows: Sequence[dict[str, Any]], parameter: str) -> str:
    fields = [
        "run_id",
        "language",
        "method",
        "config",
        "fidelity",
        "task_count",
        parameter,
        "metric",
        "value",
        "source_manifest",
    ]
    return _csv_text(fields, rows)


def ablation_csv(
    records: Iterable[ReportRecord],
    parameter: str,
    *,
    metric: str = "ID-F1",
    aggregate_languages: bool = False,
) -> str:
    rows = ablation_rows(records, parameter, metric=metric, aggregate_languages=aggregate_languages)
    fields = [
        "run_id",
        "language",
        "method",
        "config",
        "fidelity",
        "task_count",
        parameter,
        "metric",
        "value",
        "source_manifest",
    ]
    return _csv_text(fields, rows)


def _load_plotting() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError as exc:
        raise OptionalPlotDependencyError(
            "ablation plots require the optional 'matplotlib' dependency; "
            "install it in the experiment environment or generate CSV/LaTeX only"
        ) from exc


def plot_ablation(
    records: Iterable[ReportRecord],
    parameter: str,
    output_path: str | Path,
    *,
    metric: str = "ID-F1",
    aggregate_languages: bool = False,
) -> Path:
    """Render a lambda or K sweep with a lazy matplotlib dependency."""

    rows = _genuine_sweep_rows(
        ablation_rows(records, parameter, metric=metric, aggregate_languages=aggregate_languages),
        parameter,
    )
    if not rows:
        raise ReportDataError(
            f"no genuine {parameter} sweep contains at least two distinct settings for metric {metric!r}"
        )
    plt = _load_plotting()

    output = Path(output_path).expanduser().resolve()
    _reject_legacy_results(output)
    if output.exists():
        raise FileExistsError(f"paper artifact already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["language"]), str(row["method"])), []).append(row)
    figure, axis = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    for (language, method), group in sorted(grouped.items()):
        labels = [str(row[parameter]) for row in group]
        values = [float(row["value"]) for row in group]
        if parameter == "lambda":
            try:
                x_values: list[Any] = [float(label) for label in labels]
            except ValueError as exc:
                raise ReportDataError("lambda sweep contains a non-numeric value") from exc
        else:
            x_values = list(range(len(labels)))
        axis.plot(x_values, values, marker="o", label=f"{language}/{method}")
        if parameter == "K":
            axis.set_xticks(x_values, labels)
    axis.set_xlabel("$\\lambda$" if parameter == "lambda" else "K")
    axis.set_ylabel(metric)
    axis.grid(True, alpha=0.25)
    axis.legend()
    temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp{output.suffix}")
    try:
        figure.savefig(temporary, dpi=200)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        try:
            os.link(temporary, output)
        except FileExistsError as error:
            raise FileExistsError(f"paper artifact already exists: {output}") from error
    finally:
        plt.close(figure)
        if temporary.exists():
            temporary.unlink()
    return output


def _atomic_write_once(path: Path, content: str) -> Path:
    _reject_legacy_results(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise FileExistsError(f"paper artifact already exists: {path}") from error
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _write_provenance(path: Path, manifests: Sequence[RunManifest], *, kind: str) -> Path:
    sidecar = path.with_suffix(path.suffix + ".provenance.json")
    payload = {
        "schema_version": REPORT_SCHEMA,
        "artifact": path.name,
        "kind": kind,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_runs": sorted({manifest.run_id for manifest in manifests}),
        "source_manifests": [_portable_manifest_reference(manifest) for manifest in manifests],
    }
    return _atomic_write_once(sidecar, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def generate_reports(
    manifest_inputs: Iterable[str | Path],
    output_dir: str | Path,
    *,
    metric: str = "ID-F1",
    plots: bool = True,
    profile: str = "formal-main",
) -> dict[str, Path]:
    """Generate traceable CSV/LaTeX summaries and available ablation plots."""

    if profile not in REPORT_PROFILES:
        raise ValueError(f"unknown report profile: {profile}")
    manifests = load_run_manifests(manifest_inputs, require_sidecar=profile != "diagnostic")
    records = collect_report_records(manifests, profile=profile)
    output = Path(output_dir).expanduser().resolve()
    _reject_legacy_results(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"report output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    produced: dict[str, Path] = {}
    text_artifacts = {
        "metrics_csv": ("metrics.csv", metrics_csv(records)),
        "efficiency_csv": ("efficiency.csv", efficiency_csv(records)),
        "efficiency_latex": ("efficiency.tex", efficiency_latex(records)),
    }
    weighted = profile == "formal-ablation"
    lambda_rows = _genuine_sweep_rows(
        ablation_rows(records, "lambda", metric=metric, aggregate_languages=weighted),
        "lambda",
    )
    k_rows = _genuine_sweep_rows(
        ablation_rows(records, "K", metric=metric, aggregate_languages=weighted),
        "K",
    )
    if plots and (lambda_rows or k_rows):
        # Fail before writing any immutable report artifact if the optional
        # plotting environment is unavailable or lambda data is malformed.
        _load_plotting()
        try:
            for row in lambda_rows:
                float(row["lambda"])
        except (TypeError, ValueError) as exc:
            raise ReportDataError("lambda sweep contains a non-numeric value") from exc
    if lambda_rows:
        text_artifacts["lambda_csv"] = (
            "lambda_ablation.csv",
            _ablation_csv_from_rows(lambda_rows, "lambda"),
        )
    if k_rows:
        text_artifacts["k_csv"] = (
            "k_ablation.csv",
            _ablation_csv_from_rows(k_rows, "K"),
        )
    for key, (filename, content) in text_artifacts.items():
        path = _atomic_write_once(output / filename, content)
        _write_provenance(path, manifests, kind=key)
        produced[key] = path

    if plots and lambda_rows:
        path = plot_ablation(
            records,
            "lambda",
            output / "lambda_ablation.png",
            metric=metric,
            aggregate_languages=weighted,
        )
        _write_provenance(path, manifests, kind="lambda_plot")
        produced["lambda_plot"] = path
    if plots and k_rows:
        path = plot_ablation(
            records,
            "K",
            output / "k_ablation.png",
            metric=metric,
            aggregate_languages=weighted,
        )
        _write_provenance(path, manifests, kind="k_plot")
        produced["k_plot"] = path

    report_manifest_path = output / "report_manifest.json"
    report_manifest = {
        "schema_version": REPORT_SCHEMA,
        "profile": profile,
        "metric": metric,
        "source_runs": sorted({manifest.run_id for manifest in manifests}),
        "source_manifests": [_portable_manifest_reference(manifest) for manifest in manifests],
        "artifacts": {key: path.name for key, path in produced.items()},
    }
    _atomic_write_once(report_manifest_path, json.dumps(report_manifest, indent=2, sort_keys=True) + "\n")
    _write_provenance(report_manifest_path, manifests, kind="report_manifest")
    produced["report_manifest"] = report_manifest_path
    return produced


__all__ = [
    "ManifestValidationError",
    "OptionalPlotDependencyError",
    "REPORT_PROFILES",
    "REPORT_SCHEMA",
    "ReportDataError",
    "ReportRecord",
    "RunManifest",
    "ablation_csv",
    "ablation_rows",
    "collect_report_records",
    "discover_run_manifests",
    "efficiency_csv",
    "efficiency_latex",
    "generate_reports",
    "load_run_manifest",
    "load_run_manifests",
    "metrics_csv",
    "plot_ablation",
]
