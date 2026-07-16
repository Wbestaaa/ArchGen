"""Isolated, auditable execution of external baseline producers.

The official baseline environments are deliberately kept outside the ArchGen
runtime.  This module is the narrow bridge between a checksum-pinned safe input
pack and their controlled JSON output.  It never invokes a shell, never loads
``.env`` files, starts from a constructed environment, runs from a clean Git
archive rather than the mutable checkout, and publishes outputs plus a receipt
without replacing existing files.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tarfile
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from .artifacts import sha256_file
from .baseline_artifacts import (
    INFERCOM_SOURCE_REVISION,
    REACC_DENSE_BACKEND_ID,
    REACC_DENSE_MODEL_ID,
    REACC_SOURCE_REVISION,
    REACC_SPARSE_BACKEND_ID,
)
from .infercom_summary_pipeline import (
    InferComSummaryPipelineError,
    load_strict_json_object,
    validate_infercom_summary_input_pack,
    validate_infercom_summary_raw_results,
)
from .reacc_official_results import (
    ReACCOfficialResultError,
    load_reacc_input_pack_file,
    load_reacc_official_dense_result,
    load_reacc_official_sparse_result,
)

ProducerKind = Literal["reacc", "infercom"]

UPSTREAM_PRODUCER_RECEIPT_SCHEMA = "archgen.upstream-producer.execution-receipt/v1"
UPSTREAM_PRODUCER_RUNNER_VERSION = "archgen-upstream-producer-runner-v1"

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_REVISION_RE = re.compile(r"[0-9a-f]{40}\Z")
_ENV_NAME_RE = re.compile(r"[A-Z][A-Z0-9_]*\Z")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_PLACEHOLDER_RE = re.compile(r"\{[a-z_]+\}")
_CREDENTIAL_NAME_RE = re.compile(
    r"(?:^|[_-])(?:api[_-]?key|authorization|credential|cookie|password|secret|session|token)(?:$|[_-])",
    re.IGNORECASE,
)
_CREDENTIAL_PREFIX_RE = re.compile(r"(?:^|[=:])(sk-[A-Za-z0-9_-]{8,}|Bearer\s+\S+)", re.IGNORECASE)
_CREDENTIALED_URL_RE = re.compile(r"https?://[^\s/@:]+(?::[^\s/@]+)?@[^\s/]+", re.IGNORECASE)
_MAX_INTERCHANGE_BYTES = 512 * 1024 * 1024
_MAX_DEPENDENCY_LOCK_BYTES = 64 * 1024 * 1024
_MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024

_FIXED_ENVIRONMENT = {
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "PATH": "/usr/bin:/bin",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONHASHSEED": "0",
    "PYTHONNOUSERSITE": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "WANDB_DISABLED": "true",
}
_DYNAMIC_ENVIRONMENT_KEYS = {"HOME", "TMPDIR", "XDG_CACHE_HOME"}
_EXECUTION_CONTROL_ENVIRONMENT_NAMES = frozenset(
    {
        "ALL_PROXY",
        "BASH_ENV",
        "ENV",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_NOSYSTEM",
        "GIT_CONFIG_SYSTEM",
        "GIT_EXEC_PATH",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "NODE_OPTIONS",
        "PERL5OPT",
        "PYTHONHOME",
        "PYTHONPATH",
        "NO_PROXY",
        "RUBYOPT",
    }
)


class UpstreamProducerError(ValueError):
    """Fail-closed error carrying a stable, non-secret receipt code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.safe_message = message


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    model_id: str
    model_revision: str
    model_checksum_sha256: str


@dataclass(frozen=True, slots=True)
class BackendIdentity:
    role: str
    backend_id: str
    backend_version: str
    backend_config_sha256: str | None


@dataclass(frozen=True, slots=True)
class ProducerRequest:
    kind: ProducerKind
    checkout: Path
    checkout_revision: str
    checkout_archive_sha256: str
    input_pack: Path
    input_pack_sha256: str
    dependency_id: str
    dependency_lock: Path
    dependency_lock_sha256: str
    model: ModelIdentity
    backends: tuple[BackendIdentity, ...]
    outputs: Mapping[str, Path]
    receipt: Path
    command: tuple[str, ...]
    allow_environment: tuple[str, ...] = ()
    timeout_seconds: float = 86_400.0


def execute_upstream_producer(request: ProducerRequest) -> dict[str, Any]:
    """Execute one controlled producer and immutably publish its receipt.

    Expected command placeholders are ``{input_pack}``, ``{checkout}``, and
    either ``{dense_output}`` plus ``{sparse_output}`` or ``{raw_output}``.
    The returned receipt has ``status=failed`` instead of raising for ordinary
    execution failures.  An unusable/pre-existing receipt path still raises,
    because no trustworthy failure receipt can be committed in that case.
    """

    # Reject malformed or secret-bearing receipt fields before copying any of
    # them into an on-disk failure receipt.
    _validate_request_shape(request)
    _validate_command_template_for_receipt(request)
    started_at = _utc_now()
    total_started = time.perf_counter()
    receipt_path = _prepare_destination(request.receipt, label="execution receipt")
    staging_root: Path | None = None
    state = _initial_receipt_state(request, started_at=started_at)
    try:
        destinations = {
            role: _prepare_destination(
                path,
                label=f"{role} output",
                allow_existing_repair=True,
            )
            for role, path in request.outputs.items()
        }
        if len(set(destinations.values())) != len(destinations) or receipt_path in destinations.values():
            raise UpstreamProducerError("duplicate_destination", "producer destinations must be distinct")

        checkout = _safe_existing_directory(request.checkout, label="producer checkout")
        dependency_lock = _safe_existing_file(
            request.dependency_lock,
            label="dependency lock",
            max_bytes=_MAX_DEPENDENCY_LOCK_BYTES,
        )
        dependency_digest = sha256_file(dependency_lock)
        _expect_digest(dependency_digest, request.dependency_lock_sha256, "dependency lock")
        input_path, input_payload, input_digest = _load_input_pack(request)

        revision = _verify_checkout(checkout, request.checkout_revision)
        state["checkout"]["observed_revision"] = revision
        state["checkout"]["clean"] = True
        state["input_pack"]["observed_sha256"] = input_digest
        state["dependencies"]["observed_lock_sha256"] = dependency_digest

        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        staging_root = Path(tempfile.mkdtemp(prefix=".archgen-upstream-", dir=receipt_path.parent))
        source_root = staging_root / "source"
        source_root.mkdir(mode=0o700)
        archive_digest = _materialize_git_snapshot(checkout, revision, source_root, staging_root)
        state["checkout"]["observed_archive_sha256"] = archive_digest
        if not hmac.compare_digest(archive_digest, request.checkout_archive_sha256):
            raise UpstreamProducerError(
                "checkout_archive_mismatch",
                "producer checkout archive checksum does not match its pin",
            )

        staged_outputs = {
            role: staging_root / "outputs" / f"{role}.json" for role in _expected_output_roles(request.kind)
        }
        (staging_root / "outputs").mkdir(mode=0o700)
        environment = _isolated_environment(staging_root, request.allow_environment)
        command, executable, executable_digest = _prepare_command(
            request.command,
            kind=request.kind,
            checkout=checkout,
            source_root=source_root,
            input_pack=input_path,
            outputs=staged_outputs,
        )
        state["command"]["executable"] = str(executable)
        state["command"]["executable_sha256"] = executable_digest
        state["command"]["argv_sha256"] = _canonical_sha256(list(request.command))
        state["environment"]["allowed_keys"] = sorted(request.allow_environment)

        process_started = time.perf_counter()
        exit_code, timed_out = _run_process(
            command,
            cwd=source_root,
            environment=environment,
            timeout_seconds=request.timeout_seconds,
        )
        process_wall = time.perf_counter() - process_started
        state["process"].update(
            {
                "exit_code": exit_code,
                "timed_out": timed_out,
                "wall_seconds": process_wall,
            }
        )
        if timed_out:
            raise UpstreamProducerError("producer_timeout", "producer exceeded its explicit timeout")
        if exit_code != 0:
            raise UpstreamProducerError("producer_exit", "producer exited unsuccessfully")

        validated_outputs = _validate_outputs(
            request,
            input_payload=input_payload,
            input_digest=input_digest,
            staged_outputs=staged_outputs,
            destinations=destinations,
        )
        state["outputs"] = validated_outputs
        state["status"] = "success"
        state["error"] = None
        _finish_receipt(state, total_started)
        validate_upstream_producer_receipt(state)
        _publish_success_bundle(staged_outputs, destinations, state, receipt_path)
        return state
    except UpstreamProducerError as error:
        state["status"] = "failed"
        state["error"] = {"code": error.code, "message": error.safe_message}
        for output in state["outputs"]:
            output["published"] = False
        _finish_receipt(state, total_started)
        validate_upstream_producer_receipt(state)
        _publish_receipt(receipt_path, state)
        return state
    except (OSError, subprocess.SubprocessError, tarfile.TarError, ValueError) as error:
        del error
        state["status"] = "failed"
        state["error"] = {
            "code": "internal_execution_failure",
            "message": "producer execution failed closed during an internal operation",
        }
        _finish_receipt(state, total_started)
        validate_upstream_producer_receipt(state)
        _publish_receipt(receipt_path, state)
        return state
    finally:
        if staging_root is not None:
            shutil.rmtree(staging_root, ignore_errors=True)


def validate_upstream_producer_receipt(payload: Mapping[str, Any]) -> None:
    """Strictly validate an execution receipt before it is published/read."""

    _expect_keys(
        payload,
        {
            "schema",
            "runner_version",
            "producer_kind",
            "status",
            "started_at",
            "finished_at",
            "wall_seconds",
            "timing",
            "checkout",
            "input_pack",
            "dependencies",
            "identity",
            "command",
            "environment",
            "process",
            "outputs",
            "error",
        },
        "producer receipt",
    )
    _literal(payload["schema"], UPSTREAM_PRODUCER_RECEIPT_SCHEMA, "receipt schema")
    _literal(payload["runner_version"], UPSTREAM_PRODUCER_RUNNER_VERSION, "runner version")
    kind = _choice(payload["producer_kind"], {"reacc", "infercom"}, "producer kind")
    status = _choice(payload["status"], {"success", "failed"}, "receipt status")
    started_at = _timestamp(payload["started_at"], "started at")
    finished_at = _timestamp(payload["finished_at"], "finished at")
    if datetime.fromisoformat(finished_at) < datetime.fromisoformat(started_at):
        raise UpstreamProducerError("invalid_receipt", "receipt timestamps are reversed")
    _nonnegative_number(payload["wall_seconds"], "receipt wall seconds")
    timing = _object(payload["timing"], "timing")
    _expect_keys(
        timing, {"classification", "clock", "boundary", "total_wall_seconds", "producer_wall_seconds"}, "timing"
    )
    _literal(timing["classification"], "fine_offline_external_preparation", "timing classification")
    _literal(timing["clock"], "monotonic_wall", "timing clock")
    _literal(
        timing["boundary"],
        "accepted_request_to_validated_bundle_before_publication",
        "timing boundary",
    )
    if timing["total_wall_seconds"] != payload["wall_seconds"]:
        raise UpstreamProducerError("invalid_receipt", "timing total does not match receipt wall time")
    _nonnegative_number(timing["total_wall_seconds"], "timing total wall seconds")
    if timing["producer_wall_seconds"] is not None:
        _nonnegative_number(timing["producer_wall_seconds"], "producer wall seconds")

    checkout = _object(payload["checkout"], "checkout")
    _expect_keys(
        checkout,
        {
            "path",
            "expected_revision",
            "observed_revision",
            "clean",
            "expected_archive_sha256",
            "observed_archive_sha256",
        },
        "checkout",
    )
    _canonical_text(checkout["path"], "checkout path")
    _revision(checkout["expected_revision"], "expected checkout revision")
    _optional_revision(checkout["observed_revision"], "observed checkout revision")
    if checkout["clean"] is not True and checkout["clean"] is not False and checkout["clean"] is not None:
        raise UpstreamProducerError("invalid_receipt", "checkout clean state is invalid")
    _digest(checkout["expected_archive_sha256"], "expected checkout archive SHA-256")
    _optional_digest(checkout["observed_archive_sha256"], "observed checkout archive SHA-256")
    expected_revision = REACC_SOURCE_REVISION if kind == "reacc" else INFERCOM_SOURCE_REVISION
    if checkout["expected_revision"] != expected_revision:
        raise UpstreamProducerError("invalid_receipt", "receipt checkout revision is not the family source pin")

    input_pack = _object(payload["input_pack"], "input pack")
    _expect_keys(input_pack, {"path", "expected_sha256", "observed_sha256"}, "input pack")
    _canonical_text(input_pack["path"], "input path")
    _digest(input_pack["expected_sha256"], "expected input SHA-256")
    _optional_digest(input_pack["observed_sha256"], "observed input SHA-256")

    dependencies = _object(payload["dependencies"], "dependencies")
    _expect_keys(
        dependencies,
        {"dependency_id", "lock_path", "expected_lock_sha256", "observed_lock_sha256"},
        "dependencies",
    )
    _canonical_text(dependencies["dependency_id"], "dependency ID")
    _canonical_text(dependencies["lock_path"], "dependency lock path")
    _digest(dependencies["expected_lock_sha256"], "expected dependency lock SHA-256")
    _optional_digest(dependencies["observed_lock_sha256"], "observed dependency lock SHA-256")

    _validate_identity(_object(payload["identity"], "identity"), kind=kind)
    command = _object(payload["command"], "command")
    _expect_keys(command, {"argv", "argv_sha256", "executable", "executable_sha256", "shell"}, "command")
    argv = command["argv"]
    if not isinstance(argv, list) or not argv:
        raise UpstreamProducerError("invalid_receipt", "receipt command must be a non-empty argv array")
    for item in argv:
        _canonical_text(item, "command argument")
        _reject_credential_argument(str(item), secret_values=())
    _optional_digest(command["argv_sha256"], "argv SHA-256")
    if command["argv_sha256"] != _canonical_sha256(argv):
        raise UpstreamProducerError("invalid_receipt", "receipt argv checksum does not match")
    if command["executable"] is not None:
        _canonical_text(command["executable"], "command executable")
    _optional_digest(command["executable_sha256"], "executable SHA-256")
    _literal(command["shell"], False, "shell policy")

    environment = _object(payload["environment"], "environment")
    _expect_keys(environment, {"policy", "fixed_keys", "allowed_keys", "dotenv_loaded"}, "environment")
    _literal(environment["policy"], "constructed_minimal_allowlist", "environment policy")
    _literal(environment["dotenv_loaded"], False, "dotenv policy")
    for key_name in ("fixed_keys", "allowed_keys"):
        keys = environment[key_name]
        if not isinstance(keys, list) or keys != sorted(set(keys)):
            raise UpstreamProducerError("invalid_receipt", f"{key_name} must be a sorted unique array")
        for key in keys:
            _environment_name(key)
    if environment["fixed_keys"] != sorted(set(_FIXED_ENVIRONMENT) | _DYNAMIC_ENVIRONMENT_KEYS):
        raise UpstreamProducerError("invalid_receipt", "receipt fixed environment policy is incomplete")
    if set(environment["fixed_keys"]).intersection(environment["allowed_keys"]):
        raise UpstreamProducerError("invalid_receipt", "receipt environment allowlist overrides a fixed key")
    if any(_CREDENTIAL_NAME_RE.search(key) for key in environment["allowed_keys"]):
        raise UpstreamProducerError("invalid_receipt", "receipt environment allowlist contains a credential key")
    if status == "success" and any(_is_execution_control_environment(key) for key in environment["allowed_keys"]):
        raise UpstreamProducerError("invalid_receipt", "successful receipt allows an execution-control environment key")

    process = _object(payload["process"], "process")
    _expect_keys(process, {"exit_code", "timed_out", "wall_seconds", "stdout", "stderr"}, "process")
    if process["exit_code"] is not None and (
        isinstance(process["exit_code"], bool) or not isinstance(process["exit_code"], int)
    ):
        raise UpstreamProducerError("invalid_receipt", "process exit code must be an integer or null")
    if process["timed_out"] is not True and process["timed_out"] is not False and process["timed_out"] is not None:
        raise UpstreamProducerError("invalid_receipt", "process timeout state is invalid")
    if process["wall_seconds"] is not None:
        _nonnegative_number(process["wall_seconds"], "process wall seconds")
    _literal(process["stdout"], "discarded", "stdout policy")
    _literal(process["stderr"], "discarded", "stderr policy")

    outputs = payload["outputs"]
    if not isinstance(outputs, list):
        raise UpstreamProducerError("invalid_receipt", "receipt outputs must be an array")
    expected_roles = list(_expected_output_roles(kind))
    if [row.get("role") if isinstance(row, dict) else None for row in outputs] != expected_roles:
        raise UpstreamProducerError("invalid_receipt", "receipt output roles do not match producer kind")
    for raw in outputs:
        output = _object(raw, "output")
        _expect_keys(output, {"role", "path", "sha256", "size_bytes", "validated", "published"}, "output")
        _canonical_text(output["role"], "output role")
        _canonical_text(output["path"], "output path")
        _optional_digest(output["sha256"], "output SHA-256")
        if output["size_bytes"] is not None and (
            isinstance(output["size_bytes"], bool)
            or not isinstance(output["size_bytes"], int)
            or output["size_bytes"] < 0
        ):
            raise UpstreamProducerError("invalid_receipt", "output size must be non-negative or null")
        if not isinstance(output["validated"], bool) or not isinstance(output["published"], bool):
            raise UpstreamProducerError("invalid_receipt", "output states must be boolean")

    error = payload["error"]
    if status == "success":
        if error is not None or not outputs or not all(row["validated"] and row["published"] for row in outputs):
            raise UpstreamProducerError("invalid_receipt", "successful receipt is not fully committed")
        if any(row["sha256"] is None or row["size_bytes"] is None for row in outputs):
            raise UpstreamProducerError("invalid_receipt", "successful receipt lacks a complete output identity")
        if process["exit_code"] != 0 or process["timed_out"] is not False:
            raise UpstreamProducerError("invalid_receipt", "successful receipt has an invalid process result")
        if timing["producer_wall_seconds"] != process["wall_seconds"]:
            raise UpstreamProducerError("invalid_receipt", "producer timing does not match the process span")
        if process["wall_seconds"] is None or payload["wall_seconds"] < process["wall_seconds"]:
            raise UpstreamProducerError("invalid_receipt", "producer span exceeds total preparation wall time")
        if (
            checkout["observed_revision"] != checkout["expected_revision"]
            or checkout["clean"] is not True
            or checkout["observed_archive_sha256"] != checkout["expected_archive_sha256"]
            or input_pack["observed_sha256"] != input_pack["expected_sha256"]
            or dependencies["observed_lock_sha256"] != dependencies["expected_lock_sha256"]
            or command["argv_sha256"] is None
            or command["executable"] is None
            or command["executable_sha256"] is None
        ):
            raise UpstreamProducerError(
                "invalid_receipt", "successful receipt is missing a verified execution identity"
            )
    else:
        if not isinstance(error, dict) or set(error) != {"code", "message"}:
            raise UpstreamProducerError("invalid_receipt", "failed receipt must contain a strict error")
        _canonical_text(error["code"], "error code")
        _canonical_text(error["message"], "error message")
        if any(row["published"] for row in outputs):
            raise UpstreamProducerError("invalid_receipt", "failed receipt cannot publish producer outputs")


def _initial_receipt_state(request: ProducerRequest, *, started_at: str) -> dict[str, Any]:
    return {
        "schema": UPSTREAM_PRODUCER_RECEIPT_SCHEMA,
        "runner_version": UPSTREAM_PRODUCER_RUNNER_VERSION,
        "producer_kind": request.kind,
        "status": "failed",
        "started_at": started_at,
        "finished_at": started_at,
        "wall_seconds": 0.0,
        "timing": {
            "classification": "fine_offline_external_preparation",
            "clock": "monotonic_wall",
            "boundary": "accepted_request_to_validated_bundle_before_publication",
            "total_wall_seconds": 0.0,
            "producer_wall_seconds": None,
        },
        "checkout": {
            "path": str(Path(os.path.abspath(request.checkout))),
            "expected_revision": request.checkout_revision,
            "observed_revision": None,
            "clean": None,
            "expected_archive_sha256": request.checkout_archive_sha256,
            "observed_archive_sha256": None,
        },
        "input_pack": {
            "path": str(Path(os.path.abspath(request.input_pack))),
            "expected_sha256": request.input_pack_sha256,
            "observed_sha256": None,
        },
        "dependencies": {
            "dependency_id": request.dependency_id,
            "lock_path": str(Path(os.path.abspath(request.dependency_lock))),
            "expected_lock_sha256": request.dependency_lock_sha256,
            "observed_lock_sha256": None,
        },
        "identity": _identity_payload(request.model, request.backends),
        "command": {
            "argv": list(request.command),
            "argv_sha256": _canonical_sha256(list(request.command)),
            "executable": None,
            "executable_sha256": None,
            "shell": False,
        },
        "environment": {
            "policy": "constructed_minimal_allowlist",
            "fixed_keys": sorted(set(_FIXED_ENVIRONMENT) | _DYNAMIC_ENVIRONMENT_KEYS),
            "allowed_keys": sorted(request.allow_environment),
            "dotenv_loaded": False,
        },
        "process": {
            "exit_code": None,
            "timed_out": None,
            "wall_seconds": None,
            "stdout": "discarded",
            "stderr": "discarded",
        },
        "outputs": [
            {
                "role": role,
                "path": str(Path(os.path.abspath(request.outputs.get(role, Path(f"missing-{role}.json"))))),
                "sha256": None,
                "size_bytes": None,
                "validated": False,
                "published": False,
            }
            for role in _expected_output_roles(request.kind)
        ],
        "error": {"code": "not_started", "message": "producer execution did not start"},
    }


def _validate_request_shape(request: ProducerRequest) -> None:
    if request.kind not in {"reacc", "infercom"}:
        raise UpstreamProducerError("invalid_request", "producer kind is unsupported")
    _revision(request.checkout_revision, "checkout revision")
    _digest(request.checkout_archive_sha256, "checkout archive SHA-256")
    _digest(request.input_pack_sha256, "input pack SHA-256")
    _digest(request.dependency_lock_sha256, "dependency lock SHA-256")
    _canonical_text(request.dependency_id, "dependency ID")
    expected_source_revision = REACC_SOURCE_REVISION if request.kind == "reacc" else INFERCOM_SOURCE_REVISION
    if request.checkout_revision != expected_source_revision:
        raise UpstreamProducerError(
            "checkout_revision_mismatch",
            "producer checkout revision must equal the locked upstream source revision",
        )
    if not math.isfinite(request.timeout_seconds) or request.timeout_seconds <= 0:
        raise UpstreamProducerError("invalid_request", "producer timeout must be positive and finite")
    expected_roles = _expected_output_roles(request.kind)
    if tuple(request.outputs) != expected_roles:
        raise UpstreamProducerError("invalid_request", "producer output roles must use the locked order")
    for path in (
        request.checkout,
        request.input_pack,
        request.dependency_lock,
        request.receipt,
        *request.outputs.values(),
    ):
        if any(_is_environment_filename(part) for part in Path(path).parts):
            raise UpstreamProducerError("unsafe_path", "producer request paths cannot reference environment files")
    _validate_identity(_identity_payload(request.model, request.backends), kind=request.kind)
    if request.kind == "reacc":
        if request.model.model_id != REACC_DENSE_MODEL_ID:
            raise UpstreamProducerError("identity_mismatch", "ReACC model ID does not match the controlled schema")
        if tuple(backend.role for backend in request.backends) != ("dense", "sparse"):
            raise UpstreamProducerError("identity_mismatch", "ReACC requires dense then sparse backend identities")
        if request.backends[0].backend_id != REACC_DENSE_BACKEND_ID:
            raise UpstreamProducerError("identity_mismatch", "ReACC dense backend ID does not match")
        if request.backends[0].backend_config_sha256 is not None:
            raise UpstreamProducerError("identity_mismatch", "ReACC dense backend has no configuration digest field")
        if request.backends[1].backend_id != REACC_SPARSE_BACKEND_ID:
            raise UpstreamProducerError("identity_mismatch", "ReACC sparse backend ID does not match")
        if request.backends[1].backend_config_sha256 is None:
            raise UpstreamProducerError("identity_mismatch", "ReACC sparse backend configuration must be pinned")
    else:
        if tuple(backend.role for backend in request.backends) != ("summary",):
            raise UpstreamProducerError("identity_mismatch", "InferCom requires one summary backend identity")
        if request.backends[0].backend_config_sha256 is None:
            raise UpstreamProducerError("identity_mismatch", "InferCom backend configuration must be pinned")


def _validate_command_template_for_receipt(request: ProducerRequest) -> None:
    if not request.command:
        raise UpstreamProducerError("invalid_command", "producer command must not be empty")
    secret_values = _credential_environment_values()
    known = {
        "{checkout}",
        "{input_pack}",
        *{f"{{{role}_output}}" for role in _expected_output_roles(request.kind)},
    }
    required = {"{input_pack}", *{f"{{{role}_output}}" for role in _expected_output_roles(request.kind)}}
    for argument in request.command:
        _canonical_text(argument, "producer command argument")
        _reject_credential_argument(argument, secret_values=secret_values)
        if any(_is_environment_filename(part) for part in re.split(r"[/\\]", argument)):
            raise UpstreamProducerError(
                "command_contains_environment_file",
                "producer command cannot reference an environment file",
            )
        if set(_PLACEHOLDER_RE.findall(argument)) - known:
            raise UpstreamProducerError("invalid_command", "producer command contains an unknown placeholder")
    for placeholder in required:
        if sum(argument.count(placeholder) for argument in request.command) != 1:
            raise UpstreamProducerError("invalid_command", f"producer command must contain {placeholder} exactly once")
    for name in request.allow_environment:
        _environment_name(name)
        if _CREDENTIAL_NAME_RE.search(name) or name.startswith(("AWS_", "AZURE_", "GOOGLE_", "OPENAI_", "DEEPSEEK_")):
            raise UpstreamProducerError(
                "credential_environment_forbidden",
                "credential-bearing environment names are forbidden",
            )


def _load_input_pack(request: ProducerRequest) -> tuple[Path, dict[str, Any], str]:
    input_path = _safe_existing_file(
        request.input_pack,
        label="input pack",
        suffix=".json",
        max_bytes=_MAX_INTERCHANGE_BYTES,
    )
    try:
        if request.kind == "reacc":
            loaded = load_reacc_input_pack_file(input_path, expected_sha256=request.input_pack_sha256)
            return input_path, loaded.payload, loaded.artifact_sha256
        payload, digest = load_strict_json_object(input_path, expected_sha256=request.input_pack_sha256)
        validate_infercom_summary_input_pack(payload)
        return input_path, payload, digest
    except (ReACCOfficialResultError, InferComSummaryPipelineError) as error:
        raise UpstreamProducerError(
            "input_pack_invalid", "input pack failed strict checksum/protocol validation"
        ) from error


def _verify_checkout(checkout: Path, expected_revision: str) -> str:
    git = shutil.which("git", path=_FIXED_ENVIRONMENT["PATH"])
    if git is None:
        raise UpstreamProducerError("git_unavailable", "Git is required to verify a producer checkout")
    git_path = str(Path(git).resolve(strict=True))
    environment = {
        "LANG": "C",
        "LC_ALL": "C",
        "PATH": _FIXED_ENVIRONMENT["PATH"],
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
    }
    base = [git_path, "-c", "core.fsmonitor=false", "-C", str(checkout)]
    try:
        revision = subprocess.run(
            [*base, "rev-parse", "--verify", "HEAD^{commit}"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=environment,
            timeout=30,
        ).stdout.strip()
        status = subprocess.run(
            [*base, "status", "--porcelain=v1", "--untracked-files=all"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=environment,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError, UnicodeError) as error:
        raise UpstreamProducerError("checkout_invalid", "producer checkout is not a verifiable Git checkout") from error
    if _REVISION_RE.fullmatch(revision) is None or not hmac.compare_digest(revision, expected_revision):
        raise UpstreamProducerError("checkout_revision_mismatch", "producer checkout revision does not match its pin")
    if status:
        raise UpstreamProducerError("checkout_dirty", "producer checkout must have no tracked or untracked changes")
    return revision


def _materialize_git_snapshot(checkout: Path, revision: str, source_root: Path, staging_root: Path) -> str:
    git = shutil.which("git", path=_FIXED_ENVIRONMENT["PATH"])
    if git is None:
        raise UpstreamProducerError("git_unavailable", "Git is required to archive a producer checkout")
    archive_path = staging_root / "source.tar"
    environment = {
        "LANG": "C",
        "LC_ALL": "C",
        "PATH": _FIXED_ENVIRONMENT["PATH"],
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
    }
    with archive_path.open("xb") as archive_handle:
        completed = subprocess.run(
            [str(Path(git).resolve(strict=True)), "-C", str(checkout), "archive", "--format=tar", revision],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=archive_handle,
            stderr=subprocess.DEVNULL,
            env=environment,
            timeout=300,
        )
        archive_handle.flush()
        os.fsync(archive_handle.fileno())
    if completed.returncode != 0 or archive_path.stat().st_size > _MAX_ARCHIVE_BYTES:
        raise UpstreamProducerError("checkout_archive_failed", "pinned checkout could not be archived safely")
    archive_digest = sha256_file(archive_path)
    total_size = 0
    with tarfile.open(archive_path, mode="r:") as archive:
        for member in archive.getmembers():
            relative = PurePosixPath(member.name)
            if (
                relative.is_absolute()
                or not relative.parts
                or any(part in {"", ".", ".."} for part in relative.parts)
                or any(_is_environment_filename(part) for part in relative.parts)
            ):
                raise UpstreamProducerError("checkout_archive_unsafe", "checkout archive contains an unsafe path")
            destination = source_root.joinpath(*relative.parts)
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True, mode=0o755)
                continue
            if not member.isreg() or member.size < 0:
                raise UpstreamProducerError(
                    "checkout_archive_unsafe", "checkout archive contains a link or special entry"
                )
            total_size += member.size
            if total_size > _MAX_ARCHIVE_BYTES:
                raise UpstreamProducerError("checkout_archive_unsafe", "checkout archive expands beyond its size limit")
            destination.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
            extracted = archive.extractfile(member)
            if extracted is None:
                raise UpstreamProducerError("checkout_archive_unsafe", "checkout archive member cannot be read")
            with destination.open("xb") as output:
                shutil.copyfileobj(extracted, output, length=1024 * 1024)
            destination.chmod((member.mode & 0o555) or 0o444)
    archive_path.unlink()
    return archive_digest


def _prepare_command(
    template: Sequence[str],
    *,
    kind: ProducerKind,
    checkout: Path,
    source_root: Path,
    input_pack: Path,
    outputs: Mapping[str, Path],
) -> tuple[list[str], Path, str]:
    if not template:
        raise UpstreamProducerError("invalid_command", "producer command must not be empty")
    secret_values = _credential_environment_values()
    for argument in template:
        _canonical_text(argument, "producer command argument")
        _reject_credential_argument(argument, secret_values=secret_values)
        if any(_is_environment_filename(part) for part in re.split(r"[/\\]", argument)):
            raise UpstreamProducerError(
                "command_contains_environment_file", "producer command cannot reference an environment file"
            )
    executable_token = template[0]
    if _PLACEHOLDER_RE.search(executable_token) is not None:
        raise UpstreamProducerError("invalid_command", "producer executable cannot be a placeholder")
    executable_candidate = Path(executable_token)
    if not executable_candidate.is_absolute():
        raise UpstreamProducerError("invalid_command", "producer executable must be an absolute path")
    try:
        executable = executable_candidate.resolve(strict=True)
    except OSError as error:
        raise UpstreamProducerError("invalid_command", "producer executable does not exist") from error
    if not executable.is_file():
        raise UpstreamProducerError("invalid_command", "producer executable must resolve to a regular file")
    if executable == checkout or checkout in executable.parents:
        raise UpstreamProducerError("invalid_command", "producer executable must be external to the mutable checkout")

    replacements = {
        "{checkout}": str(source_root),
        "{input_pack}": str(input_pack),
        **{f"{{{role}_output}}": str(path) for role, path in outputs.items()},
    }
    required = ["{input_pack}", *[f"{{{role}_output}}" for role in _expected_output_roles(kind)]]
    for placeholder in required:
        if sum(argument.count(placeholder) for argument in template) != 1:
            raise UpstreamProducerError("invalid_command", f"producer command must contain {placeholder} exactly once")
    known = set(replacements)
    for argument in template:
        unknown = set(_PLACEHOLDER_RE.findall(argument)) - known
        if unknown:
            raise UpstreamProducerError("invalid_command", "producer command contains an unknown placeholder")
        checkout_text = str(checkout)
        if checkout_text in argument:
            raise UpstreamProducerError(
                "invalid_command", "producer command must address checkout files through {checkout}"
            )

    command: list[str] = []
    for argument in template:
        expanded = argument
        for placeholder, value in replacements.items():
            expanded = expanded.replace(placeholder, value)
        command.append(expanded)
    command[0] = str(executable)
    return command, executable, sha256_file(executable)


def _isolated_environment(staging_root: Path, allowed_names: Sequence[str]) -> dict[str, str]:
    environment = dict(_FIXED_ENVIRONMENT)
    home = staging_root / "home"
    temporary = staging_root / "tmp"
    cache = home / ".cache"
    home.mkdir(mode=0o700)
    temporary.mkdir(mode=0o700)
    cache.mkdir(mode=0o700)
    environment.update({"HOME": str(home), "TMPDIR": str(temporary), "XDG_CACHE_HOME": str(cache)})
    if tuple(sorted(set(allowed_names))) != tuple(sorted(allowed_names)):
        raise UpstreamProducerError("invalid_environment_allowlist", "environment allowlist must be unique")
    for name in allowed_names:
        _environment_name(name)
        if name in environment:
            raise UpstreamProducerError("invalid_environment_allowlist", "fixed environment keys cannot be overridden")
        if _CREDENTIAL_NAME_RE.search(name) or name.startswith(("AWS_", "AZURE_", "GOOGLE_", "OPENAI_", "DEEPSEEK_")):
            raise UpstreamProducerError(
                "credential_environment_forbidden", "credential-bearing environment names are forbidden"
            )
        if _is_execution_control_environment(name):
            raise UpstreamProducerError(
                "execution_control_environment_forbidden",
                "environment variables that alter loading or execution are forbidden",
            )
        if name not in os.environ:
            raise UpstreamProducerError(
                "missing_allowed_environment", "an explicitly allowed environment variable is absent"
            )
        value = os.environ[name]
        if _environment_value_contains_credential(value):
            raise UpstreamProducerError(
                "credential_environment_value_forbidden",
                "an allowed environment value appears to contain or alias a credential",
            )
        environment[name] = value
    return environment


def _run_process(
    command: Sequence[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    timeout_seconds: float,
) -> tuple[int | None, bool]:
    try:
        process = subprocess.Popen(
            list(command),
            cwd=cwd,
            env=dict(environment),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            shell=False,
            start_new_session=True,
        )
    except OSError as error:
        raise UpstreamProducerError("producer_start_failed", "producer process could not be started") from error
    try:
        try:
            return process.wait(timeout=timeout_seconds), False
        except subprocess.TimeoutExpired:
            _terminate_process_group(process.pid)
            process.wait()
            return process.returncode, True
    finally:
        # ``start_new_session=True`` makes the producer the process-group
        # leader.  The leader may exit successfully while leaving a daemonized
        # child behind; kill the whole group before any output is trusted.
        _terminate_process_group(process.pid)


def _terminate_process_group(process_group: int) -> None:
    """Best-effort cleanup for every child in the producer session."""

    try:
        os.killpg(process_group, signal.SIGKILL)
    except OSError:
        # The normal no-child case reports ESRCH after the leader exits.  A
        # cleanup failure must not hide the producer's real exit status; the
        # publication-stage checksum validation remains the final guard.
        pass


def _validate_outputs(
    request: ProducerRequest,
    *,
    input_payload: Mapping[str, Any],
    input_digest: str,
    staged_outputs: Mapping[str, Path],
    destinations: Mapping[str, Path],
) -> list[dict[str, Any]]:
    for role, path in staged_outputs.items():
        _safe_existing_file(path, label=f"producer {role} output", suffix=".json", max_bytes=_MAX_INTERCHANGE_BYTES)
    try:
        if request.kind == "reacc":
            dense_backend, sparse_backend = request.backends
            dense_sha = sha256_file(staged_outputs["dense"])
            sparse_sha = sha256_file(staged_outputs["sparse"])
            load_reacc_official_dense_result(
                staged_outputs["dense"],
                expected_sha256=dense_sha,
                input_pack=input_payload,
                input_pack_sha256=input_digest,
                expected_backend_version=dense_backend.backend_version,
                expected_model_revision=request.model.model_revision,
                expected_model_checksum_sha256=request.model.model_checksum_sha256,
            )
            if sparse_backend.backend_config_sha256 is None:
                raise UpstreamProducerError("identity_mismatch", "sparse backend configuration digest is missing")
            load_reacc_official_sparse_result(
                staged_outputs["sparse"],
                expected_sha256=sparse_sha,
                input_pack=input_payload,
                input_pack_sha256=input_digest,
                expected_backend_version=sparse_backend.backend_version,
                expected_backend_config_sha256=sparse_backend.backend_config_sha256,
            )
        else:
            raw_sha = sha256_file(staged_outputs["raw"])
            raw_payload, observed_sha = load_strict_json_object(staged_outputs["raw"], expected_sha256=raw_sha)
            validate_infercom_summary_raw_results(raw_payload, input_payload, input_pack_sha256=input_digest)
            if not hmac.compare_digest(observed_sha, raw_sha):
                raise UpstreamProducerError("output_validation_failed", "InferCom output changed while validating")
            model = _object(raw_payload.get("model"), "InferCom model")
            backend = _object(raw_payload.get("backend"), "InferCom backend")
            expected_model = _model_payload(request.model)
            expected_backend = _backend_payload(request.backends[0])
            if model != expected_model or backend != {
                key: value for key, value in expected_backend.items() if key != "role"
            }:
                raise UpstreamProducerError(
                    "identity_mismatch", "InferCom output model/backend identity does not match its lock"
                )
    except (ReACCOfficialResultError, InferComSummaryPipelineError) as error:
        raise UpstreamProducerError(
            "output_validation_failed", "producer output failed strict JSON/protocol validation"
        ) from error

    rows: list[dict[str, Any]] = []
    for role in _expected_output_roles(request.kind):
        path = staged_outputs[role]
        rows.append(
            {
                "role": role,
                "path": str(destinations[role]),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
                "validated": True,
                "published": True,
            }
        )
    return rows


def _publish_success_bundle(
    staged_outputs: Mapping[str, Path],
    destinations: Mapping[str, Path],
    receipt: Mapping[str, Any],
    receipt_path: Path,
) -> None:
    output_rows = {str(row["role"]): row for row in receipt["outputs"] if isinstance(row, Mapping)}
    staged_files: list[tuple[Path, Path, Mapping[str, Any]]] = []
    receipt_stage: Path | None = None
    published: list[Path] = []
    try:
        for role in _expected_output_roles(str(receipt["producer_kind"])):
            row = output_rows[role]
            temporary = _copy_to_destination_stage(staged_outputs[role], destinations[role])
            _verify_publish_stage(
                temporary,
                expected_sha256=str(row["sha256"]),
                expected_size=int(row["size_bytes"]),
                label=f"{role} publish stage",
            )
            staged_files.append((temporary, destinations[role], row))
        receipt_stage = _stage_bytes(receipt_path, _canonical_bytes(receipt))
        for temporary, destination, row in staged_files:
            if _publish_or_repair(
                temporary,
                destination,
                expected_sha256=str(row["sha256"]),
                expected_size=int(row["size_bytes"]),
            ):
                published.append(destination)
        # Close the repair/link-to-commit window as far as userspace permits:
        # every published destination must still match its validated stage
        # immediately before the receipt commit marker is linked.
        for temporary, destination, row in staged_files:
            _verify_publish_stage(
                destination,
                expected_sha256=str(row["sha256"]),
                expected_size=int(row["size_bytes"]),
                label=f"{row['role']} published output",
            )
            if not _files_equal(temporary, destination):
                raise UpstreamProducerError(
                    "publication_mismatch",
                    "published output changed before the receipt commit",
                )
        # The receipt is the commit marker.  It is always linked last and is
        # never treated as repairable once present.
        os.link(receipt_stage, receipt_path)
        published.append(receipt_path)
    except UpstreamProducerError:
        for path in reversed(published):
            path.unlink(missing_ok=True)
        raise
    except (FileExistsError, OSError) as error:
        for path in reversed(published):
            path.unlink(missing_ok=True)
        raise UpstreamProducerError(
            "publication_failed", "producer bundle could not be published without overwrite"
        ) from error
    finally:
        if receipt_stage is not None:
            receipt_stage.unlink(missing_ok=True)
        for temporary, _destination, _row in staged_files:
            temporary.unlink(missing_ok=True)


def _verify_publish_stage(
    path: Path,
    *,
    expected_sha256: str,
    expected_size: int,
    label: str,
) -> None:
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != expected_size
        or not hmac.compare_digest(sha256_file(path), expected_sha256)
    ):
        raise UpstreamProducerError(
            "publication_mismatch",
            f"{label} differs from the validated producer output",
        )


def _files_equal(left: Path, right: Path) -> bool:
    if left.stat().st_size != right.stat().st_size:
        return False
    with left.open("rb") as left_handle, right.open("rb") as right_handle:
        while True:
            left_chunk = left_handle.read(1024 * 1024)
            right_chunk = right_handle.read(1024 * 1024)
            if left_chunk != right_chunk:
                return False
            if not left_chunk:
                return True


def _publish_or_repair(
    temporary: Path,
    destination: Path,
    *,
    expected_sha256: str,
    expected_size: int,
) -> bool:
    """Link a new output or accept only an exact crash-window remainder."""

    try:
        os.link(temporary, destination)
        return True
    except FileExistsError:
        _verify_publish_stage(
            destination,
            expected_sha256=expected_sha256,
            expected_size=expected_size,
            label="existing partial output",
        )
        if not _files_equal(temporary, destination):
            raise UpstreamProducerError(
                "publication_mismatch",
                "existing partial output differs from the validated publish stage",
            ) from None
        return False


def _publish_receipt(path: Path, receipt: Mapping[str, Any]) -> None:
    temporary = _stage_bytes(path, _canonical_bytes(receipt))
    try:
        os.link(temporary, path)
    except FileExistsError as error:
        raise UpstreamProducerError("receipt_exists", "refusing to overwrite an execution receipt") from error
    finally:
        temporary.unlink(missing_ok=True)


def _copy_to_destination_stage(source: Path, destination: Path) -> Path:
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        with source.open("rb") as input_handle, temporary.open("xb") as output_handle:
            shutil.copyfileobj(input_handle, output_handle, length=1024 * 1024)
            output_handle.flush()
            os.fsync(output_handle.fileno())
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def _stage_bytes(destination: Path, payload: bytes) -> Path:
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def _prepare_destination(
    path: Path,
    *,
    label: str,
    allow_existing_repair: bool = False,
) -> Path:
    absolute = Path(os.path.abspath(path))
    if absolute.suffix.lower() != ".json":
        raise UpstreamProducerError("unsafe_path", f"{label} must use the .json suffix")
    if any(_is_environment_filename(part) for part in absolute.parts):
        raise UpstreamProducerError("unsafe_path", f"{label} cannot be an environment file")
    _ensure_no_symlink_components(absolute.parent)
    absolute.parent.mkdir(parents=True, exist_ok=True)
    _ensure_no_symlink_components(absolute.parent)
    if absolute.is_symlink():
        raise UpstreamProducerError("destination_exists", f"refusing to overwrite an existing {label}")
    if absolute.exists():
        if allow_existing_repair and absolute.is_file():
            return absolute
        raise UpstreamProducerError("destination_exists", f"refusing to overwrite an existing {label}")
    return absolute


def _safe_existing_file(
    path: Path,
    *,
    label: str,
    suffix: str | None = None,
    max_bytes: int,
) -> Path:
    absolute = Path(os.path.abspath(path))
    if suffix is not None and absolute.suffix.lower() != suffix:
        raise UpstreamProducerError("unsafe_path", f"{label} has an unsupported suffix")
    if any(_is_environment_filename(part) for part in absolute.parts):
        raise UpstreamProducerError("unsafe_path", f"{label} cannot be an environment file")
    _ensure_no_symlink_components(absolute)
    if not absolute.is_file() or absolute.stat().st_size > max_bytes:
        raise UpstreamProducerError("unsafe_path", f"{label} must be a size-bounded regular file")
    return absolute


def _safe_existing_directory(path: Path, *, label: str) -> Path:
    absolute = Path(os.path.abspath(path))
    if any(_is_environment_filename(part) for part in absolute.parts):
        raise UpstreamProducerError("unsafe_path", f"{label} cannot be an environment path")
    _ensure_no_symlink_components(absolute)
    if not absolute.is_dir():
        raise UpstreamProducerError("unsafe_path", f"{label} must be a directory")
    return absolute


def _ensure_no_symlink_components(path: Path) -> None:
    for component in (path, *path.parents):
        if component.is_symlink():
            raise UpstreamProducerError("symlink_forbidden", "producer paths cannot traverse symbolic links")


def _expected_output_roles(kind: str) -> tuple[str, ...]:
    if kind == "reacc":
        return ("dense", "sparse")
    if kind == "infercom":
        return ("raw",)
    raise UpstreamProducerError("invalid_request", "producer kind is unsupported")


def _identity_payload(model: ModelIdentity, backends: Sequence[BackendIdentity]) -> dict[str, Any]:
    return {"model": _model_payload(model), "backends": [_backend_payload(backend) for backend in backends]}


def _model_payload(model: ModelIdentity) -> dict[str, str]:
    return {
        "model_id": model.model_id,
        "model_revision": model.model_revision,
        "model_checksum_sha256": model.model_checksum_sha256,
    }


def _backend_payload(backend: BackendIdentity) -> dict[str, Any]:
    return {
        "role": backend.role,
        "backend_id": backend.backend_id,
        "backend_version": backend.backend_version,
        "backend_config_sha256": backend.backend_config_sha256,
    }


def _validate_identity(payload: Mapping[str, Any], *, kind: str) -> None:
    _expect_keys(payload, {"model", "backends"}, "producer identity")
    model = _object(payload["model"], "model identity")
    _expect_keys(model, {"model_id", "model_revision", "model_checksum_sha256"}, "model identity")
    _canonical_text(model["model_id"], "model ID")
    _canonical_text(model["model_revision"], "model revision")
    _digest(model["model_checksum_sha256"], "model checksum")
    backends = payload["backends"]
    if not isinstance(backends, list) or len(backends) != (2 if kind == "reacc" else 1):
        raise UpstreamProducerError("invalid_receipt", "producer backend identity count is invalid")
    expected_roles = ("dense", "sparse") if kind == "reacc" else ("summary",)
    for expected_role, raw in zip(expected_roles, backends, strict=True):
        backend = _object(raw, "backend identity")
        _expect_keys(backend, {"role", "backend_id", "backend_version", "backend_config_sha256"}, "backend identity")
        _literal(backend["role"], expected_role, "backend role")
        _canonical_text(backend["backend_id"], "backend ID")
        _canonical_text(backend["backend_version"], "backend version")
        _optional_digest(backend["backend_config_sha256"], "backend configuration SHA-256")
    if kind == "reacc":
        if model["model_id"] != REACC_DENSE_MODEL_ID:
            raise UpstreamProducerError("invalid_receipt", "receipt ReACC model ID is invalid")
        if backends[0]["backend_id"] != REACC_DENSE_BACKEND_ID or backends[0]["backend_config_sha256"] is not None:
            raise UpstreamProducerError("invalid_receipt", "receipt ReACC dense backend identity is invalid")
        if backends[1]["backend_id"] != REACC_SPARSE_BACKEND_ID or backends[1]["backend_config_sha256"] is None:
            raise UpstreamProducerError("invalid_receipt", "receipt ReACC sparse backend identity is invalid")
    elif backends[0]["backend_config_sha256"] is None:
        raise UpstreamProducerError("invalid_receipt", "receipt InferCom backend configuration is unpinned")


def _finish_receipt(receipt: dict[str, Any], started: float) -> None:
    receipt["finished_at"] = _utc_now()
    receipt["wall_seconds"] = time.perf_counter() - started
    receipt["timing"]["total_wall_seconds"] = receipt["wall_seconds"]
    receipt["timing"]["producer_wall_seconds"] = receipt["process"]["wall_seconds"]


def _canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")


def _canonical_sha256(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _reject_credential_argument(argument: str, *, secret_values: Sequence[str]) -> None:
    option_name = argument.split("=", 1)[0]
    if (argument.startswith("-") and _CREDENTIAL_NAME_RE.search(option_name)) or _CREDENTIAL_PREFIX_RE.search(argument):
        raise UpstreamProducerError("credential_command_forbidden", "producer command appears to contain a credential")
    if any(value in argument for value in secret_values):
        raise UpstreamProducerError("credential_command_forbidden", "producer command contains a credential value")


def _credential_environment_values() -> tuple[str, ...]:
    return tuple(
        value for name, value in os.environ.items() if value and len(value) >= 8 and _CREDENTIAL_NAME_RE.search(name)
    )


def _is_execution_control_environment(name: str) -> bool:
    return name in _EXECUTION_CONTROL_ENVIRONMENT_NAMES or name.startswith(("DYLD_", "GIT_"))


def _environment_value_contains_credential(value: str) -> bool:
    if _CREDENTIAL_PREFIX_RE.search(value) or _CREDENTIALED_URL_RE.search(value):
        return True
    return any(hmac.compare_digest(value, secret) for secret in _credential_environment_values())


def _environment_name(value: Any) -> str:
    if not isinstance(value, str) or _ENV_NAME_RE.fullmatch(value) is None:
        raise UpstreamProducerError(
            "invalid_environment_allowlist", "environment names must be canonical uppercase names"
        )
    return value


def _is_environment_filename(value: str) -> bool:
    lowered = value.lower()
    return lowered == ".env" or lowered.startswith(".env.")


def _expect_digest(actual: str, expected: str, label: str) -> None:
    if not hmac.compare_digest(_digest(actual, label), _digest(expected, f"expected {label}")):
        raise UpstreamProducerError("checksum_mismatch", f"{label} checksum does not match its pin")


def _expect_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise UpstreamProducerError("invalid_receipt", f"{label} has missing or unknown fields")


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise UpstreamProducerError("invalid_receipt", f"{label} must be an object")
    return value


def _literal(value: Any, expected: Any, label: str) -> None:
    if type(value) is not type(expected) or value != expected:
        raise UpstreamProducerError("invalid_receipt", f"{label} does not match")


def _choice(value: Any, choices: set[str], label: str) -> str:
    result = _canonical_text(value, label)
    if result not in choices:
        raise UpstreamProducerError("invalid_receipt", f"{label} is unsupported")
    return result


def _canonical_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip() or _CONTROL_RE.search(value):
        raise UpstreamProducerError("invalid_request", f"{label} must be canonical non-empty text")
    return value


def _digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise UpstreamProducerError("invalid_request", f"{label} must be a lowercase SHA-256 digest")
    return value


def _optional_digest(value: Any, label: str) -> str | None:
    if value is None:
        return None
    return _digest(value, label)


def _revision(value: Any, label: str) -> str:
    if not isinstance(value, str) or _REVISION_RE.fullmatch(value) is None:
        raise UpstreamProducerError("invalid_request", f"{label} must be a lowercase 40-character Git revision")
    return value


def _optional_revision(value: Any, label: str) -> str | None:
    if value is None:
        return None
    return _revision(value, label)


def _nonnegative_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
        raise UpstreamProducerError("invalid_receipt", f"{label} must be a finite non-negative number")
    return float(value)


def _timestamp(value: Any, label: str) -> str:
    result = _canonical_text(value, label)
    try:
        parsed = datetime.fromisoformat(result)
    except ValueError as error:
        raise UpstreamProducerError("invalid_receipt", f"{label} must be an ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise UpstreamProducerError("invalid_receipt", f"{label} must include a timezone")
    return result


__all__ = [
    "BackendIdentity",
    "ModelIdentity",
    "ProducerRequest",
    "UPSTREAM_PRODUCER_RECEIPT_SCHEMA",
    "UPSTREAM_PRODUCER_RUNNER_VERSION",
    "UpstreamProducerError",
    "execute_upstream_producer",
    "validate_upstream_producer_receipt",
]
