from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from archgen import upstream_producer
from archgen.baseline_artifacts import (
    INFERCOM_SOURCE_REVISION,
    REACC_DENSE_MODEL_ID,
    REACC_SOURCE_REVISION,
)
from archgen.infercom_summary_pipeline import canonical_json_bytes
from archgen.infercom_summary_producer import build_producer_identity
from archgen.upstream_producer import validate_upstream_producer_receipt

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "scripts" / "run_upstream_producer.py"
DUMMY = ROOT / "tests" / "fixtures" / "upstream_producer_dummy.py"
REACC_ARCHIVE_SHA256 = "4da4816c86efdfd1792d90f53ad7106b5b146291dc8af0b4b3c3bcb9dd137274"
INFERCOM_ARCHIVE_SHA256 = "4fff110dcbf136e1a60f7bc2ad7b2e7b77e8a6d4eb02b26c2973951fc4d4108b"
OFFICIAL_CHECKOUTS = (
    ROOT / "utils" / "ReACC-official" / ".git",
    ROOT / "utils" / "InferCom-official" / ".git",
)
pytestmark = pytest.mark.skipif(
    not all(path.is_dir() for path in OFFICIAL_CHECKOUTS),
    reason="requires pinned external ReACC and InferCom Git checkouts under utils/",
)


def _fixture_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> str:
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return _sha_file(path)


def _dependency_lock(root: Path) -> tuple[Path, str]:
    path = root / "producer-requirements.lock"
    path.write_text("fixture-producer==1.0 --hash=sha256:fixture\n", encoding="utf-8")
    return path, _sha_file(path)


def _environment() -> dict[str, str]:
    api_secret_value = "s" + "k-fixture-must-never-reach-child"
    return {
        **os.environ,
        "FIXTURE_ALLOWED": "yes",
        "DEEPSEEK_API_KEY": api_secret_value,
        "HTTPS_PROXY": "http://credential-proxy.invalid",
    }


def _run(command: list[str], *, environment: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    isolated_wrapper_command = [command[0], "-E", *command[1:]]
    return subprocess.run(
        isolated_wrapper_command,
        cwd=ROOT,
        env=_environment() if environment is None else environment,
        check=False,
        capture_output=True,
        text=True,
    )


def _reacc_case(root: Path, *, extra_dummy_args: tuple[str, ...] = ()) -> tuple[list[str], Path, Path, Path]:
    helpers = _fixture_module(
        f"_archgen_reacc_fixture_{root.name}",
        ROOT / "tests" / "unit" / "test_reacc_official_results.py",
    )
    pack = helpers._pack()  # noqa: SLF001 - shared controlled fixture builder
    pack_path = root / "reacc-input.json"
    pack_sha = _write_json(pack_path, pack)
    dense_source = root / "dense-source.json"
    sparse_source = root / "sparse-source.json"
    helpers._write(dense_source, helpers._dense_result(pack, pack_sha))  # noqa: SLF001
    helpers._write(sparse_source, helpers._sparse_result(pack, pack_sha))  # noqa: SLF001
    lock_path, lock_sha = _dependency_lock(root)
    dense_output = root / "published" / "dense.json"
    sparse_output = root / "published" / "sparse.json"
    receipt = root / "receipts" / "reacc.json"
    command = [
        sys.executable,
        str(CLI),
        "--family",
        "reacc",
        "--checkout",
        str(ROOT / "utils" / "ReACC-official"),
        "--checkout-revision",
        REACC_SOURCE_REVISION,
        "--checkout-archive-sha256",
        REACC_ARCHIVE_SHA256,
        "--input-pack",
        str(pack_path),
        "--input-pack-sha256",
        pack_sha,
        "--dependency-id",
        "fixture-reacc-lock",
        "--dependency-lock",
        str(lock_path),
        "--dependency-lock-sha256",
        lock_sha,
        "--model-id",
        REACC_DENSE_MODEL_ID,
        "--model-revision",
        helpers.DENSE_MODEL_REVISION,
        "--model-checksum-sha256",
        helpers.DENSE_MODEL_SHA,
        "--dense-output",
        str(dense_output),
        "--sparse-output",
        str(sparse_output),
        "--dense-backend-version",
        helpers.DENSE_BACKEND_VERSION,
        "--sparse-backend-version",
        helpers.SPARSE_BACKEND_VERSION,
        "--sparse-backend-config-sha256",
        helpers.SPARSE_CONFIG_SHA,
        "--receipt",
        str(receipt),
        "--allow-env",
        "FIXTURE_ALLOWED",
        "--no-api",
        "--",
        sys.executable,
        str(DUMMY),
        "--family",
        "reacc",
        "--input",
        "{input_pack}",
        "--dense-source",
        str(dense_source),
        "--sparse-source",
        str(sparse_source),
        "--dense-output",
        "{dense_output}",
        "--sparse-output",
        "{sparse_output}",
        *extra_dummy_args,
    ]
    return command, receipt, dense_output, sparse_output


def _infercom_case(root: Path, *, extra_dummy_args: tuple[str, ...] = ()) -> tuple[list[str], Path, Path]:
    helpers = _fixture_module(
        f"_archgen_infercom_fixture_{root.name}",
        ROOT / "tests" / "unit" / "test_infercom_summary_pipeline.py",
    )
    pack = helpers._pack(root / "visible-repository")  # noqa: SLF001
    pack_path = root / "infercom-input.json"
    pack_path.write_bytes(canonical_json_bytes(pack))
    pack_sha = _sha_file(pack_path)
    raw = helpers._raw(pack)  # noqa: SLF001
    raw_source = root / "raw-source.json"
    raw_source.write_bytes(canonical_json_bytes(raw))
    lock_path, lock_sha = _dependency_lock(root)
    raw_output = root / "published" / "raw.json"
    receipt = root / "receipts" / "infercom.json"
    command = [
        sys.executable,
        str(CLI),
        "--family",
        "infercom",
        "--checkout",
        str(ROOT / "utils" / "InferCom-official"),
        "--checkout-revision",
        INFERCOM_SOURCE_REVISION,
        "--checkout-archive-sha256",
        INFERCOM_ARCHIVE_SHA256,
        "--input-pack",
        str(pack_path),
        "--input-pack-sha256",
        pack_sha,
        "--dependency-id",
        "fixture-infercom-lock",
        "--dependency-lock",
        str(lock_path),
        "--dependency-lock-sha256",
        lock_sha,
        "--model-id",
        raw["model"]["model_id"],
        "--model-revision",
        raw["model"]["model_revision"],
        "--model-checksum-sha256",
        raw["model"]["model_checksum_sha256"],
        "--raw-output",
        str(raw_output),
        "--backend-id",
        raw["backend"]["backend_id"],
        "--backend-version",
        raw["backend"]["backend_version"],
        "--backend-config-sha256",
        raw["backend"]["backend_config_sha256"],
        "--receipt",
        str(receipt),
        "--allow-env",
        "FIXTURE_ALLOWED",
        "--no-api",
        "--",
        sys.executable,
        str(DUMMY),
        "--family",
        "infercom",
        "--input",
        "{input_pack}",
        "--raw-source",
        str(raw_source),
        "--raw-output",
        "{raw_output}",
        *extra_dummy_args,
    ]
    return command, receipt, raw_output


def _infercom_adapter_case(root: Path) -> tuple[list[str], Path, Path]:
    helpers = _fixture_module(
        f"_archgen_infercom_adapter_fixture_{root.name}",
        ROOT / "tests" / "unit" / "test_infercom_summary_pipeline.py",
    )
    pack = helpers._pack(root / "visible-repository")  # noqa: SLF001
    pack_path = root / "infercom-adapter-input.json"
    pack_path.write_bytes(canonical_json_bytes(pack))
    pack_sha = _sha_file(pack_path)
    lock_path, lock_sha = _dependency_lock(root)
    identity = build_producer_identity(profile="fixture", dependency_lock=lock_path)
    identity_path = root / "infercom-adapter-identity.json"
    identity_path.write_bytes(canonical_json_bytes(identity))
    identity_sha = _sha_file(identity_path)
    model = identity["model"]
    backend = identity["backend"]
    raw_output = root / "published" / "adapter-raw.json"
    receipt = root / "receipts" / "infercom-adapter.json"
    command = [
        sys.executable,
        str(CLI),
        "--family",
        "infercom",
        "--checkout",
        str(ROOT / "utils" / "InferCom-official"),
        "--checkout-revision",
        INFERCOM_SOURCE_REVISION,
        "--checkout-archive-sha256",
        INFERCOM_ARCHIVE_SHA256,
        "--input-pack",
        str(pack_path),
        "--input-pack-sha256",
        pack_sha,
        "--dependency-id",
        "fixture-infercom-adapter-lock",
        "--dependency-lock",
        str(lock_path),
        "--dependency-lock-sha256",
        lock_sha,
        "--model-id",
        model["model_id"],
        "--model-revision",
        model["model_revision"],
        "--model-checksum-sha256",
        model["model_checksum_sha256"],
        "--raw-output",
        str(raw_output),
        "--backend-id",
        backend["backend_id"],
        "--backend-version",
        backend["backend_version"],
        "--backend-config-sha256",
        backend["backend_config_sha256"],
        "--receipt",
        str(receipt),
        "--no-api",
        "--",
        sys.executable,
        str(ROOT / "src" / "archgen" / "infercom_summary_producer.py"),
        "produce",
        "--input",
        "{input_pack}",
        "--identity",
        str(identity_path),
        "--identity-sha256",
        identity_sha,
        "--dependency-lock",
        str(lock_path),
        "--official-checkout",
        "{checkout}",
        "--raw-output",
        "{raw_output}",
        "--no-api",
    ]
    return command, receipt, raw_output


def test_reacc_family_runs_strict_pair_and_commits_auditable_receipt(tmp_path: Path) -> None:
    command, receipt_path, dense_output, sparse_output = _reacc_case(tmp_path)
    completed = _run(command)
    assert completed.returncode == 0, completed.stderr
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    validate_upstream_producer_receipt(receipt)
    assert receipt["status"] == "success"
    assert receipt["checkout"]["observed_revision"] == REACC_SOURCE_REVISION
    assert receipt["checkout"]["expected_archive_sha256"] == REACC_ARCHIVE_SHA256
    assert receipt["checkout"]["observed_archive_sha256"] == REACC_ARCHIVE_SHA256
    assert receipt["input_pack"]["observed_sha256"] == receipt["input_pack"]["expected_sha256"]
    assert receipt["process"]["exit_code"] == 0
    assert receipt["process"]["wall_seconds"] >= 0
    assert receipt["wall_seconds"] >= receipt["process"]["wall_seconds"]
    assert [row["sha256"] for row in receipt["outputs"]] == [_sha_file(dense_output), _sha_file(sparse_output)]
    assert "DEEPSEEK_API_KEY" not in receipt_path.read_text(encoding="utf-8")
    assert "sk-fixture" not in completed.stdout + completed.stderr + receipt_path.read_text(encoding="utf-8")

    repeated = _run(command)
    assert repeated.returncode == 2
    assert json.loads(receipt_path.read_text(encoding="utf-8")) == receipt

    # Simulate a crash after the first output link but before the receipt
    # commit marker.  Exact existing bytes are retained and the missing bundle
    # members are repaired idempotently.
    dense_before = dense_output.read_bytes()
    sparse_before = sparse_output.read_bytes()
    receipt_path.unlink()
    sparse_output.unlink()
    repaired = _run(command)
    assert repaired.returncode == 0, repaired.stderr
    assert dense_output.read_bytes() == dense_before
    assert sparse_output.read_bytes() == sparse_before
    assert receipt_path.is_file()


def test_infercom_family_runs_semantic_raw_loader_and_records_identity(tmp_path: Path) -> None:
    command, receipt_path, raw_output = _infercom_case(tmp_path)
    completed = _run(command)
    assert completed.returncode == 0, completed.stderr
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    validate_upstream_producer_receipt(receipt)
    assert receipt["status"] == "success"
    assert receipt["producer_kind"] == "infercom"
    assert receipt["checkout"]["observed_revision"] == INFERCOM_SOURCE_REVISION
    assert receipt["checkout"]["expected_archive_sha256"] == INFERCOM_ARCHIVE_SHA256
    assert receipt["checkout"]["observed_archive_sha256"] == INFERCOM_ARCHIVE_SHA256
    assert receipt["outputs"] == [
        {
            "role": "raw",
            "path": str(raw_output),
            "sha256": _sha_file(raw_output),
            "size_bytes": raw_output.stat().st_size,
            "validated": True,
            "published": True,
        }
    ]
    assert receipt["identity"]["model"]["model_id"] == "meta-llama/Meta-Llama-3-8B-Instruct"
    assert receipt["identity"]["backends"][0]["role"] == "summary"


def test_infercom_strict_adapter_runs_through_isolated_bridge(tmp_path: Path) -> None:
    command, receipt_path, raw_output = _infercom_adapter_case(tmp_path)
    completed = _run(command)
    assert completed.returncode == 0, completed.stderr
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    validate_upstream_producer_receipt(receipt)
    assert receipt["status"] == "success"
    assert receipt["producer_kind"] == "infercom"
    assert receipt["environment"]["dotenv_loaded"] is False
    assert receipt["environment"]["allowed_keys"] == []
    assert receipt["outputs"][0]["sha256"] == _sha_file(raw_output)
    raw = json.loads(raw_output.read_text(encoding="utf-8"))
    assert raw["model"] == receipt["identity"]["model"]
    expected_backend = dict(receipt["identity"]["backends"][0])
    expected_backend.pop("role")
    assert raw["backend"] == expected_backend


@pytest.mark.parametrize("failure_mode", ("--invalid-json", "--symlink-output"))
def test_invalid_or_linked_producer_output_fails_closed_with_receipt(tmp_path: Path, failure_mode: str) -> None:
    command, receipt_path, raw_output = _infercom_case(tmp_path, extra_dummy_args=(failure_mode,))
    completed = _run(command)
    assert completed.returncode == 2
    assert receipt_path.is_file()
    assert not raw_output.exists() and not raw_output.is_symlink()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    validate_upstream_producer_receipt(receipt)
    assert receipt["status"] == "failed"
    assert receipt["error"]["code"] in {"output_validation_failed", "symlink_forbidden"}
    assert receipt["outputs"][0]["published"] is False
    assert receipt["process"]["exit_code"] == 0


def test_dependency_mismatch_fails_before_process_and_does_not_publish_output(tmp_path: Path) -> None:
    command, receipt_path, dense_output, sparse_output = _reacc_case(tmp_path)
    digest_index = command.index("--dependency-lock-sha256") + 1
    command[digest_index] = "0" * 64
    completed = _run(command)
    assert completed.returncode == 2
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    validate_upstream_producer_receipt(receipt)
    assert receipt["error"]["code"] == "checksum_mismatch"
    assert receipt["process"]["exit_code"] is None
    assert not dense_output.exists() and not sparse_output.exists()


def test_archive_checksum_mismatch_fails_after_archive_and_before_producer(tmp_path: Path) -> None:
    command, receipt_path, raw_output = _infercom_case(tmp_path)
    digest_index = command.index("--checkout-archive-sha256") + 1
    command[digest_index] = "0" * 64
    completed = _run(command)
    assert completed.returncode == 2
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    validate_upstream_producer_receipt(receipt)
    assert receipt["status"] == "failed"
    assert receipt["error"]["code"] == "checkout_archive_mismatch"
    assert receipt["checkout"]["expected_archive_sha256"] == "0" * 64
    assert receipt["checkout"]["observed_archive_sha256"] == INFERCOM_ARCHIVE_SHA256
    assert receipt["process"]["exit_code"] is None
    assert not raw_output.exists()


def test_existing_destination_is_never_overwritten_and_failure_is_receipted(tmp_path: Path) -> None:
    command, receipt_path, dense_output, sparse_output = _reacc_case(tmp_path)
    dense_output.parent.mkdir(parents=True)
    original = b"user-owned-result\n"
    dense_output.write_bytes(original)
    completed = _run(command)
    assert completed.returncode == 2
    assert dense_output.read_bytes() == original
    assert not sparse_output.exists()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    validate_upstream_producer_receipt(receipt)
    assert receipt["status"] == "failed"
    assert receipt["error"]["code"] == "publication_mismatch"
    assert receipt["process"]["exit_code"] == 0


def test_publish_stage_is_rechecked_and_partial_outputs_must_match_exactly(tmp_path: Path) -> None:
    dense_bytes = b'{"dense":true}\n'
    sparse_bytes = b'{"sparse":true}\n'
    dense_stage = tmp_path / "dense-stage.json"
    sparse_stage = tmp_path / "sparse-stage.json"
    dense_stage.write_bytes(dense_bytes)
    sparse_stage.write_bytes(sparse_bytes)
    dense_output = tmp_path / "dense.json"
    sparse_output = tmp_path / "sparse.json"
    receipt_path = tmp_path / "receipt.json"
    dense_output.write_bytes(dense_bytes)
    receipt = {
        "producer_kind": "reacc",
        "outputs": [
            {
                "role": "dense",
                "sha256": hashlib.sha256(dense_bytes).hexdigest(),
                "size_bytes": len(dense_bytes),
            },
            {
                "role": "sparse",
                "sha256": hashlib.sha256(sparse_bytes).hexdigest(),
                "size_bytes": len(sparse_bytes),
            },
        ],
    }
    upstream_producer._publish_success_bundle(
        {"dense": dense_stage, "sparse": sparse_stage},
        {"dense": dense_output, "sparse": sparse_output},
        receipt,
        receipt_path,
    )
    assert dense_output.read_bytes() == dense_bytes
    assert sparse_output.read_bytes() == sparse_bytes
    assert receipt_path.is_file()

    bad_stage = tmp_path / "bad-stage.json"
    other_stage = tmp_path / "other-stage.json"
    bad_stage.write_bytes(b"same-size-bad!\n")
    other_stage.write_bytes(sparse_bytes)
    bad_receipt = tmp_path / "bad-receipt.json"
    bad_dense = tmp_path / "bad-dense.json"
    bad_sparse = tmp_path / "bad-sparse.json"
    with pytest.raises(upstream_producer.UpstreamProducerError) as raised:
        upstream_producer._publish_success_bundle(
            {"dense": bad_stage, "sparse": other_stage},
            {"dense": bad_dense, "sparse": bad_sparse},
            receipt,
            bad_receipt,
        )
    assert raised.value.code == "publication_mismatch"
    assert not bad_dense.exists() and not bad_sparse.exists() and not bad_receipt.exists()


def test_output_tamper_before_receipt_commit_rolls_back_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dense_stage = tmp_path / "dense-stage.json"
    sparse_stage = tmp_path / "sparse-stage.json"
    dense_stage.write_bytes(b"dense\n")
    sparse_stage.write_bytes(b"sparse\n")
    dense_output = tmp_path / "dense.json"
    sparse_output = tmp_path / "sparse.json"
    receipt_path = tmp_path / "receipt.json"
    receipt = {
        "producer_kind": "reacc",
        "outputs": [
            {
                "role": "dense",
                "sha256": hashlib.sha256(dense_stage.read_bytes()).hexdigest(),
                "size_bytes": dense_stage.stat().st_size,
            },
            {
                "role": "sparse",
                "sha256": hashlib.sha256(sparse_stage.read_bytes()).hexdigest(),
                "size_bytes": sparse_stage.stat().st_size,
            },
        ],
    }
    original_link = upstream_producer.os.link

    def link_then_tamper(source: Path, destination: Path) -> None:
        original_link(source, destination)
        if destination == sparse_output:
            dense_output.write_bytes(b"drift\n")

    monkeypatch.setattr(upstream_producer.os, "link", link_then_tamper)
    with pytest.raises(upstream_producer.UpstreamProducerError) as raised:
        upstream_producer._publish_success_bundle(
            {"dense": dense_stage, "sparse": sparse_stage},
            {"dense": dense_output, "sparse": sparse_output},
            receipt,
            receipt_path,
        )
    assert raised.value.code == "publication_mismatch"
    assert not dense_output.exists() and not sparse_output.exists() and not receipt_path.exists()


def test_successful_process_wait_cleans_the_complete_process_group(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProcess:
        pid = 424242

        @staticmethod
        def wait(timeout: float | None = None) -> int:
            del timeout
            return 0

    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(upstream_producer.subprocess, "Popen", lambda *args, **kwargs: FakeProcess())
    monkeypatch.setattr(upstream_producer.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    result = upstream_producer._run_process(
        ("/does/not/matter",),
        cwd=tmp_path,
        environment={},
        timeout_seconds=1.0,
    )
    assert result == (0, False)
    assert killed == [(FakeProcess.pid, upstream_producer.signal.SIGKILL)]


def test_receipt_schema_is_valid_and_rejects_unknown_fields(tmp_path: Path) -> None:
    if importlib.util.find_spec("jsonschema") is None:
        pytest.skip("jsonschema is optional")
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import ValidationError

    command, receipt_path, _raw_output = _infercom_case(tmp_path)
    assert _run(command).returncode == 0
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    schema = json.loads(
        (ROOT / "artifacts" / "baselines" / "upstream_producer_execution_receipt.schema.json").read_text(
            encoding="utf-8"
        )
    )
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(payload)
    payload["unknown"] = True
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(payload)


def test_credential_environment_allowlist_and_command_are_rejected_before_execution(tmp_path: Path) -> None:
    command, receipt_path, raw_output = _infercom_case(tmp_path)
    allow_index = command.index("FIXTURE_ALLOWED")
    command[allow_index] = "DEEPSEEK_API_KEY"
    completed = _run(command)
    assert completed.returncode == 2
    assert "credential_environment_forbidden" in completed.stderr
    assert not receipt_path.exists() and not raw_output.exists()

    command, receipt_path, raw_output = _infercom_case(tmp_path / "second")
    command.extend(("--api-key", "s" + "k-hardcoded-secret-value"))
    completed = _run(command)
    assert completed.returncode == 2
    assert "credential_command_forbidden" in completed.stderr
    assert not receipt_path.exists() and not raw_output.exists()


@pytest.mark.parametrize(
    "control_name",
    (
        "PYTHONPATH",
        "PYTHONHOME",
        "LD_PRELOAD",
        "DYLD_INSERT_LIBRARIES",
        "BASH_ENV",
        "GIT_CONFIG_GLOBAL",
        "HTTPS_PROXY",
    ),
)
def test_execution_control_environment_allowlist_fails_before_process(tmp_path: Path, control_name: str) -> None:
    command, receipt_path, raw_output = _infercom_case(tmp_path)
    allow_index = command.index("FIXTURE_ALLOWED")
    command[allow_index] = control_name
    environment = _environment()
    environment[control_name] = "/tmp/untrusted-loader"
    completed = _run(command, environment=environment)
    assert completed.returncode == 2
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    validate_upstream_producer_receipt(receipt)
    assert receipt["error"]["code"] == "execution_control_environment_forbidden"
    assert receipt["process"]["exit_code"] is None
    assert not raw_output.exists()


def test_lowercase_proxy_environment_name_is_not_a_valid_allowlist_key(tmp_path: Path) -> None:
    command, receipt_path, raw_output = _infercom_case(tmp_path)
    allow_index = command.index("FIXTURE_ALLOWED")
    command[allow_index] = "https_proxy"
    environment = _environment()
    environment["https_proxy"] = "http://proxy.invalid"
    completed = _run(command, environment=environment)
    assert completed.returncode == 2
    assert "invalid_environment_allowlist" in completed.stderr
    assert not receipt_path.exists() and not raw_output.exists()


@pytest.mark.parametrize("alias_kind", ("same_value", "sk_value", "bearer_value", "credentialed_url"))
def test_allowed_environment_value_cannot_alias_or_contain_a_credential(tmp_path: Path, alias_kind: str) -> None:
    command, receipt_path, raw_output = _infercom_case(tmp_path)
    allow_index = command.index("FIXTURE_ALLOWED")
    command[allow_index] = "RENAMED_ALLOWED"
    environment = _environment()
    values = {
        "same_value": environment["DEEPSEEK_API_KEY"],
        "sk_value": "s" + "k-renamed-credential-value",
        "bearer_value": "Bearer " + "renamed-credential-value",
        "credentialed_url": "https://account:" + "password@example.invalid/resource",
    }
    environment["RENAMED_ALLOWED"] = values[alias_kind]
    completed = _run(command, environment=environment)
    assert completed.returncode == 2
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    validate_upstream_producer_receipt(receipt)
    assert receipt["error"]["code"] == "credential_environment_value_forbidden"
    assert receipt["process"]["exit_code"] is None
    serialized = receipt_path.read_text(encoding="utf-8")
    assert values[alias_kind] not in serialized + completed.stdout + completed.stderr
    assert not raw_output.exists()
