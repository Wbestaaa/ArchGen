from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT / "scripts" / "reacc_upstream_producer_adapter.py"
TEMPLATE = ROOT / "environments" / "reacc-producer" / "environment-lock.template.json"


def _adapter_module() -> ModuleType:
    name = "_archgen_test_reacc_upstream_producer_adapter"
    spec = importlib.util.spec_from_file_location(name, ADAPTER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _reviewed_payload() -> dict[str, Any]:
    payload = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    payload["status"] = "reviewed"
    payload["adapter"]["source_sha256"] = hashlib.sha256(ADAPTER.read_bytes()).hexdigest()
    payload["python"]["version"] = platform.python_version()
    versions = {
        "faiss": "1.7.4",
        "numpy": "1.26.4",
        "torch": "2.0.1",
        "transformers": "4.25.1",
        "tree_sitter": "0.20.1",
    }
    for row in payload["packages"]:
        if row["module"] in versions:
            row["version"] = versions[row["module"]]
    payload["parser"]["library_sha256"] = "a" * 64
    payload["parser"]["python_grammar_revision"] = "fixture-reviewed-revision"
    payload["dense"]["backend_version"] = "faiss-gpu-1.7.4+indexflatip-idmap-max8"
    return payload


def _load_payload(module: ModuleType, tmp_path: Path, payload: Any) -> Any:  # noqa: ANN401
    path = tmp_path / "environment-lock.json"
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return module._load_environment_lock(path, digest)  # noqa: SLF001


def test_unreviewed_reacc_environment_template_fails_before_runtime_checks(tmp_path: Path) -> None:
    payload = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    assert payload["status"] == "unreviewed"
    assert payload["adapter"]["source_sha256"] == hashlib.sha256(ADAPTER.read_bytes()).hexdigest()
    assert payload["python"]["version"] is None
    assert payload["parser"]["library_sha256"] is None
    assert payload["dense"]["backend_version"] is None
    assert payload["sparse"]["backend_version"] == (
        "beir-1.0.1+elasticsearch-client-7.9.1+elasticsearch-server-7.9.1"
    )
    assert any(row["version"] is None for row in payload["packages"])

    template_sha = hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()
    missing = tmp_path / "deliberately-missing"
    completed = subprocess.run(
        [
            sys.executable,
            str(ADAPTER),
            "preflight",
            "--checkout",
            str(missing / "checkout"),
            "--environment-lock",
            str(TEMPLATE),
            "--environment-lock-sha256",
            template_sha,
            "--model-checkpoint",
            str(missing / "model"),
            "--parser-library",
            str(missing / "parser.so"),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 2
    assert completed.stdout == ""
    assert json.loads(completed.stderr) == {
        "error_code": "environment_unreviewed",
        "status": "invalid",
    }


def test_pinned_reacc_checkout_matches_every_locked_source_hash() -> None:
    checkout = ROOT / "utils" / "ReACC-official"
    if not checkout.is_dir():
        pytest.skip("pinned ReACC checkout is not materialized")
    module = _adapter_module()
    expected = module._REQUIRED_OFFICIAL_FILES  # noqa: SLF001
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    assert template["official_source"]["files"] == expected
    assert expected["parser/utils.py"] == (
        "c1bc7f54a3eb12da89089c55238c3128dabdb9a1dba574ab32b7ab7f3cc3c580"
    )
    for relative, digest in expected.items():
        assert hashlib.sha256((checkout / relative).read_bytes()).hexdigest() == digest


def test_reviewed_environment_identity_is_internally_bound(tmp_path: Path) -> None:
    module = _adapter_module()
    lock = _load_payload(module, tmp_path, _reviewed_payload())
    assert lock.identity.model_revision == module.MODEL_REVISION
    assert lock.identity.model_checksum_sha256 == module.MODEL_WEIGHT_SHA256
    assert lock.identity.dense_backend_version == "faiss-gpu-1.7.4+indexflatip-idmap-max8"
    assert lock.identity.sparse_backend_version == module.SPARSE_BACKEND_VERSION


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    (
        (("model", "revision", "0" * 40), "model_mismatch"),
        (("model", "weight_sha256", "0" * 64), "model_mismatch"),
        (("model", "tree_sha256", "0" * 64), "model_mismatch"),
        (("package_distribution", "faiss", "faiss"), "environment_lock_invalid"),
        (("package_version", "beir", "1.0.2"), "environment_lock_invalid"),
        (("dense", "backend_version", "arbitrary"), "dense_protocol_mismatch"),
        (("sparse", "backend_version", "arbitrary"), "sparse_protocol_mismatch"),
    ),
)
def test_reviewed_environment_rejects_unbound_identity(
    tmp_path: Path,
    mutation: tuple[str, str, str],
    expected_code: str,
) -> None:
    module = _adapter_module()
    payload = copy.deepcopy(_reviewed_payload())
    section, field, value = mutation
    if section == "package_distribution":
        row = next(row for row in payload["packages"] if row["module"] == field)
        row["distribution"] = value
    elif section == "package_version":
        row = next(row for row in payload["packages"] if row["module"] == field)
        row["version"] = value
    else:
        payload[section][field] = value
    with pytest.raises(module.ProducerError) as raised:
        _load_payload(module, tmp_path, payload)
    assert raised.value.code == expected_code
