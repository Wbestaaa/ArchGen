from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def _module():
    script = Path(__file__).resolve().parents[2] / "scripts" / "preflight_dependency_lock.py"
    spec = importlib.util.spec_from_file_location("preflight_dependency_lock", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(root: Path) -> dict[str, object]:
    module = _module()
    requirements = root / "requirements.lock"
    declaration = root / "requirements.txt"
    requirements.write_text("example==1.0\n", encoding="utf-8")
    declaration.write_text("example==1.0\n", encoding="utf-8")
    return {
        "schema_version": 1,
        "lock": {"path": requirements.name, "sha256": _sha(requirements)},
        "declarations": {declaration.name: _sha(declaration)},
        "target": {
            "implementation": module.sys.implementation.name,
            "python_version": f"{module.sys.version_info.major}.{module.sys.version_info.minor}",
            "platform_system": module.platform.system(),
            "platform_machine": module.platform.machine(),
        },
    }


def test_preflight_accepts_matching_files_and_target(tmp_path: Path) -> None:
    module = _module()
    manifest = _fixture(tmp_path)
    (tmp_path / "dependency-lock.json").write_text(json.dumps(manifest), encoding="utf-8")
    module.validate(tmp_path)


def test_preflight_rejects_changed_lock_before_install(tmp_path: Path) -> None:
    module = _module()
    manifest = _fixture(tmp_path)
    (tmp_path / "dependency-lock.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "requirements.lock").write_text("changed==2.0\n", encoding="utf-8")
    with pytest.raises(module.PreflightError, match="sha256 mismatch"):
        module.validate(tmp_path)


def test_preflight_rejects_path_escape(tmp_path: Path) -> None:
    module = _module()
    manifest = _fixture(tmp_path)
    manifest["lock"] = {"path": "../outside.lock", "sha256": "0" * 64}
    (tmp_path / "dependency-lock.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(module.PreflightError, match="project-relative"):
        module.validate(tmp_path)


def test_preflight_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    module = _module()
    (tmp_path / "dependency-lock.json").write_text(
        '{"schema_version":1,"schema_version":1}',
        encoding="utf-8",
    )
    with pytest.raises(module.PreflightError, match="duplicate JSON key"):
        module.validate(tmp_path)
