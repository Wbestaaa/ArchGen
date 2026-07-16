from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from archgen.artifacts import ArtifactStore, ImmutableArtifactError

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = (
    ROOT / "scripts" / "stage_archgen_scopes.py",
    ROOT / "scripts" / "stage_infercom_drafts.py",
)


def _module(script: Path) -> ModuleType:
    specification = importlib.util.spec_from_file_location(f"test_{script.stem}", script)
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _store(root: Path) -> ArtifactStore:
    return ArtifactStore(
        root,
        provenance={
            "config_fingerprint": "config-fingerprint",
            "run_id": "fixture-run",
            "schema_version": "fixture-stage.v1",
        },
    )


def _environment(created_at: str = "2026-07-16T00:00:00Z") -> dict[str, Any]:
    return {
        "created_at": created_at,
        "git_commit": "fixture-commit",
        "git_branch": "fixture",
        "git_dirty": False,
        "git_status_short": [],
        "python": "fixture-python",
        "java": "fixture-java",
        "platform": "fixture-platform",
        "hardware": {},
        "dependencies": {},
    }


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_stage_manifest_resume_preserves_first_receipt_after_crash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    script: Path,
) -> None:
    module = _module(script)
    store = _store(tmp_path / "run")
    immutable = {"schema_version": "fixture-stage.v1", "status": "requests_complete"}
    first_environment = _environment()
    monkeypatch.setattr(module, "environment_manifest", lambda _root: first_environment)

    first = module._load_or_write_stage_manifest(store, immutable)
    first_bytes = (store.root / "stage_manifest.json").read_bytes()
    assert not (store.root / "stage_complete.json").exists()

    def fail_if_recomputed(_root: Path) -> dict[str, Any]:
        raise AssertionError("resume must not recapture the environment")

    monkeypatch.setattr(module, "environment_manifest", fail_if_recomputed)
    restored = module._load_or_write_stage_manifest(store, immutable)

    assert restored == first
    assert restored["environment"]["created_at"] == first_environment["created_at"]
    assert (store.root / "stage_manifest.json").read_bytes() == first_bytes


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_stage_manifest_resume_rejects_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    script: Path,
) -> None:
    module = _module(script)
    immutable = {"schema_version": "fixture-stage.v1", "status": "requests_complete"}
    monkeypatch.setattr(module, "environment_manifest", lambda _root: _environment())

    byte_tampered_store = _store(tmp_path / "byte-tampered")
    module._load_or_write_stage_manifest(byte_tampered_store, immutable)
    manifest = byte_tampered_store.root / "stage_manifest.json"
    manifest.write_text(manifest.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ImmutableArtifactError):
        module._load_or_write_stage_manifest(byte_tampered_store, immutable)

    invariant_tampered_store = _store(tmp_path / "invariant-tampered")
    invariant_tampered_store.write_json(
        "stage_manifest.json",
        {
            "schema_version": immutable["schema_version"],
            "status": "tampered",
            "environment": _environment(),
        },
    )
    with pytest.raises(ValueError, match="does not match reconstructed inputs"):
        module._load_or_write_stage_manifest(invariant_tampered_store, immutable)
