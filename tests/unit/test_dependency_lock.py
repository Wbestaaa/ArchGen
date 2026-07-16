from __future__ import annotations

import hashlib
import json
import shutil
import tomllib
from importlib import metadata
from pathlib import Path

import pytest
import yaml

from archgen.artifacts import environment_manifest
from archgen.dependency_lock import (
    DependencyLockError,
    load_dependency_lock_manifest,
    parse_resolved_requirements,
    verify_dependency_lock,
)

ROOT = Path(__file__).resolve().parents[2]
DECLARATIONS = ("environment.yml", "pyproject.toml", "requirements-dev.txt", "requirements.txt")


def _copy_lock_package(destination: Path) -> None:
    for relative in ("dependency-lock.json", "requirements.lock", *DECLARATIONS):
        shutil.copy2(ROOT / relative, destination / relative)


def _locked_version_reader(project_root: Path):  # type: ignore[no-untyped-def]
    locked = parse_resolved_requirements(project_root / "requirements.lock")
    return lambda name: locked[name].version


def test_repository_default_dependency_profiles_match_audited_environment() -> None:
    assert verify_dependency_lock(ROOT) == []
    assert verify_dependency_lock(ROOT, profiles=("runtime",)) == []


def test_environment_manifest_seals_the_experiment_dependency_lock() -> None:
    environment = environment_manifest(ROOT)
    lock = environment["dependency_lock"]
    manifest = load_dependency_lock_manifest(ROOT)
    assert lock == {
        "manifest_path": "dependency-lock.json",
        "manifest_sha256": hashlib.sha256((ROOT / "dependency-lock.json").read_bytes()).hexdigest(),
        "resolved_lock_path": "requirements.lock",
        "resolved_lock_sha256": manifest.lock_sha256,
        "profiles": ["models", "runtime"],
        "target": dict(manifest.target),
        "verified": True,
        "errors": [],
    }


def test_manifest_and_installable_lock_cover_the_same_packages() -> None:
    manifest = load_dependency_lock_manifest(ROOT)
    locked = parse_resolved_requirements(manifest.lock_path)
    assigned = {package for profile in manifest.profiles.values() for package in profile.packages}
    assert set(locked) == assigned
    assert manifest.source_environment["include_system_site_packages"] is True
    assert manifest.build_environment.isolation == "pep517-build-isolation"
    assert manifest.build_environment.setuptools_version == "83.0.0"
    assert manifest.build_environment.runtime_setuptools_version == "68.1.2"
    assert "packaging" in manifest.profiles["runtime"].roots
    assert "packaging" in manifest.profiles["runtime"].packages
    assert "reporting" not in manifest.default_profiles
    assert "matplotlib" in manifest.profiles["reporting"].packages


def test_environment_consumes_lock_and_build_backend_is_exactly_pinned() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["build-system"]["requires"] == ["setuptools==83.0.0"]
    environment = yaml.safe_load((ROOT / "environment.yml").read_text(encoding="utf-8"))
    pip_requirements = next(
        item["pip"] for item in environment["dependencies"] if isinstance(item, dict) and "pip" in item
    )
    assert pip_requirements == ["-r requirements.lock", "-e .[models,evaluation,dev]"]


@pytest.mark.parametrize(
    "content",
    (
        "numpy>=1.26\n",
        "NumPy==1.26.4\n",
        "numpy==1.26.4\nnumpy==1.26.4\n",
        "-r requirements.txt\n",
        "numpy[testing]==1.26.4\n",
    ),
)
def test_resolved_lock_rejects_non_exact_noncanonical_or_duplicate_lines(tmp_path: Path, content: str) -> None:
    path = tmp_path / "bad.lock"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(DependencyLockError):
        parse_resolved_requirements(path)


def test_lock_and_declaration_drift_are_reported(tmp_path: Path) -> None:
    _copy_lock_package(tmp_path)
    (tmp_path / "requirements.lock").write_text(
        (tmp_path / "requirements.lock").read_text(encoding="utf-8") + "# changed\n",
        encoding="utf-8",
    )
    (tmp_path / "requirements.txt").write_text("networkx>=3\n", encoding="utf-8")
    errors = verify_dependency_lock(
        tmp_path,
        version_reader=_locked_version_reader(tmp_path),
        requirements_reader=lambda _name: (),
        target=load_dependency_lock_manifest(tmp_path).target,
    )
    assert any("lock checksum mismatch" in error for error in errors)
    assert any("dependency declaration drift: requirements.txt" in error for error in errors)


def test_missing_version_and_transitive_closure_violations_are_all_reported(tmp_path: Path) -> None:
    _copy_lock_package(tmp_path)
    manifest = load_dependency_lock_manifest(tmp_path)
    locked = parse_resolved_requirements(manifest.lock_path)

    def versions(name: str) -> str:
        if name == "numpy":
            raise metadata.PackageNotFoundError(name)
        if name == "openai":
            return "0.0.1"
        return locked[name].version

    def requirements(name: str) -> tuple[str, ...]:
        if name == "networkx":
            return ("unlocked-child>=1",)
        return ()

    errors = verify_dependency_lock(
        tmp_path,
        profiles=("runtime",),
        version_reader=versions,
        requirements_reader=requirements,
        target=manifest.target,
    )
    assert "locked distribution is not installed: numpy==1.26.4" in errors
    assert "locked version mismatch: openai expected 2.24.0, observed 0.0.1" in errors
    assert "selected profile closure omits active dependency: networkx -> unlocked-child" in errors


def test_target_and_pyproject_root_drift_fail_closed(tmp_path: Path) -> None:
    _copy_lock_package(tmp_path)
    manifest_path = tmp_path / "dependency-lock.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["declarations"]["pyproject.toml"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")
    manifest = load_dependency_lock_manifest(tmp_path)
    observed_target = dict(manifest.target)
    observed_target["python_version"] = "9.9"
    errors = verify_dependency_lock(
        tmp_path,
        profiles=("runtime",),
        version_reader=_locked_version_reader(tmp_path),
        requirements_reader=lambda _name: (),
        target=observed_target,
    )
    assert any("dependency declaration drift: pyproject.toml" in error for error in errors)
    assert "lock target mismatch for python_version: expected 3.12, observed 9.9" in errors


def test_unknown_and_repeated_profiles_are_rejected_as_verification_errors(tmp_path: Path) -> None:
    _copy_lock_package(tmp_path)
    manifest = load_dependency_lock_manifest(tmp_path)
    common = {
        "version_reader": _locked_version_reader(tmp_path),
        "requirements_reader": lambda _name: (),
        "target": manifest.target,
    }
    assert verify_dependency_lock(tmp_path, profiles=("unknown",), **common) == [
        "unknown dependency profiles: ['unknown']"
    ]
    assert verify_dependency_lock(tmp_path, profiles=("runtime", "runtime"), **common) == [
        "dependency profiles must not be repeated"
    ]
