"""Auditable verification for ArchGen's resolved Python dependency lock.

The lock intentionally records an environment target and named profiles.  This
keeps platform-specific model wheels explicit while allowing the optional
reporting stack to be verified independently from the experiment runner.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path, PurePosixPath
from typing import Any

from packaging.markers import default_environment
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version


class DependencyLockError(ValueError):
    """The dependency lock is malformed or cannot be safely inspected."""


@dataclass(frozen=True)
class LockedRequirement:
    """One exact requirement from the installable lock file."""

    name: str
    version: str
    requirement: Requirement


@dataclass(frozen=True)
class LockProfile:
    """Roots and their complete resolved dependency closure."""

    roots: tuple[str, ...]
    packages: tuple[str, ...]


@dataclass(frozen=True)
class BuildEnvironment:
    """PEP 517 build-isolation identity, separate from runtime packages."""

    isolation: str
    setuptools_version: str
    runtime_setuptools_version: str


@dataclass(frozen=True)
class DependencyLockManifest:
    """Strictly parsed audit manifest for ``requirements.lock``."""

    project_root: Path
    lock_path: Path
    lock_sha256: str
    target: Mapping[str, str]
    source_environment: Mapping[str, object]
    build_environment: BuildEnvironment
    declarations: Mapping[str, str]
    default_profiles: tuple[str, ...]
    profiles: Mapping[str, LockProfile]


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            raise DependencyLockError(f"duplicate JSON key: {key}")
        output[key] = value
    return output


def _exact_keys(value: Mapping[str, object], expected: set[str], *, label: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise DependencyLockError(f"{label} fields differ (missing={missing}, extra={extra})")


def _mapping(value: object, *, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise DependencyLockError(f"{label} must be an object with string keys")
    return value


def _string(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise DependencyLockError(f"{label} must be a non-empty string")
    return value


def _digest(value: object, *, label: str) -> str:
    digest = _string(value, label=label)
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise DependencyLockError(f"{label} must be a lowercase SHA-256 digest")
    return digest


def _safe_file(project_root: Path, relative: object, *, label: str) -> Path:
    raw = _string(relative, label=label)
    pure = PurePosixPath(raw)
    if pure.is_absolute() or not pure.parts or ".." in pure.parts or "." in pure.parts:
        raise DependencyLockError(f"{label} must be a normalized project-relative path")
    path = project_root.joinpath(*pure.parts)
    if path.is_symlink() or not path.is_file():
        raise DependencyLockError(f"{label} must resolve to a regular non-symlink file")
    try:
        path.resolve().relative_to(project_root.resolve())
    except ValueError as error:
        raise DependencyLockError(f"{label} escapes the project root") from error
    return path


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 for a regular file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_name_list(value: object, *, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or not all(isinstance(item, str) and item for item in value):
        raise DependencyLockError(f"{label} must be a non-empty string array")
    names = tuple(canonicalize_name(item) for item in value)
    if list(names) != sorted(set(names)):
        raise DependencyLockError(f"{label} must be canonical, unique, and sorted")
    return names


def load_dependency_lock_manifest(
    project_root: Path,
    manifest_path: str | Path = "dependency-lock.json",
) -> DependencyLockManifest:
    """Parse the lock manifest with strict schema and path validation."""

    root = project_root.resolve()
    path = Path(manifest_path)
    if path.is_absolute():
        try:
            path.resolve().relative_to(root)
        except ValueError as error:
            raise DependencyLockError("dependency lock manifest escapes the project root") from error
        if path.is_symlink() or not path.is_file():
            raise DependencyLockError("dependency lock manifest must be a regular non-symlink file")
    else:
        path = _safe_file(root, path.as_posix(), label="dependency lock manifest")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DependencyLockError("dependency lock manifest is not valid UTF-8 JSON") from error
    manifest = _mapping(raw, label="dependency lock manifest")
    _exact_keys(
        manifest,
        {
            "schema_version",
            "lock",
            "target",
            "source_environment",
            "build_environment",
            "declarations",
            "default_profiles",
            "profiles",
        },
        label="dependency lock manifest",
    )
    if manifest["schema_version"] != 1:
        raise DependencyLockError("unsupported dependency lock schema version")

    lock = _mapping(manifest["lock"], label="lock")
    _exact_keys(lock, {"path", "sha256"}, label="lock")
    lock_path = _safe_file(root, lock["path"], label="lock.path")
    lock_sha256 = _digest(lock["sha256"], label="lock.sha256")

    target = _mapping(manifest["target"], label="target")
    _exact_keys(
        target,
        {"implementation", "python_version", "platform_system", "platform_machine"},
        label="target",
    )
    parsed_target = {key: _string(value, label=f"target.{key}") for key, value in target.items()}

    source = _mapping(manifest["source_environment"], label="source_environment")
    _exact_keys(
        source,
        {"python_full_version", "pip_version", "include_system_site_packages"},
        label="source_environment",
    )
    if not isinstance(source["include_system_site_packages"], bool):
        raise DependencyLockError("source_environment.include_system_site_packages must be boolean")
    parsed_source: dict[str, object] = {
        "python_full_version": _string(source["python_full_version"], label="source_environment.python_full_version"),
        "pip_version": _string(source["pip_version"], label="source_environment.pip_version"),
        "include_system_site_packages": source["include_system_site_packages"],
    }

    build = _mapping(manifest["build_environment"], label="build_environment")
    _exact_keys(
        build,
        {"isolation", "setuptools_version", "runtime_setuptools_version"},
        label="build_environment",
    )
    isolation = _string(build["isolation"], label="build_environment.isolation")
    if isolation != "pep517-build-isolation":
        raise DependencyLockError("build_environment.isolation must be pep517-build-isolation")
    setuptools_version = _string(
        build["setuptools_version"], label="build_environment.setuptools_version"
    )
    runtime_setuptools_version = _string(
        build["runtime_setuptools_version"], label="build_environment.runtime_setuptools_version"
    )
    try:
        Version(setuptools_version)
        Version(runtime_setuptools_version)
    except InvalidVersion as error:
        raise DependencyLockError("build_environment setuptools versions must be valid") from error
    parsed_build = BuildEnvironment(
        isolation=isolation,
        setuptools_version=setuptools_version,
        runtime_setuptools_version=runtime_setuptools_version,
    )

    declarations = _mapping(manifest["declarations"], label="declarations")
    if not declarations:
        raise DependencyLockError("declarations cannot be empty")
    if list(declarations) != sorted(declarations):
        raise DependencyLockError("declaration paths must be sorted")
    parsed_declarations: dict[str, str] = {}
    for relative, expected_digest in declarations.items():
        declaration_path = _safe_file(root, relative, label=f"declarations.{relative}")
        normalized = declaration_path.relative_to(root).as_posix()
        if normalized != relative:
            raise DependencyLockError(f"declaration path is not normalized: {relative}")
        parsed_declarations[relative] = _digest(expected_digest, label=f"declarations.{relative}")

    profiles = _mapping(manifest["profiles"], label="profiles")
    if not profiles:
        raise DependencyLockError("profiles cannot be empty")
    parsed_profiles: dict[str, LockProfile] = {}
    for name, profile_value in profiles.items():
        if canonicalize_name(name) != name:
            raise DependencyLockError(f"profile name must be canonical: {name}")
        profile = _mapping(profile_value, label=f"profiles.{name}")
        _exact_keys(profile, {"roots", "packages"}, label=f"profiles.{name}")
        roots = _canonical_name_list(profile["roots"], label=f"profiles.{name}.roots")
        packages = _canonical_name_list(profile["packages"], label=f"profiles.{name}.packages")
        if not set(roots).issubset(packages):
            raise DependencyLockError(f"profile roots are absent from package closure: {name}")
        parsed_profiles[name] = LockProfile(roots=roots, packages=packages)

    defaults = _canonical_name_list(manifest["default_profiles"], label="default_profiles")
    unknown_defaults = sorted(set(defaults) - set(parsed_profiles))
    if unknown_defaults:
        raise DependencyLockError(f"default profiles are undefined: {unknown_defaults}")
    return DependencyLockManifest(
        project_root=root,
        lock_path=lock_path,
        lock_sha256=lock_sha256,
        target=parsed_target,
        source_environment=parsed_source,
        build_environment=parsed_build,
        declarations=parsed_declarations,
        default_profiles=defaults,
        profiles=parsed_profiles,
    )


def parse_resolved_requirements(path: Path) -> Mapping[str, LockedRequirement]:
    """Parse a requirements file containing only exact pins and markers."""

    output: dict[str, LockedRequirement] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        raise DependencyLockError("resolved requirements are not valid UTF-8 text") from error
    for line_number, line in enumerate(lines, start=1):
        raw = line.strip()
        if not raw or raw.startswith("#"):
            continue
        if raw.startswith(("-", "--")):
            raise DependencyLockError(f"lock line {line_number} contains an unsupported option/include")
        try:
            requirement = Requirement(raw)
        except InvalidRequirement as error:
            raise DependencyLockError(f"lock line {line_number} is not a valid requirement") from error
        if requirement.url is not None or requirement.extras:
            raise DependencyLockError(f"lock line {line_number} must not contain URLs or extras")
        specifiers = list(requirement.specifier)
        if len(specifiers) != 1 or specifiers[0].operator != "==" or "*" in specifiers[0].version:
            raise DependencyLockError(f"lock line {line_number} is not an exact version pin")
        name = canonicalize_name(requirement.name)
        if requirement.name != name:
            raise DependencyLockError(f"lock line {line_number} name is not canonical: {requirement.name}")
        if name in output:
            raise DependencyLockError(f"duplicate locked distribution: {name}")
        try:
            Version(specifiers[0].version)
        except InvalidVersion as error:
            raise DependencyLockError(f"lock line {line_number} has an invalid version") from error
        output[name] = LockedRequirement(name=name, version=specifiers[0].version, requirement=requirement)
    if not output:
        raise DependencyLockError("resolved requirements cannot be empty")
    if list(output) != sorted(output):
        raise DependencyLockError("resolved requirements must be sorted by canonical name")
    return output


def _declared_project_roots(project_root: Path) -> Mapping[str, tuple[str, ...]]:
    try:
        data = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
        project = data["project"]
        optional = project["optional-dependencies"]
        groups = {
            "runtime": project["dependencies"],
            "models": optional["models"],
            "dev": optional["dev"],
        }
    except (OSError, UnicodeError, tomllib.TOMLDecodeError, KeyError, TypeError) as error:
        raise DependencyLockError("pyproject dependency declarations are malformed") from error
    output: dict[str, tuple[str, ...]] = {}
    for profile, raw_requirements in groups.items():
        if not isinstance(raw_requirements, list) or not all(isinstance(item, str) for item in raw_requirements):
            raise DependencyLockError(f"pyproject dependency group is malformed: {profile}")
        try:
            names = tuple(sorted(canonicalize_name(Requirement(item).name) for item in raw_requirements))
        except InvalidRequirement as error:
            raise DependencyLockError(f"pyproject dependency group contains an invalid requirement: {profile}") from error
        if len(names) != len(set(names)):
            raise DependencyLockError(f"pyproject dependency group contains duplicates: {profile}")
        output[profile] = names
    return output


def _declared_build_setuptools_version(project_root: Path) -> str:
    try:
        data = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
        raw_requirements = data["build-system"]["requires"]
    except (OSError, UnicodeError, tomllib.TOMLDecodeError, KeyError, TypeError) as error:
        raise DependencyLockError("pyproject build-system declarations are malformed") from error
    if (
        not isinstance(raw_requirements, list)
        or len(raw_requirements) != 1
        or not isinstance(raw_requirements[0], str)
    ):
        raise DependencyLockError("pyproject build-system must contain one isolated setuptools pin")
    try:
        requirement = Requirement(raw_requirements[0])
    except (InvalidRequirement, TypeError) as error:
        raise DependencyLockError("pyproject build-system setuptools requirement is invalid") from error
    specifiers = list(requirement.specifier)
    if (
        canonicalize_name(requirement.name) != "setuptools"
        or requirement.url is not None
        or requirement.extras
        or requirement.marker is not None
        or len(specifiers) != 1
        or specifiers[0].operator != "=="
        or "*" in specifiers[0].version
    ):
        raise DependencyLockError("pyproject build-system must use one exact setuptools pin")
    return specifiers[0].version


def current_lock_target() -> Mapping[str, str]:
    """Return the target identity used for fail-closed environment checks."""

    return {
        "implementation": sys.implementation.name,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "platform_system": platform.system(),
        "platform_machine": platform.machine(),
    }


def _active(requirement: Requirement, marker_environment: Mapping[str, str]) -> bool:
    return requirement.marker is None or requirement.marker.evaluate(environment=dict(marker_environment))


def _installed_requirements(name: str) -> Sequence[str] | None:
    return metadata.distribution(name).requires


def verify_dependency_lock(
    project_root: Path,
    *,
    manifest_path: str | Path = "dependency-lock.json",
    profiles: Sequence[str] | None = None,
    version_reader: Callable[[str], str] = metadata.version,
    requirements_reader: Callable[[str], Sequence[str] | None] | None = None,
    target: Mapping[str, str] | None = None,
) -> list[str]:
    """Return every lock violation without mutating or resolving the environment."""

    manifest = load_dependency_lock_manifest(project_root, manifest_path)
    locked = parse_resolved_requirements(manifest.lock_path)
    errors: list[str] = []
    observed_lock_digest = sha256_file(manifest.lock_path)
    if observed_lock_digest != manifest.lock_sha256:
        errors.append(
            f"lock checksum mismatch: expected {manifest.lock_sha256}, observed {observed_lock_digest}"
    )
    for relative, expected in manifest.declarations.items():
        observed_digest = sha256_file(manifest.project_root / relative)
        if observed_digest != expected:
            errors.append(
                f"dependency declaration drift: {relative} expected {expected}, observed {observed_digest}"
            )

    observed_target = dict(current_lock_target() if target is None else target)
    for field, expected in manifest.target.items():
        observed_field = observed_target.get(field)
        if observed_field != expected:
            errors.append(f"lock target mismatch for {field}: expected {expected}, observed {observed_field}")

    selected = tuple(manifest.default_profiles if profiles is None else profiles)
    if not selected:
        errors.append("at least one dependency profile must be selected")
        return errors
    if len(selected) != len(set(selected)):
        errors.append("dependency profiles must not be repeated")
        return errors
    unknown = sorted(set(selected) - set(manifest.profiles))
    if unknown:
        errors.append(f"unknown dependency profiles: {unknown}")
        return errors

    declared_roots = _declared_project_roots(manifest.project_root)
    for profile, roots in declared_roots.items():
        if manifest.profiles.get(profile, LockProfile((), ())).roots != roots:
            errors.append(f"manifest roots differ from pyproject declarations for profile {profile}")

    declared_build_version = _declared_build_setuptools_version(manifest.project_root)
    if Version(declared_build_version) != Version(manifest.build_environment.setuptools_version):
        errors.append(
            "isolated build setuptools differs from manifest: "
            f"expected {manifest.build_environment.setuptools_version}, observed {declared_build_version}"
        )
    runtime_setuptools = locked.get("setuptools")
    if (
        runtime_setuptools is None
        or Version(runtime_setuptools.version) != Version(manifest.build_environment.runtime_setuptools_version)
    ):
        observed_runtime = None if runtime_setuptools is None else runtime_setuptools.version
        errors.append(
            "runtime setuptools differs from manifest: "
            f"expected {manifest.build_environment.runtime_setuptools_version}, observed {observed_runtime}"
        )

    assigned = {package for profile in manifest.profiles.values() for package in profile.packages}
    unassigned = sorted(set(locked) - assigned)
    absent_pins = sorted(assigned - set(locked))
    if unassigned:
        errors.append(f"locked packages are not assigned to a profile: {unassigned}")
    if absent_pins:
        errors.append(f"profile packages are absent from requirements.lock: {absent_pins}")

    marker_environment = {str(key): str(value) for key, value in default_environment().items()}
    marker_environment["extra"] = ""
    expected_packages: set[str] = set()
    for profile_name in selected:
        expected_packages.update(manifest.profiles[profile_name].packages)
    active_packages = {
        name for name in expected_packages if name in locked and _active(locked[name].requirement, marker_environment)
    }

    installed_versions: dict[str, str] = {}
    for name in sorted(active_packages):
        try:
            actual = version_reader(name)
        except metadata.PackageNotFoundError:
            errors.append(f"locked distribution is not installed: {name}=={locked[name].version}")
            continue
        try:
            matches = Version(actual) == Version(locked[name].version)
        except InvalidVersion:
            matches = False
        if not matches:
            errors.append(f"locked version mismatch: {name} expected {locked[name].version}, observed {actual}")
            continue
        installed_versions[name] = actual

    read_requirements: Callable[[str], Sequence[str] | None] = (
        _installed_requirements if requirements_reader is None else requirements_reader
    )
    for name in sorted(installed_versions):
        try:
            raw_dependencies = read_requirements(name) or ()
        except metadata.PackageNotFoundError:
            errors.append(f"installed distribution metadata disappeared during verification: {name}")
            continue
        for raw_dependency in raw_dependencies:
            try:
                dependency = Requirement(raw_dependency)
            except InvalidRequirement:
                errors.append(f"installed metadata contains an invalid requirement: {name}: {raw_dependency}")
                continue
            if not _active(dependency, marker_environment):
                continue
            dependency_name = canonicalize_name(dependency.name)
            if dependency_name not in active_packages:
                errors.append(f"selected profile closure omits active dependency: {name} -> {dependency_name}")
                continue
            actual_dependency_version = installed_versions.get(dependency_name)
            if actual_dependency_version is not None and dependency.specifier:
                try:
                    satisfied = dependency.specifier.contains(Version(actual_dependency_version), prereleases=True)
                except InvalidVersion:
                    satisfied = False
                if not satisfied:
                    errors.append(
                        "installed dependency violates package metadata: "
                        f"{name} requires {dependency}, observed {dependency_name}=={actual_dependency_version}"
                    )
    return errors


__all__ = [
    "BuildEnvironment",
    "DependencyLockError",
    "DependencyLockManifest",
    "LockProfile",
    "LockedRequirement",
    "current_lock_target",
    "load_dependency_lock_manifest",
    "parse_resolved_requirements",
    "sha256_file",
    "verify_dependency_lock",
]
