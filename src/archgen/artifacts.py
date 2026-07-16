"""Immutable run directories, artifact provenance, and resumable request ledger."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, cast


def canonical_json(value: Any) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json", by_alias=True)
    elif is_dataclass(value):
        value = asdict(cast(Any, value))
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def fingerprint(*parts: Any) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(canonical_json(part).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(root: Path) -> str | None:
    """Hash a source tree by canonical relative path and file bytes."""

    if root.is_symlink() or not root.is_dir():
        return None
    excluded_directories = {".git", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
    files = tuple(
        sorted(
            (
                path
                for path in root.rglob("*")
                if path.is_file()
                and not path.is_symlink()
                and not excluded_directories.intersection(path.relative_to(root).parts)
                and path.suffix != ".pyc"
            ),
            key=lambda path: path.relative_to(root).as_posix(),
        )
    )
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def is_regular_tree(root: Path) -> bool:
    """Return true only for a directory tree made of real files/directories."""

    if root.is_symlink() or not root.is_dir():
        return False
    try:
        return all(
            not path.is_symlink() and (path.is_file() or path.is_dir())
            for path in root.rglob("*")
        )
    except OSError:
        return False


def sha256_resolved_tree(root: Path, *, containment_root: Path) -> str | None:
    """Hash logical paths and resolved bytes for a contained symlink snapshot.

    Hugging Face snapshots intentionally symlink files into a sibling ``blobs``
    directory.  This variant permits only those contained regular-file links;
    directory links, escaping links, and special entries fail closed.
    """

    if root.is_symlink() or not root.is_dir():
        return None
    container = containment_root.resolve()
    digest = hashlib.sha256()
    try:
        entries = tuple(sorted(root.rglob("*"), key=lambda path: path.relative_to(root).as_posix()))
        for path in entries:
            relative = path.relative_to(root).as_posix()
            if path.is_dir() and not path.is_symlink():
                continue
            resolved = path.resolve(strict=True)
            if container != resolved and container not in resolved.parents:
                return None
            if not resolved.is_file() or resolved.is_symlink():
                return None
            relative_bytes = relative.encode("utf-8")
            digest.update(len(relative_bytes).to_bytes(8, "big"))
            digest.update(relative_bytes)
            with resolved.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _publish_bytes_exclusive(target: Path, payload: bytes) -> None:
    """Atomically publish bytes without ever replacing an existing artifact."""

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        # A hard link is an atomic, no-clobber publication on the same
        # filesystem.  Unlike os.replace(), concurrent writers cannot silently
        # overwrite a successfully published artifact.
        os.link(temporary, target)
    except FileExistsError as error:
        raise ImmutableArtifactError(target) from error
    finally:
        temporary.unlink(missing_ok=True)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def reject_secret_fields(value: Any, *, path: str = "artifact") -> None:
    """Reject secret-bearing field names without inspecting secret values."""

    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key)
            lowered = key.lower().replace("-", "_")
            secret_key = ("api_key" in lowered and not lowered.endswith(("_env", "_present"))) or lowered in {
                "authorization",
                "password",
                "secret",
                "token",
                "access_token",
            }
            if secret_key:
                raise ValueError(f"secret-bearing field is forbidden: {path}.{key}")
            reject_secret_fields(item, path=f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            reject_secret_fields(item, path=f"{path}[{index}]")


class ImmutableArtifactError(FileExistsError):
    pass


class ArtifactStore:
    """Write-once JSON/text artifacts with sidecar provenance."""

    def __init__(self, root: Path, *, provenance: Mapping[str, Any]) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.provenance = dict(provenance)

    def _target(self, relative_path: str | Path) -> Path:
        target = (self.root / relative_path).resolve()
        if self.root.resolve() not in target.parents:
            raise ValueError(f"artifact path escapes root: {relative_path}")
        return target

    def write_json(
        self, relative_path: str | Path, value: Any, *, extra_provenance: Mapping[str, Any] | None = None
    ) -> Path:
        reject_secret_fields(value)
        payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n"
        return self.write_text(relative_path, payload, extra_provenance=extra_provenance)

    def write_text(
        self,
        relative_path: str | Path,
        value: str,
        *,
        extra_provenance: Mapping[str, Any] | None = None,
    ) -> Path:
        target = self._target(relative_path)
        payload = value.encode("utf-8")
        expected_sha256 = hashlib.sha256(payload).hexdigest()
        if target.exists():
            if target.is_symlink() or not target.is_file() or target.read_bytes() != payload:
                raise ImmutableArtifactError(target)
        else:
            try:
                _publish_bytes_exclusive(target, payload)
            except ImmutableArtifactError:
                if target.is_symlink() or not target.is_file() or target.read_bytes() != payload:
                    raise
        provenance = {
            **self.provenance,
            **dict(extra_provenance or {}),
            "artifact": target.relative_to(self.root).as_posix(),
            "sha256": expected_sha256,
            "created_at": utc_now(),
        }
        sidecar = target.with_suffix(target.suffix + ".provenance.json")
        if sidecar.exists():
            self._validate_sidecar(sidecar, target, extra_provenance)
        else:
            try:
                _publish_bytes_exclusive(
                    sidecar,
                    (json.dumps(provenance, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
                        "utf-8"
                    ),
                )
            except ImmutableArtifactError:
                self._validate_sidecar(sidecar, target, extra_provenance)
        return target

    def _validate_sidecar(
        self,
        sidecar: Path,
        target: Path,
        extra_provenance: Mapping[str, Any] | None,
    ) -> None:
        """Validate an existing sidecar before accepting an idempotent repair."""

        if sidecar.is_symlink() or not sidecar.is_file():
            raise ImmutableArtifactError(sidecar)
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ImmutableArtifactError(sidecar) from error
        required = {
            **self.provenance,
            **dict(extra_provenance or {}),
            "artifact": target.relative_to(self.root).as_posix(),
            "sha256": sha256_file(target),
        }
        if not isinstance(payload, Mapping) or any(payload.get(key) != value for key, value in required.items()):
            raise ImmutableArtifactError(sidecar)

    def seal_existing(
        self,
        relative_path: str | Path,
        *,
        extra_provenance: Mapping[str, Any] | None = None,
    ) -> Path:
        """Add immutable provenance to an append-only artifact after completion."""

        target = self._target(relative_path)
        if not target.is_file():
            raise FileNotFoundError(target)
        sidecar = target.with_suffix(target.suffix + ".provenance.json")
        raw = target.read_bytes()
        provenance = {
            **self.provenance,
            **dict(extra_provenance or {}),
            "artifact": target.relative_to(self.root).as_posix(),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "created_at": utc_now(),
            "sealed": True,
        }
        if sidecar.exists():
            self._validate_sidecar(sidecar, target, extra_provenance)
        else:
            try:
                _publish_bytes_exclusive(
                    sidecar,
                    (json.dumps(provenance, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
                        "utf-8"
                    ),
                )
            except ImmutableArtifactError:
                self._validate_sidecar(sidecar, target, extra_provenance)
        return target

    def validate_existing(
        self,
        relative_path: str | Path,
        *,
        extra_provenance: Mapping[str, Any] | None = None,
    ) -> Path:
        """Verify an already published artifact and its immutable sidecar."""

        target = self._target(relative_path)
        if target.is_symlink() or not target.is_file():
            raise ImmutableArtifactError(target)
        sidecar = target.with_suffix(target.suffix + ".provenance.json")
        self._validate_sidecar(sidecar, target, extra_provenance)
        return target


class RequestLedger:
    """Append-only request ledger used to avoid duplicate paid calls on resume."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._successful: dict[str, dict[str, Any]] = {}
        self._latest: dict[str, dict[str, Any]] = {}
        self._records: list[dict[str, Any]] = []
        if self.path.exists():
            raw = self.path.read_text(encoding="utf-8")
            lines = raw.splitlines(keepends=True)
            for index, line in enumerate(lines):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    if index == len(lines) - 1 and not line.endswith(("\n", "\r")):
                        break
                    raise
                request_fingerprint = str(record.get("request_fingerprint", ""))
                if not request_fingerprint:
                    continue
                self._records.append(record)
                self._latest[request_fingerprint] = record
                if record.get("status") == "success":
                    self._successful[request_fingerprint] = record

    def successful(self, request_fingerprint: str) -> Mapping[str, Any] | None:
        return self._successful.get(request_fingerprint)

    def unresolved(self, request_fingerprint: str) -> bool:
        """Return true when a persisted request may have reached a provider.

        A ``started`` record is written and fsynced immediately before a real
        request.  If no later success/failure record exists, resume fails closed
        instead of risking a duplicate paid call.
        """

        latest = self._latest.get(request_fingerprint)
        return latest is not None and latest.get("status") == "started"

    def committed_cost_usd(self) -> float:
        """Reconstruct conservative per-attempt spend from the ledger."""

        attempts: dict[tuple[str, int], float] = {}
        for record in self._records:
            request_fingerprint = str(record.get("request_fingerprint", ""))
            attempt = int(record.get("attempt", record.get("attempts", 0)) or 0)
            key = (request_fingerprint, attempt)
            if record.get("status") == "started":
                attempts[key] = float(record.get("reserved_cost_usd", 0.0) or 0.0)
            elif record.get("status") == "success":
                attempts[key] = float(record.get("estimated_cost_usd", 0.0) or 0.0)
        return sum(attempts.values())

    def append(self, record: Mapping[str, Any]) -> None:
        safe = dict(record)
        reject_secret_fields(safe, path="ledger")
        safe.setdefault("timestamp", utc_now())
        line = json.dumps(safe, ensure_ascii=False, sort_keys=True, default=str)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            if safe.get("status") == "success":
                self._successful[str(safe["request_fingerprint"])] = safe
            request_fingerprint = str(safe.get("request_fingerprint", ""))
            if request_fingerprint:
                self._records.append(safe)
                self._latest[request_fingerprint] = safe


def create_run_root(base: Path, *, run_id: str | None = None, resume: bool = False) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    if resume:
        if not run_id:
            raise ValueError("--resume requires --run-id")
        matches = sorted(base.glob(f"*-{run_id}"))
        if len(matches) != 1:
            raise FileNotFoundError(f"expected one run matching *-{run_id}, found {len(matches)}")
        return matches[0]
    identifier = run_id or uuid.uuid4().hex[:12]
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    root = base / f"{timestamp}-{identifier}"
    root.mkdir(parents=False, exist_ok=False)
    return root


def environment_manifest(project_root: Path) -> dict[str, Any]:
    commit = "unknown"
    dirty = None
    branch = "unknown"
    status_short: list[str] = []
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=project_root, check=True, capture_output=True, text=True
        ).stdout.strip()
        branch = (
            subprocess.run(
                ["git", "branch", "--show-current"],
                cwd=project_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            or "detached"
        )
        status_output = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        status_short = status_output.splitlines()
        dirty = bool(status_short)
    except (OSError, subprocess.CalledProcessError):
        pass
    distributions = (
        "networkx",
        "numpy",
        "pydantic",
        "PyYAML",
        "torch",
        "transformers",
        "openai",
        "tree-sitter",
        "tree-sitter-python",
        "tree-sitter-java",
        "fuzzywuzzy",
        "python-Levenshtein",
        "rank-bm25",
        "tiktoken",
    )
    versions: dict[str, str] = {}
    for distribution in distributions:
        try:
            versions[distribution] = version(distribution)
        except PackageNotFoundError:
            versions[distribution] = "not-installed"
    hardware: dict[str, Any] = {
        "cpu_count": os.cpu_count(),
        "processor": platform.processor(),
    }
    if hasattr(os, "sysconf"):
        try:
            hardware["memory_bytes"] = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
        except (OSError, ValueError):
            hardware["memory_bytes"] = None
    try:
        import torch

        hardware["cuda_available"] = bool(torch.cuda.is_available())
        hardware["cuda_version"] = torch.version.cuda
        hardware["gpu_names"] = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    except ImportError:
        hardware["cuda_available"] = False
        hardware["cuda_version"] = None
        hardware["gpu_names"] = []
    java_version = "not-installed"
    try:
        java = subprocess.run(
            ["java", "-version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        version_lines = (java.stderr or java.stdout).splitlines()
        if java.returncode == 0 and version_lines:
            java_version = version_lines[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    dependency_lock: dict[str, Any] = {
        "manifest_path": "dependency-lock.json",
        "manifest_sha256": None,
        "resolved_lock_path": "requirements.lock",
        "resolved_lock_sha256": None,
        "profiles": ["models", "runtime"],
        "target": None,
        "verified": False,
        "errors": ["dependency lock is unavailable"],
    }
    try:
        # Imported lazily so the low-level artifact module remains usable for
        # dependency-lock diagnostics themselves.
        from .dependency_lock import load_dependency_lock_manifest, verify_dependency_lock

        lock_manifest_path = project_root / "dependency-lock.json"
        lock_manifest = load_dependency_lock_manifest(project_root)
        lock_errors = verify_dependency_lock(project_root, profiles=("models", "runtime"))
        dependency_lock = {
            "manifest_path": lock_manifest_path.relative_to(project_root).as_posix(),
            "manifest_sha256": sha256_file(lock_manifest_path),
            "resolved_lock_path": lock_manifest.lock_path.relative_to(project_root).as_posix(),
            "resolved_lock_sha256": sha256_file(lock_manifest.lock_path),
            "profiles": ["models", "runtime"],
            "target": dict(lock_manifest.target),
            "verified": not lock_errors,
            "errors": lock_errors,
        }
    except (OSError, ValueError) as error:
        dependency_lock["errors"] = [f"{type(error).__name__}: dependency lock could not be verified"]
    return {
        "created_at": utc_now(),
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": dirty,
        "git_status_short": status_short,
        "python": sys.version,
        "java": java_version,
        "platform": platform.platform(),
        "hardware": hardware,
        "dependencies": versions,
        "dependency_lock": dependency_lock,
    }


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]], *, overwrite: bool = False) -> None:
    if path.exists() and not overwrite:
        raise ImmutableArtifactError(path)
    payload = "".join(
        json.dumps(dict(row), ensure_ascii=False, sort_keys=True, default=str) + "\n" for row in rows
    ).encode("utf-8")
    if overwrite:
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        path.parent.mkdir(parents=True, exist_ok=True)
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    else:
        _publish_bytes_exclusive(path, payload)
