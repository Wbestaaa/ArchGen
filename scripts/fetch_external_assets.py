#!/usr/bin/env python3
"""Install or verify every pinned external source, model, and ENRE asset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archgen.artifacts import is_regular_tree, sha256_file, sha256_tree  # noqa: E402
from archgen.git_provenance import execution_affecting_ignored_paths  # noqa: E402

_SOURCE_NAMES = ("ReACC", "InferCom", "HCP-Coder", "ENRE-Python", "ENRE-Java")
_MODEL_NAMES = ("UniXcoder-local-checkpoint", "ReACC-local-retriever")
_CREDENTIAL_ENV_NAMES = {
    "GOOGLE_APPLICATION_CREDENTIALS",
    "NETRC",
}


class BootstrapError(RuntimeError):
    """A pinned resource is missing, malformed, or different from its lock."""


def _subprocess_environment(*, git_offline: bool = False) -> dict[str, str]:
    """Build a credential-free child environment with optional Git isolation."""

    environment: dict[str, str] = {}
    for key, value in os.environ.items():
        normalized = key.upper()
        if normalized in _CREDENTIAL_ENV_NAMES or normalized.endswith(("_KEY", "_TOKEN", "_SECRET", "_PASSWORD")):
            continue
        environment[key] = value
    environment["GIT_TERMINAL_PROMPT"] = "0"
    if git_offline:
        # A read-only command in a partial clone can otherwise fetch a missing
        # promisor object and write it into .git/objects.
        environment["GIT_NO_LAZY_FETCH"] = "1"
        environment["GIT_OPTIONAL_LOCKS"] = "0"
        environment["GIT_ALLOW_PROTOCOL"] = ""
    return environment


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise BootstrapError(f"third_party.lock.json contains duplicate key {key!r}")
        result[key] = value
    return result


def _run(arguments: Sequence[str], *, cwd: Path | None = None) -> None:
    subprocess.run(
        list(arguments),
        cwd=cwd,
        env=_subprocess_environment(),
        check=True,
        stdin=subprocess.DEVNULL,
    )


def _git_command(target: Path, arguments: Sequence[str], *, offline: bool) -> list[str]:
    command = ["git"]
    if offline:
        command.extend(["-c", "protocol.allow=never", "-c", "submodule.recurse=false"])
    command.extend(["-C", str(target), *arguments])
    return command


def _git_text(target: Path, *arguments: str, offline: bool = False) -> str:
    completed = subprocess.run(
        _git_command(target, arguments, offline=offline),
        check=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_subprocess_environment(git_offline=offline),
    )
    return completed.stdout.strip()


def _git_bytes(target: Path, *arguments: str, offline: bool = False) -> bytes:
    completed = subprocess.run(
        _git_command(target, arguments, offline=offline),
        check=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env=_subprocess_environment(git_offline=offline),
    )
    return completed.stdout


def _git_archive_sha256(target: Path, commit: str, *, offline: bool = False) -> str:
    process = subprocess.Popen(
        _git_command(target, ("archive", "--format=tar", commit), offline=offline),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_subprocess_environment(git_offline=offline),
    )
    assert process.stdout is not None and process.stderr is not None
    stdout = process.stdout
    stderr_pipe = process.stderr
    digest = hashlib.sha256()
    for chunk in iter(lambda: stdout.read(1024 * 1024), b""):
        digest.update(chunk)
    stderr = stderr_pipe.read()
    return_code = process.wait()
    if return_code != 0:
        raise BootstrapError(f"git archive failed for {target.name}: exit {return_code}, stderr-bytes={len(stderr)}")
    return digest.hexdigest()


def _locked_entries(payload: Mapping[str, Any], key: str, names: Sequence[str]) -> list[Mapping[str, Any]]:
    raw_entries = payload.get(key)
    if not isinstance(raw_entries, list):
        raise BootstrapError(f"third_party.lock.json {key} must be a list")
    by_name: dict[str, Mapping[str, Any]] = {}
    for index, entry in enumerate(raw_entries):
        if not isinstance(entry, Mapping):
            raise BootstrapError(f"third_party.lock.json {key}[{index}] must be a mapping")
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise BootstrapError(f"third_party.lock.json {key}[{index}] has an invalid name")
        if name in by_name:
            raise BootstrapError(f"third_party.lock.json {key} contains duplicate name {name!r}")
        by_name[name] = entry
    missing = [name for name in names if name not in by_name]
    if missing:
        raise BootstrapError(f"third-party lock is missing entries: {', '.join(missing)}")
    return [by_name[name] for name in names]


def _relative_lock_path(value: Any, *, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\x00" in value or "\\" in value:
        raise BootstrapError(f"{label} must be a normalized project-relative path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or not path.parts
        or any(part in {".", ".."} for part in path.parts)
        or path.as_posix() != value
    ):
        raise BootstrapError(f"{label} must be a normalized project-relative path")
    return path


def _hex_digest(value: Any, *, length: int, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != length
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise BootstrapError(f"{label} must be a lowercase hexadecimal digest")
    return value


def _project_path(value: Any, *, label: str) -> Path:
    """Resolve a canonical lock path beneath ``ROOT`` without following links."""

    relative = _relative_lock_path(value, label=label)
    root = ROOT.resolve()
    candidate = root.joinpath(*relative.parts)
    if candidate == root:
        raise BootstrapError(f"{label} cannot name the project root")
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise BootstrapError(f"{label} cannot contain symbolic links")
    try:
        candidate.resolve(strict=False).relative_to(root)
    except (OSError, ValueError) as error:
        raise BootstrapError(f"{label} escapes the project root") from error
    return candidate


def _reject_dangerous_source_links(target: Path, *, name: str) -> None:
    """Reject broken, cyclic, special, or checkout-escaping symlinks."""

    checkout = target.resolve()
    try:
        for path in target.rglob("*"):
            if not path.is_symlink():
                continue
            resolved = path.resolve(strict=True)
            if resolved != checkout and checkout not in resolved.parents:
                raise BootstrapError(f"{name} checkout contains an escaping symbolic link")
            if not (resolved.is_file() or resolved.is_dir()):
                raise BootstrapError(f"{name} checkout contains a special-file symbolic link")
    except BootstrapError:
        raise
    except (OSError, RuntimeError) as error:
        raise BootstrapError(f"{name} checkout contains a broken or cyclic symbolic link") from error


def _verify_source(spec: Mapping[str, Any], *, verify_only: bool = False) -> None:
    name = str(spec["name"])
    target = _project_path(spec.get("local_path"), label=f"{name} local_path")
    commit = _hex_digest(spec.get("commit"), length=40, label=f"{name} commit")
    archive_checksum = _hex_digest(spec.get("checksum"), length=64, label=f"{name} archive checksum")
    git_directory = target / ".git"
    if target.is_symlink() or not target.is_dir() or git_directory.is_symlink() or not git_directory.is_dir():
        raise BootstrapError(f"{name} checkout is missing")
    origin = _git_text(target, "remote", "get-url", "origin", offline=verify_only).removesuffix("/")
    expected_origin = str(spec["repo"]).removesuffix("/")
    if origin != expected_origin:
        raise BootstrapError(f"{name} origin differs from the credential-free official URL")
    if _git_text(target, "rev-parse", "HEAD", offline=verify_only) != commit:
        raise BootstrapError(f"{name} checkout revision differs from the lock")
    status = _git_text(
        target,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "--ignore-submodules=none",
        offline=verify_only,
    )
    allowed_untracked = {"?? enre_java.jar"} if name == "ENRE-Java" else set()
    unexpected_status = [line for line in status.splitlines() if line not in allowed_untracked]
    if unexpected_status:
        raise BootstrapError(f"{name} checkout has tracked, index, or unexpected untracked changes")
    _reject_dangerous_source_links(target, name=name)
    ignored_raw = _git_bytes(
        target,
        "ls-files",
        "--others",
        "--ignored",
        "--exclude-standard",
        "-z",
        offline=verify_only,
    )
    try:
        ignored_paths = tuple(part.decode("utf-8") for part in ignored_raw.split(b"\0") if part)
        ignored_execution = execution_affecting_ignored_paths(
            target,
            ignored_paths,
            allowed_paths=("enre_java.jar",) if name == "ENRE-Java" else (),
        )
    except (UnicodeDecodeError, ValueError) as error:
        raise BootstrapError(f"{name} checkout ignored-file provenance is invalid") from error
    if ignored_execution:
        raise BootstrapError(f"{name} checkout has ignored executable pollution")
    if _git_archive_sha256(target, commit, offline=verify_only) != archive_checksum:
        raise BootstrapError(f"{name} archive checksum differs from the lock")
    if name == "ENRE-Python":
        expected_tree = _hex_digest(
            spec.get("source_tree_checksum"),
            length=64,
            label="ENRE-Python source tree checksum",
        )
        if not is_regular_tree(target) or sha256_tree(target) != expected_tree:
            raise BootstrapError("ENRE-Python source tree differs from the lock")


def _install_source(spec: Mapping[str, Any], *, verify_only: bool) -> str:
    name = str(spec["name"])
    target = _project_path(spec.get("local_path"), label=f"{name} local_path")
    commit = _hex_digest(spec.get("commit"), length=40, label=f"{name} commit")
    if target.exists() or target.is_symlink():
        _verify_source(spec, verify_only=verify_only)
        return "verified"
    if verify_only:
        raise BootstrapError(f"{name} checkout is missing")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-bootstrap-", dir=target.parent))
    checkout = staging / "checkout"
    try:
        # Fetch a complete object database during the explicit installation
        # step. Verification is always offline and must never hydrate a
        # promisor/partial clone implicitly.
        clone = ["git", "clone"]
        if name == "ENRE-Java":
            clone.append("--sparse")
        clone.extend(["--", str(spec["repo"]), str(checkout)])
        _run(clone, cwd=ROOT)
        _run(["git", "-C", str(checkout), "checkout", "--detach", commit], cwd=ROOT)
        if name == "ENRE-Java":
            _run(
                [
                    "git",
                    "-C",
                    str(checkout),
                    "sparse-checkout",
                    "set",
                    "--skip-checks",
                    "docs",
                    "enre-java-test",
                    "scripts",
                    "src",
                ],
                cwd=ROOT,
            )
        _verify_source(
            {**spec, "local_path": str(checkout.relative_to(ROOT))},
            verify_only=True,
        )
        checkout.replace(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    _verify_source(spec, verify_only=True)
    return "installed"


def _download_file(url: str, destination: Path, expected_sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw_temporary = tempfile.mkstemp(prefix=f".{destination.name}-", dir=destination.parent)
    temporary = Path(raw_temporary)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "archgen-bootstrap/1"})
        with os.fdopen(descriptor, "wb") as output, urllib.request.urlopen(request, timeout=60) as response:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if sha256_file(temporary) != expected_sha256:
            raise BootstrapError(f"downloaded checksum differs for {destination.name}")
        temporary.chmod(0o644)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _install_java_release(spec: Mapping[str, Any], *, verify_only: bool) -> str:
    destination = _project_path(
        spec.get("release_asset_path"),
        label="ENRE-Java release_asset_path",
    )
    expected = _hex_digest(
        spec.get("release_asset_checksum"),
        length=64,
        label="ENRE-Java release checksum",
    )
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink() or not destination.is_file() or sha256_file(destination) != expected:
            raise BootstrapError("ENRE-Java release JAR differs from the lock")
        return "verified"
    if verify_only:
        raise BootstrapError("ENRE-Java release JAR is missing")
    _download_file(str(spec["release_asset"]), destination, expected)
    return "installed"


def _model_root(spec: Mapping[str, Any]) -> Path:
    name = str(spec.get("name", "model"))
    configured = _project_path(spec.get("path"), label=f"{name} path")
    root = configured.parent if configured.name == "pytorch_model.bin" else configured
    if root == ROOT.resolve():
        raise BootstrapError(f"{name} checkpoint root cannot be the project root")
    return root


def _model_files(spec: Mapping[str, Any]) -> tuple[str, ...]:
    name = str(spec["name"])
    raw_files = spec.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise BootstrapError(f"{name} file allowlist is invalid")
    files: list[str] = []
    seen: set[str] = set()
    for raw in raw_files:
        relative = _relative_lock_path(raw, label=f"{name} file allowlist entry").as_posix()
        if relative in seen:
            raise BootstrapError(f"{name} file allowlist contains duplicates")
        seen.add(relative)
        files.append(relative)
    return tuple(files)


def _verify_model(spec: Mapping[str, Any], root: Path) -> None:
    name = str(spec["name"])
    files = _model_files(spec)
    if not is_regular_tree(root):
        raise BootstrapError(f"{name} checkpoint is not a regular tree")
    actual_files = sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())
    if actual_files != sorted(files):
        raise BootstrapError(f"{name} checkpoint file set differs from the lock")
    weight = root / "pytorch_model.bin"
    expected_weight = _hex_digest(
        spec.get("weight_checksum"),
        length=64,
        label=f"{name} weight checksum",
    )
    expected_tree = _hex_digest(
        spec.get("checkpoint_tree_checksum"),
        length=64,
        label=f"{name} checkpoint tree checksum",
    )
    if sha256_file(weight) != expected_weight:
        raise BootstrapError(f"{name} weight checksum differs from the lock")
    if sha256_tree(root) != expected_tree:
        raise BootstrapError(f"{name} checkpoint tree differs from the lock")


def _install_model(spec: Mapping[str, Any], *, verify_only: bool) -> str:
    root = _model_root(spec)
    if root.exists() or root.is_symlink():
        _verify_model(spec, root)
        return "verified"
    if verify_only:
        raise BootstrapError(f"{spec['name']} checkpoint is missing")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise BootstrapError("huggingface-hub must be installed before fetching models") from error
    files = list(_model_files(spec))
    try:
        snapshot = Path(
            snapshot_download(
                repo_id=str(spec["model_id"]),
                revision=str(spec["revision"]),
                allow_patterns=files,
                token=False,
            )
        )
    except Exception as error:
        raise BootstrapError(f"Hugging Face download failed for {spec['name']}") from error
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{root.name}-bootstrap-", dir=root.parent))
    checkpoint = staging / "checkpoint"
    checkpoint.mkdir()
    try:
        for relative in files:
            source = snapshot / relative
            if not source.is_file():
                raise BootstrapError(f"Hugging Face snapshot is missing {relative}")
            destination = checkpoint / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination, follow_symlinks=True)
        _verify_model(spec, checkpoint)
        checkpoint.replace(root)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    _verify_model(spec, root)
    return "installed"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="perform no downloads or filesystem writes")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        lock_path = _project_path("third_party.lock.json", label="third-party lock")
        if lock_path.is_symlink() or not lock_path.is_file():
            raise BootstrapError("third_party.lock.json must be a regular non-symlink file")
        lock = json.loads(
            lock_path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_json_object,
        )
        if not isinstance(lock, Mapping):
            raise BootstrapError("third_party.lock.json root must be a mapping")
        sources = _locked_entries(lock, "sources", _SOURCE_NAMES)
        models = _locked_entries(lock, "locked_local_assets", _MODEL_NAMES)
        statuses: list[dict[str, str]] = []
        for source in sources:
            statuses.append({"name": str(source["name"]), "status": _install_source(source, verify_only=args.verify_only)})
        java = next(source for source in sources if source["name"] == "ENRE-Java")
        statuses.append({"name": "ENRE-Java-release", "status": _install_java_release(java, verify_only=args.verify_only)})
        for model in models:
            statuses.append({"name": str(model["name"]), "status": _install_model(model, verify_only=args.verify_only)})
    except (BootstrapError, OSError, subprocess.SubprocessError, UnicodeError, ValueError, KeyError) as error:
        print(json.dumps({"error_type": type(error).__name__, "status": "invalid"}), file=sys.stderr)
        return 1
    print(json.dumps({"assets": statuses, "status": "ready"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
