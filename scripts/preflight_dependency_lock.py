#!/usr/bin/env python3
"""Validate the dependency lock with the Python standard library only.

This preflight intentionally imports no project or third-party package.  It is
safe to run before pip executes installers or build backends.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NoReturn

_SHA256 = re.compile(r"[0-9a-f]{64}")


class PreflightError(ValueError):
    """The lock manifest is malformed or does not match this checkout."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PreflightError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PreflightError(f"{label} must be an object")
    return value


def _locked_file(root: Path, raw_path: Any, expected_sha: Any, label: str) -> Path:
    relative = Path(raw_path) if isinstance(raw_path, str) else Path()
    if (
        not isinstance(raw_path, str)
        or not raw_path
        or relative.is_absolute()
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise PreflightError(f"{label} path must be a non-empty project-relative path")
    if not isinstance(expected_sha, str) or _SHA256.fullmatch(expected_sha) is None:
        raise PreflightError(f"{label} sha256 must be 64 lowercase hexadecimal characters")
    lexical = root / relative
    try:
        resolved = lexical.resolve(strict=True)
        resolved.relative_to(root)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise PreflightError(f"{label} path is missing or escapes the project root") from error
    cursor = root
    for component in relative.parts:
        cursor /= component
        if cursor.is_symlink():
            raise PreflightError(f"{label} path must not traverse a symbolic link")
    if not resolved.is_file():
        raise PreflightError(f"{label} must be a regular non-symlink file")
    if _sha256(resolved) != expected_sha:
        raise PreflightError(f"{label} sha256 mismatch")
    return resolved


def validate(project_root: Path, manifest_name: str = "dependency-lock.json") -> None:
    root = project_root.resolve(strict=True)
    relative_manifest = Path(manifest_name)
    if relative_manifest.is_absolute() or any(part in {"", ".", ".."} for part in relative_manifest.parts):
        raise PreflightError("dependency lock manifest path must be project-relative without traversal")
    manifest_path = root / relative_manifest
    try:
        resolved_manifest = manifest_path.resolve(strict=True)
        resolved_manifest.relative_to(root)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise PreflightError("dependency lock manifest is missing or escapes the project root") from error
    if manifest_path.is_symlink() or not resolved_manifest.is_file():
        raise PreflightError("dependency lock manifest must be a regular non-symlink file")
    try:
        payload = json.loads(resolved_manifest.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise PreflightError("dependency lock manifest is not valid UTF-8 JSON") from error

    document = _mapping(payload, "manifest")
    if document.get("schema_version") != 1:
        raise PreflightError("unsupported dependency lock schema_version")

    lock = _mapping(document.get("lock"), "lock")
    _locked_file(root, lock.get("path"), lock.get("sha256"), "requirements lock")

    declarations = _mapping(document.get("declarations"), "declarations")
    if not declarations:
        raise PreflightError("declarations must not be empty")
    for path, digest in sorted(declarations.items()):
        _locked_file(root, path, digest, f"declaration {path}")

    target = _mapping(document.get("target"), "target")
    observed = {
        "implementation": sys.implementation.name,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "platform_system": platform.system(),
        "platform_machine": platform.machine(),
    }
    for field, actual in observed.items():
        expected = target.get(field)
        if expected != actual:
            raise PreflightError(f"target {field} mismatch: expected {expected!r}, observed {actual!r}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", default="dependency-lock.json")
    return parser


def _refuse(message: str) -> NoReturn:
    raise SystemExit(f"dependency lock preflight refused: {message}")


def main(argv: Iterable[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        validate(args.project_root, args.manifest)
    except (OSError, PreflightError) as error:
        _refuse(str(error))
    print("dependency lock preflight is valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
