#!/usr/bin/env python3
"""Convert sealed InferCom raw JSON responses into immutable v1 artifacts.

No pickle is accepted or loaded.  Both input files require out-of-band SHA-256
seals, and model/backend identities must also match explicit command-line locks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archgen.baseline_artifacts import load_infercom_summary_artifact  # noqa: E402
from archgen.infercom_summary_pipeline import (  # noqa: E402
    InferComSummaryPipelineError,
    canonical_json_bytes,
    convert_infercom_summary_results,
    load_strict_json_object,
    validate_infercom_summary_conversion_manifest,
    validate_infercom_summary_input_pack,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-pack", required=True, type=Path)
    parser.add_argument("--input-pack-sha256", required=True)
    parser.add_argument("--raw-results", required=True, type=Path)
    parser.add_argument("--raw-results-sha256", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-model-id", required=True)
    parser.add_argument("--expected-model-revision", required=True)
    parser.add_argument("--expected-model-checksum-sha256", required=True)
    parser.add_argument("--expected-backend-id", required=True)
    parser.add_argument("--expected-backend-version", required=True)
    parser.add_argument("--expected-backend-config-sha256", required=True)
    parser.add_argument("--fixture-mode", action="store_true")
    parser.add_argument("--no-api", action="store_true", help="Required provider-free conversion assertion.")
    return parser


def _safe_output(path: Path) -> Path:
    if any(part.lower() == ".env" or part.lower().startswith(".env.") for part in path.parts):
        raise InferComSummaryPipelineError("output cannot be an environment path")
    absolute = Path(os.path.abspath(path))
    for candidate in (absolute, *absolute.parents):
        if candidate.is_symlink():
            raise InferComSummaryPipelineError("output cannot use symbolic links")
    if absolute.is_symlink() or (absolute.exists() and not absolute.is_dir()):
        raise InferComSummaryPipelineError("output must be a regular directory path")
    absolute.parent.mkdir(parents=True, exist_ok=True)
    for candidate in (absolute.parent, *absolute.parent.parents):
        if candidate.is_symlink():
            raise InferComSummaryPipelineError("output parent cannot use symbolic links")
    return absolute


def _expect_identity(actual: Mapping[str, object], expected: Mapping[str, str], label: str) -> None:
    if actual != expected:
        raise InferComSummaryPipelineError(f"raw {label} identity does not match the explicit lock")


def _write_file(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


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


def _verify_exact_partial(source: Path, destination: Path) -> None:
    if (
        destination.is_symlink()
        or not destination.is_file()
        or source.stat().st_size != destination.stat().st_size
        or _sha256_path(source) != _sha256_path(destination)
        or not _files_equal(source, destination)
    ):
        raise InferComSummaryPipelineError("existing summary artifact differs from the exact repair bytes")


def _validate_destination_parent(output: Path, destination: Path) -> None:
    current = output
    for part in destination.relative_to(output).parent.parts:
        current = current / part
        if current.is_symlink() or (current.exists() and not current.is_dir()):
            raise InferComSummaryPipelineError("summary artifact parent cannot use links or regular files")


def _prepare_staging(
    parent: Path,
    artifacts: Sequence[Mapping[str, object]],
    manifest: Mapping[str, object],
) -> Path:
    staging = parent / f".infercom-summary-convert-{uuid.uuid4().hex}"
    staging.mkdir(mode=0o700)
    try:
        task_rows = manifest["tasks"]
        model = manifest["model"]
        assert isinstance(task_rows, list)
        assert isinstance(model, Mapping)
        for artifact, task in zip(artifacts, task_rows, strict=True):
            assert isinstance(task, dict)
            relative = Path(str(task["path"]))
            output = staging / relative
            raw = canonical_json_bytes(artifact)
            if hashlib.sha256(raw).hexdigest() != task["artifact_sha256"]:
                raise InferComSummaryPipelineError("converted artifact checksum is internally inconsistent")
            _write_file(output, raw)
            load_infercom_summary_artifact(
                output,
                expected_repository_revision=str(task["repository_revision"]),
                expected_model_id=str(model["model_id"]),
                expected_model_revision=str(model["model_revision"]),
                expected_model_checksum_sha256=str(model["model_checksum_sha256"]),
            )
        manifest_path = staging / "conversion-manifest.json"
        _write_file(manifest_path, canonical_json_bytes(manifest))
        loaded_manifest, _digest = load_strict_json_object(manifest_path)
        validate_infercom_summary_conversion_manifest(loaded_manifest)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return staging


def _publish_directory(staging: Path, output: Path) -> None:
    sources = sorted(path for path in staging.rglob("*") if path.is_file())
    marker_sources = [source for source in sources if source.relative_to(staging) == Path("conversion-manifest.json")]
    if len(marker_sources) != 1:
        shutil.rmtree(staging, ignore_errors=True)
        raise InferComSummaryPipelineError("summary conversion staging has no unique commit marker")
    marker_source = marker_sources[0]
    data_sources = [source for source in sources if source != marker_source]
    destinations = [(source, output / source.relative_to(staging)) for source in data_sources]
    marker_destination = output / "conversion-manifest.json"
    output_created = False
    created_files: list[Path] = []
    created_directories: list[Path] = []
    try:
        if output.is_symlink() or (output.exists() and not output.is_dir()):
            raise InferComSummaryPipelineError("summary output is not a repairable directory")
        if marker_destination.exists() or marker_destination.is_symlink():
            raise InferComSummaryPipelineError("refusing to overwrite an existing summary conversion manifest")
        for source, destination in destinations:
            _validate_destination_parent(output, destination)
            if destination.exists() or destination.is_symlink():
                _verify_exact_partial(source, destination)
        if not output.exists():
            output.mkdir(mode=0o755)
            output_created = True
        for source, destination in destinations:
            current = output
            for part in destination.relative_to(output).parent.parts:
                current = current / part
                if current.is_symlink() or (current.exists() and not current.is_dir()):
                    raise InferComSummaryPipelineError("summary artifact parent cannot use links or regular files")
                if not current.exists():
                    try:
                        current.mkdir()
                        created_directories.append(current)
                    except FileExistsError:
                        if current.is_symlink() or not current.is_dir():
                            raise
            if not destination.exists():
                os.link(source, destination)
                created_files.append(destination)
        for source, destination in destinations:
            _verify_exact_partial(source, destination)
        # The conversion manifest is the immutable commit marker.  Publishing
        # it last turns any earlier files into a repairable crash window.
        os.link(marker_source, marker_destination)
        created_files.append(marker_destination)
    except Exception:
        for path in reversed(created_files):
            path.unlink(missing_ok=True)
        for directory in reversed(created_directories):
            try:
                directory.rmdir()
            except OSError:
                pass
        if output_created:
            try:
                output.rmdir()
            except OSError:
                pass
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if not args.no_api:
            raise InferComSummaryPipelineError("--no-api is required for summary conversion")
        input_pack, input_pack_sha256 = load_strict_json_object(
            args.input_pack,
            expected_sha256=args.input_pack_sha256,
        )
        validate_infercom_summary_input_pack(input_pack)
        if (input_pack["mode"] == "fixture") != args.fixture_mode:
            raise InferComSummaryPipelineError("fixture packs require explicit --fixture-mode")
        raw_results, raw_results_sha256 = load_strict_json_object(
            args.raw_results,
            expected_sha256=args.raw_results_sha256,
        )
        _expect_identity(
            raw_results.get("model", {}),
            {
                "model_id": args.expected_model_id,
                "model_revision": args.expected_model_revision,
                "model_checksum_sha256": args.expected_model_checksum_sha256,
            },
            "model",
        )
        _expect_identity(
            raw_results.get("backend", {}),
            {
                "backend_id": args.expected_backend_id,
                "backend_version": args.expected_backend_version,
                "backend_config_sha256": args.expected_backend_config_sha256,
            },
            "backend",
        )
        artifacts, manifest = convert_infercom_summary_results(
            input_pack,
            raw_results,
            input_pack_sha256=input_pack_sha256,
            raw_results_sha256=raw_results_sha256,
        )
        output = _safe_output(args.output_dir)
        staging = _prepare_staging(output.parent, artifacts, manifest)
        _publish_directory(staging, output)
        manifest_raw = (output / "conversion-manifest.json").read_bytes()
    except Exception as error:
        print(json.dumps({"error_type": type(error).__name__, "status": "invalid"}), file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "artifacts": len(artifacts),
                "conversion_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
                "mode": input_pack["mode"],
                "no_api": True,
                "pickle_loaded": False,
                "status": "valid",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
