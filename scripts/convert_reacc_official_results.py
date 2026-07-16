#!/usr/bin/env python3
"""Convert controlled official ReACC JSON responses into strict v2 artifacts.

The converter never imports ReACC, opens pickle, reads an environment file, or
contacts a provider.  All three inputs require independent whole-file SHA-256
locks and all externally established model/backend identities are mandatory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archgen.baseline_artifacts import (  # noqa: E402
    load_reacc_dense_score_artifact,
    load_reacc_sparse_score_artifact,
)
from archgen.reacc_official_results import (  # noqa: E402
    REACC_CONVERSION_RECEIPT_SCHEMA,
    REACC_OFFICIAL_CONVERTER_VERSION,
    ReACCOfficialResultError,
    canonical_reacc_conversion_receipt_bytes,
    canonical_reacc_v2_bytes,
    convert_reacc_official_results,
    load_reacc_conversion_receipt,
    load_reacc_input_pack_file,
    load_reacc_official_dense_result,
    load_reacc_official_sparse_result,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-pack", required=True, type=Path)
    parser.add_argument("--input-pack-sha256", required=True)
    parser.add_argument("--dense-result", required=True, type=Path)
    parser.add_argument("--dense-result-sha256", required=True)
    parser.add_argument("--sparse-result", required=True, type=Path)
    parser.add_argument("--sparse-result-sha256", required=True)
    parser.add_argument("--dense-output", required=True, type=Path)
    parser.add_argument("--sparse-output", required=True, type=Path)
    parser.add_argument(
        "--conversion-receipt",
        required=True,
        type=Path,
        help="Project-relative immutable JSON receipt published with both v2 artifacts.",
    )
    parser.add_argument("--dense-backend-version", required=True)
    parser.add_argument("--dense-model-revision", required=True)
    parser.add_argument("--dense-model-checksum-sha256", required=True)
    parser.add_argument("--sparse-backend-version", required=True)
    parser.add_argument("--sparse-backend-config-sha256", required=True)
    parser.add_argument("--no-api", action="store_true", help="Required preparation-only safety assertion.")
    return parser


def _safe_project_json(path: Path, *, label: str) -> Path:
    candidate = path if path.is_absolute() else ROOT / path
    if any(part.lower() == ".env" or part.lower().startswith(".env.") for part in candidate.parts):
        raise ReACCOfficialResultError(f"{label} cannot be an environment file")
    absolute = Path(os.path.abspath(candidate))
    if absolute == ROOT or ROOT not in absolute.parents:
        raise ReACCOfficialResultError(f"{label} must remain under the project root")
    current = ROOT
    for part in absolute.relative_to(ROOT).parts:
        current = current / part
        if current.is_symlink():
            raise ReACCOfficialResultError(f"{label} cannot use symbolic links")
    if absolute.suffix.lower() != ".json":
        raise ReACCOfficialResultError(f"{label} must use the .json suffix")
    return absolute


def _safe_project_relative_json(path: Path, *, label: str) -> Path:
    raw = path.as_posix()
    if path.is_absolute() or raw != Path(raw).as_posix() or any(part in {"", ".", ".."} for part in path.parts):
        raise ReACCOfficialResultError(f"{label} must be a normalized project-relative path")
    return _safe_project_json(path, label=label)


def _stage(path: Path, raw: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _safe_project_json(path, label="ReACC output")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.json")
    try:
        with temporary.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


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
        raise ReACCOfficialResultError("existing ReACC conversion output differs from the exact repair bytes")


def _publish_bundle(staged: tuple[tuple[Path, Path], ...], *, receipt_sha256: str) -> None:
    published: list[Path] = []
    try:
        if len(staged) < 2:
            raise ReACCOfficialResultError("ReACC conversion bundle has no commit marker")
        data_files = staged[:-1]
        receipt_temporary, receipt_path = staged[-1]
        if receipt_path.exists() or receipt_path.is_symlink():
            raise ReACCOfficialResultError("refusing to overwrite an existing ReACC conversion receipt")
        if _sha256_path(receipt_temporary) != receipt_sha256:
            raise ReACCOfficialResultError("staged ReACC conversion receipt checksum changed")
        for source, destination in data_files:
            if destination.exists() or destination.is_symlink():
                _verify_exact_partial(source, destination)
        for temporary, destination in data_files:
            if destination.exists():
                continue
            os.link(temporary, destination)
            published.append(destination)
        for source, destination in data_files:
            _verify_exact_partial(source, destination)
        # The conversion receipt is the immutable commit marker and is always
        # published after both exact v2 artifacts.
        os.link(receipt_temporary, receipt_path)
        published.append(receipt_path)
        load_reacc_conversion_receipt(
            receipt_path,
            project_root=ROOT,
            expected_sha256=receipt_sha256,
        )
    except FileExistsError as error:
        for path in reversed(published):
            path.unlink(missing_ok=True)
        raise ReACCOfficialResultError("refusing to overwrite an existing ReACC conversion bundle") from error
    except (OSError, ReACCOfficialResultError):
        for path in reversed(published):
            path.unlink(missing_ok=True)
        raise
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    staged: tuple[tuple[Path, Path], ...] = ()
    try:
        if not args.no_api:
            raise ReACCOfficialResultError("--no-api is required for official ReACC conversion")
        input_pack_path = _safe_project_json(args.input_pack, label="input pack")
        dense_result_path = _safe_project_json(args.dense_result, label="dense result")
        sparse_result_path = _safe_project_json(args.sparse_result, label="sparse result")
        dense_output = _safe_project_json(args.dense_output, label="dense output")
        sparse_output = _safe_project_json(args.sparse_output, label="sparse output")
        conversion_receipt = _safe_project_relative_json(args.conversion_receipt, label="conversion receipt")
        destinations = (dense_output, sparse_output, conversion_receipt)
        if len(set(destinations)) != len(destinations):
            raise ReACCOfficialResultError("ReACC conversion bundle paths must be different")
        if conversion_receipt.exists() or conversion_receipt.is_symlink():
            raise ReACCOfficialResultError("refusing to overwrite an existing ReACC conversion receipt")
        for output in (dense_output, sparse_output):
            if output.is_symlink() or (output.exists() and not output.is_file()):
                raise ReACCOfficialResultError("existing ReACC conversion output is not repairable")

        pack = load_reacc_input_pack_file(
            input_pack_path,
            expected_sha256=args.input_pack_sha256,
        )
        dense = load_reacc_official_dense_result(
            dense_result_path,
            expected_sha256=args.dense_result_sha256,
            input_pack=pack.payload,
            input_pack_sha256=pack.artifact_sha256,
            expected_backend_version=args.dense_backend_version,
            expected_model_revision=args.dense_model_revision,
            expected_model_checksum_sha256=args.dense_model_checksum_sha256,
        )
        sparse = load_reacc_official_sparse_result(
            sparse_result_path,
            expected_sha256=args.sparse_result_sha256,
            input_pack=pack.payload,
            input_pack_sha256=pack.artifact_sha256,
            expected_backend_version=args.sparse_backend_version,
            expected_backend_config_sha256=args.sparse_backend_config_sha256,
        )
        converted = convert_reacc_official_results(
            input_pack=pack.payload,
            input_pack_sha256=pack.artifact_sha256,
            dense_result=dense.payload,
            sparse_result=sparse.payload,
            expected_dense_backend_version=args.dense_backend_version,
            expected_dense_model_revision=args.dense_model_revision,
            expected_dense_model_checksum_sha256=args.dense_model_checksum_sha256,
            expected_sparse_backend_version=args.sparse_backend_version,
            expected_sparse_backend_config_sha256=args.sparse_backend_config_sha256,
        )
        dense_raw = canonical_reacc_v2_bytes(converted.dense)
        sparse_raw = canonical_reacc_v2_bytes(converted.sparse)
        receipt = {
            "schema": REACC_CONVERSION_RECEIPT_SCHEMA,
            "source_revision": pack.payload["source_revision"],
            "converter_version": REACC_OFFICIAL_CONVERTER_VERSION,
            "input_pack": {
                "path": input_pack_path.relative_to(ROOT).as_posix(),
                "sha256": pack.artifact_sha256,
            },
            "raw_results": {
                "dense": {
                    "path": dense_result_path.relative_to(ROOT).as_posix(),
                    "sha256": dense.artifact_sha256,
                },
                "sparse": {
                    "path": sparse_result_path.relative_to(ROOT).as_posix(),
                    "sha256": sparse.artifact_sha256,
                },
            },
            "v2_artifacts": {
                "dense": {
                    "path": dense_output.relative_to(ROOT).as_posix(),
                    "sha256": hashlib.sha256(dense_raw).hexdigest(),
                },
                "sparse": {
                    "path": sparse_output.relative_to(ROOT).as_posix(),
                    "sha256": hashlib.sha256(sparse_raw).hexdigest(),
                },
            },
            "identities": {
                "dense": {
                    "backend_id": dense.payload["backend_id"],
                    "backend_version": dense.payload["backend_version"],
                    "model_id": dense.payload["model_id"],
                    "model_revision": dense.payload["model_revision"],
                    "model_checksum_sha256": dense.payload["model_checksum_sha256"],
                },
                "sparse": {
                    "backend_id": sparse.payload["backend_id"],
                    "backend_version": sparse.payload["backend_version"],
                    "backend_config_sha256": sparse.payload["backend_config_sha256"],
                },
            },
        }
        receipt_raw = canonical_reacc_conversion_receipt_bytes(receipt)
        receipt_sha256 = hashlib.sha256(receipt_raw).hexdigest()
        dense_temp = _stage(dense_output, dense_raw)
        try:
            sparse_temp = _stage(sparse_output, sparse_raw)
        except (OSError, ReACCOfficialResultError):
            dense_temp.unlink(missing_ok=True)
            raise
        try:
            receipt_temp = _stage(conversion_receipt, receipt_raw)
        except (OSError, ReACCOfficialResultError):
            dense_temp.unlink(missing_ok=True)
            sparse_temp.unlink(missing_ok=True)
            raise
        staged = (
            (dense_temp, dense_output),
            (sparse_temp, sparse_output),
            (receipt_temp, conversion_receipt),
        )

        repository_revision = str(pack.payload["task"]["repository_revision"])
        load_reacc_dense_score_artifact(
            dense_temp,
            expected_repository_revision=repository_revision,
            expected_backend_version=args.dense_backend_version,
            expected_model_revision=args.dense_model_revision,
            expected_model_checksum_sha256=args.dense_model_checksum_sha256,
        )
        load_reacc_sparse_score_artifact(
            sparse_temp,
            expected_repository_revision=repository_revision,
            expected_backend_version=args.sparse_backend_version,
            expected_backend_config_sha256=args.sparse_backend_config_sha256,
        )
        _publish_bundle(staged, receipt_sha256=receipt_sha256)
        staged = ()
        print(json.dumps(receipt, sort_keys=True, separators=(",", ":")))
        return 0
    except (ReACCOfficialResultError, OSError, ValueError) as error:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
