#!/usr/bin/env python3
"""Run a pinned ReACC/InferCom producer through the isolated JSON bridge.

The command after ``--`` is an argv array, never a shell command.  It must use
the placeholders documented by :mod:`archgen.upstream_producer`; API credentials
and dotenv files are unconditionally excluded from the producer environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TypeVar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archgen.baseline_artifacts import (  # noqa: E402
    REACC_DENSE_BACKEND_ID,
    REACC_DENSE_MODEL_ID,
    REACC_SPARSE_BACKEND_ID,
)
from archgen.upstream_producer import (  # noqa: E402
    BackendIdentity,
    ModelIdentity,
    ProducerRequest,
    UpstreamProducerError,
    execute_upstream_producer,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=("reacc", "infercom"))
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--checkout-revision", required=True)
    parser.add_argument("--checkout-archive-sha256", required=True)
    parser.add_argument("--input-pack", required=True, type=Path)
    parser.add_argument("--input-pack-sha256", required=True)
    parser.add_argument("--dependency-id", required=True)
    parser.add_argument("--dependency-lock", required=True, type=Path)
    parser.add_argument("--dependency-lock-sha256", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--model-checksum-sha256", required=True)
    parser.add_argument("--dense-output", type=Path)
    parser.add_argument("--sparse-output", type=Path)
    parser.add_argument("--dense-backend-version")
    parser.add_argument("--sparse-backend-version")
    parser.add_argument("--sparse-backend-config-sha256")
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--backend-id")
    parser.add_argument("--backend-version")
    parser.add_argument("--backend-config-sha256")
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--allow-env", action="append", default=[])
    parser.add_argument("--timeout-seconds", type=float, default=86_400.0)
    parser.add_argument("--no-api", action="store_true", help="Required assertion; provider credentials stay excluded.")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Explicit producer argv after --.")
    return parser


T = TypeVar("T")


def _required(value: T | None, option: str) -> T:
    if value is None:
        raise UpstreamProducerError("missing_option", f"{option} is required for the selected producer")
    return value


def _request(args: argparse.Namespace) -> ProducerRequest:
    model = ModelIdentity(
        model_id=args.model_id,
        model_revision=args.model_revision,
        model_checksum_sha256=args.model_checksum_sha256,
    )
    backends: tuple[BackendIdentity, ...]
    outputs: dict[str, Path]
    if args.family == "reacc":
        outputs = {
            "dense": _required(args.dense_output, "--dense-output"),
            "sparse": _required(args.sparse_output, "--sparse-output"),
        }
        backends = (
            BackendIdentity(
                role="dense",
                backend_id=REACC_DENSE_BACKEND_ID,
                backend_version=str(_required(args.dense_backend_version, "--dense-backend-version")),
                backend_config_sha256=None,
            ),
            BackendIdentity(
                role="sparse",
                backend_id=REACC_SPARSE_BACKEND_ID,
                backend_version=str(_required(args.sparse_backend_version, "--sparse-backend-version")),
                backend_config_sha256=str(
                    _required(args.sparse_backend_config_sha256, "--sparse-backend-config-sha256")
                ),
            ),
        )
        if args.model_id != REACC_DENSE_MODEL_ID:
            raise UpstreamProducerError("identity_mismatch", "--model-id does not match controlled ReACC")
        if any(
            value is not None
            for value in (args.raw_output, args.backend_id, args.backend_version, args.backend_config_sha256)
        ):
            raise UpstreamProducerError("conflicting_option", "InferCom-only options cannot be used for ReACC")
    else:
        outputs = {"raw": _required(args.raw_output, "--raw-output")}
        backends = (
            BackendIdentity(
                role="summary",
                backend_id=str(_required(args.backend_id, "--backend-id")),
                backend_version=str(_required(args.backend_version, "--backend-version")),
                backend_config_sha256=str(_required(args.backend_config_sha256, "--backend-config-sha256")),
            ),
        )
        if any(
            value is not None
            for value in (
                args.dense_output,
                args.sparse_output,
                args.dense_backend_version,
                args.sparse_backend_version,
                args.sparse_backend_config_sha256,
            )
        ):
            raise UpstreamProducerError("conflicting_option", "ReACC-only options cannot be used for InferCom")
    command = tuple(args.command)
    if command and command[0] == "--":
        command = command[1:]
    return ProducerRequest(
        kind=args.family,
        checkout=args.checkout,
        checkout_revision=args.checkout_revision,
        checkout_archive_sha256=args.checkout_archive_sha256,
        input_pack=args.input_pack,
        input_pack_sha256=args.input_pack_sha256,
        dependency_id=args.dependency_id,
        dependency_lock=args.dependency_lock,
        dependency_lock_sha256=args.dependency_lock_sha256,
        model=model,
        backends=backends,
        outputs=outputs,
        receipt=args.receipt,
        command=command,
        allow_environment=tuple(args.allow_env),
        timeout_seconds=args.timeout_seconds,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.no_api:
        print("error: --no-api is required for isolated upstream producer execution", file=sys.stderr)
        return 2
    try:
        request = _request(args)
        receipt = execute_upstream_producer(request)
        receipt_bytes = Path(request.receipt).read_bytes()
        summary = {
            "status": receipt["status"],
            "receipt": str(Path(request.receipt).resolve()),
            "receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
        }
        print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
        return 0 if receipt["status"] == "success" else 2
    except UpstreamProducerError as error:
        print(f"error: upstream producer request rejected ({error.code})", file=sys.stderr)
        return 2
    except OSError:
        print("error: upstream producer receipt could not be read", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
