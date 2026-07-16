#!/usr/bin/env python3
"""Validate one strict, safe JSON artifact for an official baseline."""

from __future__ import annotations

import argparse
import hmac
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archgen.baseline_artifacts import (  # noqa: E402
    BaselineArtifactError,
    load_infercom_summary_artifact,
    load_reacc_dense_score_artifact,
    load_reacc_sparse_score_artifact,
)

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_KINDS = ("reacc-sparse", "reacc-dense-max8", "infercom-summaries")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=_KINDS, help="Artifact schema/profile to validate.")
    parser.add_argument("path", type=Path, help="Path to the strict JSON artifact.")
    parser.add_argument(
        "--expected-repository-revision",
        required=True,
        help="Exact source-safe repository revision recorded when the artifact was generated.",
    )
    parser.add_argument(
        "--expected-artifact-sha256",
        help="Optional lowercase SHA-256 lock for the complete JSON file.",
    )
    return parser


def _load(args: argparse.Namespace) -> tuple[str, str]:
    expected_repository_revision = str(args.expected_repository_revision)
    if args.kind == "reacc-sparse":
        artifact = load_reacc_sparse_score_artifact(
            args.path,
            expected_repository_revision=expected_repository_revision,
        )
        return artifact.artifact_sha256, artifact.source_revision
    if args.kind == "reacc-dense-max8":
        dense_artifact = load_reacc_dense_score_artifact(
            args.path,
            expected_repository_revision=expected_repository_revision,
        )
        return dense_artifact.artifact_sha256, dense_artifact.source_revision
    summary_artifact = load_infercom_summary_artifact(
        args.path,
        expected_repository_revision=expected_repository_revision,
    )
    return summary_artifact.artifact_sha256, summary_artifact.source_revision


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        expected_digest = args.expected_artifact_sha256
        if expected_digest is not None and _SHA256_RE.fullmatch(expected_digest) is None:
            raise BaselineArtifactError("expected artifact checksum is not a canonical SHA-256")
        artifact_digest, source_revision = _load(args)
        if expected_digest is not None and not hmac.compare_digest(artifact_digest, expected_digest):
            raise BaselineArtifactError("artifact checksum does not match the expected SHA-256")
    except Exception as error:  # Fail closed without rendering untrusted values or exception messages.
        print(
            json.dumps(
                {
                    "error_type": type(error).__name__,
                    "kind": args.kind,
                    "status": "invalid",
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                "artifact_sha256": artifact_digest,
                "kind": args.kind,
                "repository_revision_verified": True,
                "source_revision": source_revision,
                "status": "valid",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
