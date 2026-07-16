from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from archgen.baseline_artifacts import (  # noqa: E402
    INFERCOM_SOURCE_REVISION,
    INFERCOM_SUMMARY_SCHEMA,
    REACC_DENSE_BACKEND_ID,
    REACC_DENSE_MODEL_ID,
    REACC_DENSE_SCHEMA,
    REACC_SOURCE_REVISION,
    REACC_SPARSE_BACKEND_ID,
    REACC_SPARSE_SCHEMA,
    load_infercom_summary_artifact,
    load_reacc_dense_score_artifact,
    load_reacc_sparse_score_artifact,
    reacc_corpus_sha256,
)

SCHEMA_ROOT = ROOT / "artifacts" / "baselines"
CLI = ROOT / "scripts" / "validate_baseline_artifact.py"
REPOSITORY_REVISION = "repo-revision-SENSITIVE_CANARY"
MODEL_CHECKSUM = hashlib.sha256(b"model").hexdigest()
BACKEND_CHECKSUM = hashlib.sha256(b"backend").hexdigest()


def payloads() -> dict[str, dict[str, object]]:
    return {
        "reacc-sparse": {
            "schema": REACC_SPARSE_SCHEMA,
            "source_revision": REACC_SOURCE_REVISION,
            "repository_revision": REPOSITORY_REVISION,
            "backend_id": REACC_SPARSE_BACKEND_ID,
            "backend_version": "beir+elasticsearch-pinned",
            "backend_config_sha256": BACKEND_CHECKSUM,
            "chunks": [],
            "queries": [
                {
                    "query_sha256": hashlib.sha256(b"query").hexdigest(),
                    "corpus_sha256": reacc_corpus_sha256(()),
                    "corpus_ordinals": [],
                    "candidate_depth": 1000,
                    "actual_returned_count": 0,
                    "missing_score_floor": 0.0,
                    "returned": [],
                }
            ],
        },
        "reacc-dense-max8": {
            "schema": REACC_DENSE_SCHEMA,
            "source_revision": REACC_SOURCE_REVISION,
            "repository_revision": REPOSITORY_REVISION,
            "backend_id": REACC_DENSE_BACKEND_ID,
            "backend_version": "faiss-pinned",
            "model_id": REACC_DENSE_MODEL_ID,
            "model_revision": "model-revision",
            "model_checksum_sha256": MODEL_CHECKSUM,
            "vector_count": 8,
            "chunks": [],
            "queries": [
                {
                    "query_sha256": hashlib.sha256(b"query").hexdigest(),
                    "corpus_sha256": reacc_corpus_sha256(()),
                    "corpus_ordinals": [],
                    "vector_candidate_depth": 100,
                    "actual_vector_hit_count": 0,
                    "scores": [],
                    "vector_hits": [],
                }
            ],
        },
        "infercom-summaries": {
            "schema": INFERCOM_SUMMARY_SCHEMA,
            "source_revision": INFERCOM_SOURCE_REVISION,
            "repository_revision": REPOSITORY_REVISION,
            "model_id": "summary/model",
            "model_revision": "model-revision",
            "model_checksum_sha256": MODEL_CHECKSUM,
            "functions": [],
            "queries": [],
        },
    }


def schema_paths() -> dict[str, Path]:
    return {
        "reacc-sparse": SCHEMA_ROOT / "reacc_sparse.schema.json",
        "reacc-dense-max8": SCHEMA_ROOT / "reacc_dense_max8.schema.json",
        "infercom-summaries": SCHEMA_ROOT / "infercom_summaries.schema.json",
    }


def walk_objects(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk_objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk_objects(child)


class BaselineArtifactPackageTests(unittest.TestCase):
    def test_schemas_are_strict_draft_2020_12_and_match_loader_fixtures(self) -> None:
        jsonschema_available = importlib.util.find_spec("jsonschema") is not None
        if jsonschema_available:
            from jsonschema import Draft202012Validator

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for kind, payload in payloads().items():
                with self.subTest(kind=kind):
                    schema = json.loads(schema_paths()[kind].read_text(encoding="utf-8"))
                    self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
                    for object_schema in walk_objects(schema):
                        if object_schema.get("type") == "object":
                            self.assertIs(object_schema.get("additionalProperties"), False)
                    if jsonschema_available:
                        Draft202012Validator.check_schema(schema)
                        Draft202012Validator(schema).validate(payload)

                    path = root / f"{kind}.json"
                    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
                    if kind == "reacc-sparse":
                        load_reacc_sparse_score_artifact(path, expected_repository_revision=REPOSITORY_REVISION)
                    elif kind == "reacc-dense-max8":
                        load_reacc_dense_score_artifact(path, expected_repository_revision=REPOSITORY_REVISION)
                    else:
                        load_infercom_summary_artifact(path, expected_repository_revision=REPOSITORY_REVISION)

    def test_cli_accepts_all_kinds_and_prints_only_sanitized_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for kind, payload in payloads().items():
                with self.subTest(kind=kind):
                    path = root / f"SECRET_PATH_{kind}.json"
                    raw = json.dumps(payload, sort_keys=True)
                    path.write_text(raw, encoding="utf-8")
                    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
                    result = subprocess.run(
                        [
                            sys.executable,
                            str(CLI),
                            kind,
                            str(path),
                            "--expected-repository-revision",
                            REPOSITORY_REVISION,
                            "--expected-artifact-sha256",
                            digest,
                        ],
                        check=False,
                        capture_output=True,
                        text=True,
                    )

                    self.assertEqual(result.returncode, 0, result.stderr)
                    receipt = json.loads(result.stdout)
                    self.assertEqual(receipt["status"], "valid")
                    self.assertEqual(receipt["artifact_sha256"], digest)
                    self.assertTrue(receipt["repository_revision_verified"])
                    self.assertEqual(result.stderr, "")
                    self.assertNotIn("SENSITIVE_CANARY", result.stdout)
                    self.assertNotIn("SECRET_PATH", result.stdout)

    def test_cli_failure_is_nonzero_and_does_not_render_artifact_or_argument_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = payloads()["reacc-sparse"]
            payload["forbidden"] = "FAKE_API_KEY_CANARY_WITHOUT_TOKEN_FORMAT"
            path = root / "SECRET_ARTIFACT_PATH.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    str(CLI),
                    "reacc-sparse",
                    str(path),
                    "--expected-repository-revision",
                    REPOSITORY_REVISION,
                    "--expected-artifact-sha256",
                    "0" * 64,
                ],
                check=False,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, "")
            error_receipt = json.loads(result.stderr)
            self.assertEqual(error_receipt["status"], "invalid")
            rendered = result.stdout + result.stderr
            self.assertNotIn("FAKE_API_KEY_CANARY", rendered)
            self.assertNotIn("SENSITIVE_CANARY", rendered)
            self.assertNotIn("SECRET_ARTIFACT_PATH", rendered)

            valid_path = root / "VALID_BUT_HASH_MISMATCH.json"
            valid_path.write_text(json.dumps(payloads()["reacc-sparse"], sort_keys=True), encoding="utf-8")
            checksum_result = subprocess.run(
                [
                    sys.executable,
                    str(CLI),
                    "reacc-sparse",
                    str(valid_path),
                    "--expected-repository-revision",
                    REPOSITORY_REVISION,
                    "--expected-artifact-sha256",
                    "0" * 64,
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(checksum_result.returncode, 1)
            self.assertEqual(checksum_result.stdout, "")
            self.assertEqual(json.loads(checksum_result.stderr)["status"], "invalid")
            self.assertNotIn("SENSITIVE_CANARY", checksum_result.stderr)
            self.assertNotIn("VALID_BUT_HASH_MISMATCH", checksum_result.stderr)


if __name__ == "__main__":
    unittest.main()
