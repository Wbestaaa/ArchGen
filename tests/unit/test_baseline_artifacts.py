from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from archgen.baseline_artifacts import (  # noqa: E402
    BASELINE_ARTIFACT_LOCK_SCHEMA,
    INFERCOM_SOURCE_REVISION,
    INFERCOM_SUMMARY_LOCK_KIND,
    INFERCOM_SUMMARY_SCHEMA,
    REACC_DENSE_BACKEND_ID,
    REACC_DENSE_MODEL_ID,
    REACC_DENSE_SCHEMA,
    REACC_SOURCE_REVISION,
    REACC_SPARSE_BACKEND_ID,
    REACC_SPARSE_SCHEMA,
    BaselineArtifactError,
    load_baseline_artifact_lock_manifest,
    load_infercom_summary_artifact,
    load_reacc_dense_score_artifact,
    load_reacc_sparse_score_artifact,
    reacc_corpus_sha256,
)
from archgen.fine_retrieval import FunctionRecord, WhitespaceChunk, chunk_whitespace  # noqa: E402


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def chunk_row(chunk: WhitespaceChunk) -> dict[str, object]:
    return {
        "path": chunk.path,
        "index": chunk.index,
        "content_sha256": sha256_text(chunk.normalized_content),
    }


class BaselineArtifactTests(unittest.TestCase):
    def setUp(self) -> None:
        self.query = "from helpers import useful\nresult = useful("
        self.chunks = (
            chunk_whitespace("src/a.py", "def useful(value):\n    return value + 1\n")[0],
            chunk_whitespace("src/b.py", "def noise(value):\n    return value - 1\n")[0],
        )
        self.repository_revision = "git:abc123:source-sha256:def456"
        self.backend_checksum = sha256_text("beir-index-settings")
        self.model_checksum = sha256_text("model-weights")
        self.function = FunctionRecord(
            path="src/a.py",
            language="python",
            qualified_name="helpers.useful",
            name="useful",
            signature="def useful(value):",
            api_evidence="def useful(value): ...",
            body="def useful(value):\n    return value + 1",
            start_line=1,
            end_line=2,
            usage_examples=("useful(value)",),
            container_headers=(),
            parser_backend="tree_sitter_python",
            hcp_candidate=True,
        )
        self.query_code = "result = useful(value)"

    def _write_json(self, root: Path, name: str, payload: object) -> Path:
        path = root / name
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        return path

    def _sparse_payload(self) -> dict[str, object]:
        return {
            "schema": REACC_SPARSE_SCHEMA,
            "source_revision": REACC_SOURCE_REVISION,
            "repository_revision": self.repository_revision,
            "backend_id": REACC_SPARSE_BACKEND_ID,
            "backend_version": "beir-0.2.3+elasticsearch-7.17.10",
            "backend_config_sha256": self.backend_checksum,
            "chunks": [chunk_row(chunk) for chunk in self.chunks],
            "queries": [
                {
                    "query_sha256": sha256_text(self.query),
                    "corpus_sha256": reacc_corpus_sha256(self.chunks),
                    "corpus_ordinals": [0, 1],
                    "candidate_depth": 1000,
                    "actual_returned_count": 2,
                    "missing_score_floor": -0.5,
                    "returned": [
                        {"rank": 1, "chunk_ordinal": 0, "score": 1.25},
                        {"rank": 2, "chunk_ordinal": 1, "score": -0.5},
                    ],
                }
            ],
        }

    def _dense_payload(self) -> dict[str, object]:
        return {
            "schema": REACC_DENSE_SCHEMA,
            "source_revision": REACC_SOURCE_REVISION,
            "repository_revision": self.repository_revision,
            "backend_id": REACC_DENSE_BACKEND_ID,
            "backend_version": "faiss-1.8.0",
            "model_id": REACC_DENSE_MODEL_ID,
            "model_revision": "hf-commit-deadbeef",
            "model_checksum_sha256": self.model_checksum,
            "vector_count": 8,
            "chunks": [chunk_row(chunk) for chunk in self.chunks],
            "queries": [
                {
                    "query_sha256": sha256_text(self.query),
                    "corpus_sha256": reacc_corpus_sha256(self.chunks),
                    "corpus_ordinals": [0, 1],
                    "vector_candidate_depth": 100,
                    "actual_vector_hit_count": 16,
                    "scores": [
                        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                        [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1],
                    ],
                    "vector_hits": [
                        {
                            "rank": rank,
                            "chunk_ordinal": 0,
                            "score": round(ordinal / 10 + 0.1, 1),
                        }
                        for rank, ordinal in enumerate(range(7, -1, -1), start=1)
                    ]
                    + [
                        {
                            "rank": rank,
                            "chunk_ordinal": 1,
                            "score": round(-0.8 + ordinal / 10, 1),
                        }
                        for rank, ordinal in enumerate(range(7, -1, -1), start=9)
                    ],
                }
            ],
        }

    def _infercom_payload(self) -> dict[str, object]:
        return {
            "schema": INFERCOM_SUMMARY_SCHEMA,
            "source_revision": INFERCOM_SOURCE_REVISION,
            "repository_revision": self.repository_revision,
            "model_id": "meta-llama/Llama-3-summary",
            "model_revision": "model-revision-42",
            "model_checksum_sha256": self.model_checksum,
            "functions": [
                {
                    "function_id": self.function.function_id,
                    "body_sha256": sha256_text(self.function.body),
                    "summary": "Returns the incremented input value.",
                }
            ],
            "queries": [
                {
                    "task_id": "task-001",
                    "code_sha256": sha256_text(self.query_code),
                    "summary": "Complete a call to the useful helper.",
                }
            ],
        }

    def _lock_payload(self) -> dict[str, object]:
        return {
            "schema": BASELINE_ARTIFACT_LOCK_SCHEMA,
            "entries": [
                {
                    "kind": INFERCOM_SUMMARY_LOCK_KIND,
                    "repository": "owner--repo",
                    "task_id": "task-001",
                    "repository_revision": self.repository_revision,
                    "path": "artifacts/owner--repo/task-001.json",
                    "artifact_sha256": "a" * 64,
                }
            ],
        }

    def test_task_artifact_lock_is_strict_and_checksum_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self._write_json(root, "lock.json", self._lock_payload())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest = load_baseline_artifact_lock_manifest(
                path,
                project_root=root,
                expected_sha256=digest,
            )
            entry = manifest.entry(
                kind=INFERCOM_SUMMARY_LOCK_KIND,
                repository="owner--repo",
                task_id="task-001",
                repository_revision=self.repository_revision,
                path="artifacts/owner--repo/task-001.json",
            )
            self.assertEqual(entry.artifact_sha256, "a" * 64)
            with self.assertRaises(BaselineArtifactError):
                load_baseline_artifact_lock_manifest(path, expected_sha256="0" * 64)
            with self.assertRaises(BaselineArtifactError):
                manifest.entry(
                    kind=INFERCOM_SUMMARY_LOCK_KIND,
                    repository="owner--repo",
                    task_id="task-001",
                    repository_revision="different",
                    path="artifacts/owner--repo/task-001.json",
                )

    def test_task_artifact_lock_rejects_duplicate_escape_and_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            duplicate = self._lock_payload()
            duplicate["entries"].append(copy.deepcopy(duplicate["entries"][0]))  # type: ignore[union-attr,index]
            escaped = self._lock_payload()
            escaped["entries"][0]["path"] = "../outside.json"  # type: ignore[index]
            for name, payload in (("duplicate", duplicate), ("escaped", escaped)):
                with self.subTest(name=name):
                    path = self._write_json(root, f"{name}.json", payload)
                    with self.assertRaises(BaselineArtifactError):
                        load_baseline_artifact_lock_manifest(path, project_root=root)

            target = root / "outside.json"
            target.write_text("{}", encoding="utf-8")
            link = root / "artifacts" / "owner--repo" / "task-001.json"
            link.parent.mkdir(parents=True)
            link.symlink_to(target)
            path = self._write_json(root, "symlink-lock.json", self._lock_payload())
            with self.assertRaises(BaselineArtifactError):
                load_baseline_artifact_lock_manifest(path, project_root=root)

    def test_sparse_adapter_scores_exact_hashed_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_json(Path(directory), "sparse.json", self._sparse_payload())
            artifact = load_reacc_sparse_score_artifact(
                path,
                expected_repository_revision=self.repository_revision,
                expected_backend_version="beir-0.2.3+elasticsearch-7.17.10",
                expected_backend_config_sha256=self.backend_checksum,
            )

            self.assertEqual(artifact.backend_id, REACC_SPARSE_BACKEND_ID)
            self.assertEqual(artifact.source_revision, REACC_SOURCE_REVISION)
            self.assertRegex(artifact.artifact_sha256, r"^[0-9a-f]{64}$")
            self.assertEqual(artifact.score(self.query, (self.chunks[1], self.chunks[0])), (-0.5, 1.25))
            self.assertEqual(
                artifact.returned_indices(self.query, (self.chunks[1], self.chunks[0]), 1000),
                (1, 0),
            )

    def test_sparse_adapter_fails_closed_at_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_json(Path(directory), "sparse.json", self._sparse_payload())
            artifact = load_reacc_sparse_score_artifact(path)
            changed = chunk_whitespace("src/a.py", "def useful(value):\n    return value + 2\n")[0]
            missing = chunk_whitespace("src/missing.py", "pass\n")[0]

            with self.assertRaises(BaselineArtifactError):
                artifact.score("different query", self.chunks)
            with self.assertRaises(BaselineArtifactError):
                artifact.score(self.query, (changed,))
            with self.assertRaises(BaselineArtifactError):
                artifact.score(self.query, (missing,))
            with self.assertRaises(BaselineArtifactError):
                artifact.score(self.query, (self.chunks[0], self.chunks[0]))
            with self.assertRaises(BaselineArtifactError):
                artifact.score(self.query, self.chunks[:1])

    def test_sparse_adapter_preserves_explicit_tied_order_and_uses_sealed_floor(self) -> None:
        chunks = (*self.chunks, chunk_whitespace("src/c.py", "def third():\n    pass\n")[0])
        payload = self._sparse_payload()
        payload["chunks"] = [chunk_row(chunk) for chunk in chunks]
        payload["queries"] = [
            {
                "query_sha256": sha256_text(self.query),
                "corpus_sha256": reacc_corpus_sha256(chunks),
                "corpus_ordinals": [0, 1, 2],
                "candidate_depth": 1000,
                "actual_returned_count": 2,
                "missing_score_floor": 1.0,
                "returned": [
                    {"rank": 1, "chunk_ordinal": 1, "score": 1.0},
                    {"rank": 2, "chunk_ordinal": 0, "score": 1.0},
                ],
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            artifact = load_reacc_sparse_score_artifact(
                self._write_json(Path(directory), "sparse-ties.json", payload)
            )
            self.assertEqual(artifact.returned_indices(self.query, chunks, 1000), (1, 0))
            self.assertEqual(artifact.score(self.query, chunks), (1.0, 1.0, 1.0))

    def test_sparse_schema_rejects_incomplete_duplicate_and_nonfinite_scores(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mutations: list[tuple[str, dict[str, object]]] = []

            incomplete = self._sparse_payload()
            incomplete["queries"][0]["actual_returned_count"] = 1  # type: ignore[index]
            mutations.append(("incomplete", incomplete))

            duplicate_chunk = self._sparse_payload()
            duplicate_chunk["chunks"].append(copy.deepcopy(duplicate_chunk["chunks"][0]))  # type: ignore[union-attr,index]
            mutations.append(("duplicate-chunk", duplicate_chunk))

            duplicate_query = self._sparse_payload()
            duplicate_query["queries"].append(copy.deepcopy(duplicate_query["queries"][0]))  # type: ignore[union-attr,index]
            mutations.append(("duplicate-query", duplicate_query))

            nonfinite = self._sparse_payload()
            nonfinite["queries"][0]["returned"][0]["score"] = float("nan")  # type: ignore[index]
            mutations.append(("nonfinite", nonfinite))

            wrong_source = self._sparse_payload()
            wrong_source["source_revision"] = "0" * 40
            mutations.append(("wrong-source", wrong_source))

            unknown_field = self._sparse_payload()
            unknown_field["untrusted"] = True
            mutations.append(("unknown-field", unknown_field))

            bad_rank = self._sparse_payload()
            bad_rank["queries"][0]["returned"][1]["rank"] = 3  # type: ignore[index]
            mutations.append(("rank-gap", bad_rank))

            bad_floor = self._sparse_payload()
            bad_floor["queries"][0]["missing_score_floor"] = -1.0  # type: ignore[index]
            mutations.append(("floor", bad_floor))

            bad_order = self._sparse_payload()
            bad_order["queries"][0]["returned"][1]["score"] = 2.0  # type: ignore[index]
            mutations.append(("score-order", bad_order))

            bad_corpus = self._sparse_payload()
            bad_corpus["queries"][0]["corpus_sha256"] = "0" * 64  # type: ignore[index]
            mutations.append(("corpus-hash", bad_corpus))

            bad_depth = self._sparse_payload()
            bad_depth["queries"][0]["candidate_depth"] = 999  # type: ignore[index]
            mutations.append(("candidate-depth", bad_depth))

            for name, payload in mutations:
                with self.subTest(name=name):
                    path = self._write_json(root, f"{name}.json", payload)
                    with self.assertRaises(BaselineArtifactError):
                        load_reacc_sparse_score_artifact(path)

    def test_dense_adapter_retains_eight_scores_and_applies_max(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_json(Path(directory), "dense.json", self._dense_payload())
            artifact = load_reacc_dense_score_artifact(
                path,
                expected_repository_revision=self.repository_revision,
                expected_backend_version="faiss-1.8.0",
                expected_model_revision="hf-commit-deadbeef",
                expected_model_checksum_sha256=self.model_checksum,
            )

            self.assertEqual(artifact.vector_count, 8)
            self.assertEqual(len(artifact.vector_scores(self.query, self.chunks)[0]), 8)
            self.assertEqual(artifact.score(self.query, self.chunks), (0.8, -0.1))
            self.assertEqual(artifact.returned_indices(self.query, self.chunks, 100), (0, 1))
            with self.assertRaises(BaselineArtifactError):
                artifact.returned_indices(self.query, self.chunks, 3)

    def test_dense_adapter_rejects_wrong_vector_width_and_model_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            short = self._dense_payload()
            short["queries"][0]["scores"][0] = [0.0] * 7  # type: ignore[index]
            wrong_model = self._dense_payload()
            wrong_model["model_id"] = "some/other-model"
            nonfinite = self._dense_payload()
            nonfinite["queries"][0]["scores"][0][2] = float("inf")  # type: ignore[index]

            incomplete_hits = self._dense_payload()
            incomplete_hits["queries"][0]["vector_hits"].pop()  # type: ignore[index]
            bad_rank = self._dense_payload()
            bad_rank["queries"][0]["vector_hits"][1]["rank"] = 3  # type: ignore[index]
            bad_order = self._dense_payload()
            hits = bad_order["queries"][0]["vector_hits"]  # type: ignore[index]
            hits[0], hits[1] = hits[1], hits[0]  # type: ignore[index]
            hits[0]["rank"], hits[1]["rank"] = 1, 2  # type: ignore[index]
            bad_corpus = self._dense_payload()
            bad_corpus["queries"][0]["corpus_sha256"] = "0" * 64  # type: ignore[index]
            overused_score = self._dense_payload()
            overused_score["queries"][0]["vector_hits"][-1]["score"] = -0.1  # type: ignore[index]

            for name, payload in (
                ("short", short),
                ("model", wrong_model),
                ("nonfinite", nonfinite),
                ("incomplete-hits", incomplete_hits),
                ("rank-gap", bad_rank),
                ("score-order", bad_order),
                ("corpus-hash", bad_corpus),
                ("overused-score", overused_score),
            ):
                with self.subTest(name=name):
                    path = self._write_json(root, f"{name}.json", payload)
                    with self.assertRaises(BaselineArtifactError):
                        load_reacc_dense_score_artifact(path)

    def test_infercom_adapter_uses_function_body_and_query_code_composite_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_json(Path(directory), "infercom.json", self._infercom_payload())
            artifact = load_infercom_summary_artifact(
                path,
                expected_repository_revision=self.repository_revision,
                expected_model_id="meta-llama/Llama-3-summary",
                expected_model_revision="model-revision-42",
                expected_model_checksum_sha256=self.model_checksum,
            )

            self.assertEqual(artifact.source_revision, INFERCOM_SOURCE_REVISION)
            self.assertEqual(artifact.function_summary(self.function), "Returns the incremented input value.")
            self.assertEqual(
                artifact.summarize_query("task-001", self.query_code),
                "Complete a call to the useful helper.",
            )

            changed_function = FunctionRecord(
                path=self.function.path,
                language=self.function.language,
                qualified_name=self.function.qualified_name,
                name=self.function.name,
                signature=self.function.signature,
                api_evidence=self.function.api_evidence,
                body=self.function.body + "\n# changed",
                start_line=self.function.start_line,
                end_line=self.function.end_line,
                usage_examples=self.function.usage_examples,
                container_headers=self.function.container_headers,
                parser_backend=self.function.parser_backend,
                hcp_candidate=self.function.hcp_candidate,
            )
            with self.assertRaises(BaselineArtifactError):
                artifact.function_summary(changed_function)
            with self.assertRaises(BaselineArtifactError):
                artifact.summarize_query("task-001", self.query_code + " ")

    def test_infercom_rejects_empty_duplicate_invalid_hash_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            empty = self._infercom_payload()
            empty["functions"][0]["summary"] = ""  # type: ignore[index]
            duplicate = self._infercom_payload()
            duplicate["queries"].append(copy.deepcopy(duplicate["queries"][0]))  # type: ignore[union-attr,index]
            invalid_hash = self._infercom_payload()
            invalid_hash["functions"][0]["body_sha256"] = "ABC"  # type: ignore[index]
            wrong_source = self._infercom_payload()
            wrong_source["source_revision"] = "0" * 40

            for name, payload in (
                ("empty", empty),
                ("duplicate", duplicate),
                ("hash", invalid_hash),
                ("source", wrong_source),
            ):
                with self.subTest(name=name):
                    path = self._write_json(root, f"{name}.json", payload)
                    with self.assertRaises(BaselineArtifactError):
                        load_infercom_summary_artifact(path)

            valid_path = self._write_json(root, "valid.json", self._infercom_payload())
            with self.assertRaises(BaselineArtifactError):
                load_infercom_summary_artifact(valid_path, expected_repository_revision="different-revision")

    def test_loader_rejects_duplicate_json_keys_non_json_env_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            duplicate = root / "duplicate.json"
            duplicate.write_text('{"schema":"first","schema":"second"}', encoding="utf-8")
            with self.assertRaises(BaselineArtifactError):
                load_reacc_sparse_score_artifact(duplicate)

            pickle_like = root / "artifact.pkl"
            pickle_like.write_bytes(b"not a trusted format")
            with self.assertRaises(BaselineArtifactError):
                load_reacc_sparse_score_artifact(pickle_like)

            environment = root / ".env"
            environment.write_text(json.dumps(self._sparse_payload()), encoding="utf-8")
            with self.assertRaises(BaselineArtifactError):
                load_reacc_sparse_score_artifact(environment)

            real = self._write_json(root, "real.json", self._sparse_payload())
            link = root / "linked.json"
            link.symlink_to(real)
            with self.assertRaises(BaselineArtifactError):
                load_reacc_sparse_score_artifact(link)


if __name__ == "__main__":
    unittest.main()
