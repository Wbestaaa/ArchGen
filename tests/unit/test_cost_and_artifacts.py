from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from archgen.artifacts import ArtifactStore, ImmutableArtifactError, RequestLedger, sha256_resolved_tree
from archgen.config import DeepSeekConfig
from archgen.models import (
    AmbiguousRequestError,
    CostGuard,
    CostLimitExceeded,
    DeepSeekGenerator,
    OpenAITextEmbedder,
    ResponseValidationError,
)


class _Counter:
    approximate = False

    @staticmethod
    def count(text: str) -> int:
        return len(text.split())

    @staticmethod
    def count_chat_prompt(text: str) -> int:
        return len(text.split()) + 4


class _ExplodingCounter:
    def count(self, text: str) -> int:
        del text
        raise AssertionError("DeepSeek tokenizer must not be used for HCP embedding billing")


class _Completions:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = outcomes
        self.calls = 0

    def create(self, **kwargs: object) -> object:
        del kwargs
        outcome = self.outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _Embeddings:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = outcomes
        self.calls = 0

    def create(self, **kwargs: object) -> object:
        del kwargs
        outcome = self.outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _response(content: str = "pass") -> object:
    return SimpleNamespace(
        model="deepseek-v4-pro",
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=7, completion_tokens=1),
    )


class _FailingSuccessLedger:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    @staticmethod
    def successful(request_fingerprint: str) -> None:
        del request_fingerprint
        return None

    @staticmethod
    def unresolved(request_fingerprint: str) -> bool:
        del request_fingerprint
        return False

    def append(self, record: dict[str, object]) -> None:
        self.records.append(dict(record))
        if record["status"] == "success":
            raise OSError("simulated durable-write failure")


class CostAndArtifactTests(unittest.TestCase):
    def test_hcp_embedding_billing_uses_ada_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fake_encoding = SimpleNamespace(
                encode=lambda text, disallowed_special=(): list(range(len(text))),
            )
            fake_tiktoken = SimpleNamespace(
                encoding_for_model=lambda model_id: (
                    fake_encoding
                    if model_id == "text-embedding-ada-002"
                    else (_ for _ in ()).throw(KeyError(model_id))
                )
            )
            embedder = OpenAITextEmbedder(
                model_id="text-embedding-ada-002",
                api_key_env="HCP_EMBEDDING_API_KEY",
                ledger=RequestLedger(Path(temporary) / "requests.jsonl"),
                cost_guard=CostGuard(1.0),
                token_counter=_ExplodingCounter(),  # type: ignore[arg-type]
                cost_per_million_tokens=0.1,
                no_api=True,
            )
            with patch.dict(sys.modules, {"tiktoken": fake_tiktoken}):
                self.assertEqual(embedder._billing_tokens(["abc", "de"]), 5)

    def test_cost_guard_rejects_non_finite_values_and_restores_spend(self) -> None:
        for invalid in (math.nan, math.inf, -math.inf, -1.0):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                CostGuard(invalid)
        guard = CostGuard(1.0)
        guard.restore(0.25)
        guard.reserve(0.5)
        guard.reconcile(0.5, 0.1)
        self.assertAlmostEqual(guard.committed_usd, 0.35)
        for operation in (guard.reserve, guard.restore):
            with self.subTest(operation=operation.__name__), self.assertRaises(ValueError):
                operation(math.nan)
        with self.assertRaises(CostLimitExceeded):
            guard.restore(1.01)
        with self.assertRaises(ValueError):
            guard.reconcile(0.1, math.inf)

    def test_request_ledger_reconstructs_attempt_cost_and_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "requests.jsonl"
            ledger = RequestLedger(path)
            ledger.append(
                {
                    "request_fingerprint": "request-a",
                    "status": "started",
                    "attempt": 1,
                    "reserved_cost_usd": 0.3,
                }
            )
            ledger.append(
                {
                    "request_fingerprint": "request-a",
                    "status": "failure",
                    "attempt": 1,
                }
            )
            ledger.append(
                {
                    "request_fingerprint": "request-a",
                    "status": "started",
                    "attempt": 2,
                    "reserved_cost_usd": 0.3,
                }
            )
            ledger.append(
                {
                    "request_fingerprint": "request-a",
                    "status": "success",
                    "attempt": 2,
                    "estimated_cost_usd": 0.05,
                    "response": "ok",
                }
            )
            ledger.append(
                {
                    "request_fingerprint": "request-b",
                    "status": "started",
                    "attempt": 1,
                    "reserved_cost_usd": 0.2,
                }
            )
            self.assertTrue(ledger.unresolved("request-b"))
            self.assertAlmostEqual(ledger.committed_cost_usd(), 0.55)
            with path.open("ab") as handle:
                handle.write(b'{"truncated":')
            resumed = RequestLedger(path)
            self.assertTrue(resumed.unresolved("request-b"))
            self.assertAlmostEqual(resumed.committed_cost_usd(), 0.55)

    def test_deepseek_reserves_each_network_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            ledger = RequestLedger(Path(temporary) / "requests.jsonl")
            guard = CostGuard(1.0)
            generator = DeepSeekGenerator(
                DeepSeekConfig(max_retries=1, retry_min_seconds=0.001, retry_max_seconds=0.001),
                _Counter(),  # type: ignore[arg-type]
                ledger=ledger,
                cost_guard=guard,
                no_api=False,
            )
            completions = _Completions([RuntimeError("transient"), _response()])
            generator._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
            with patch("archgen.models.time.sleep", return_value=None):
                self.assertEqual(generator.generate("complete this"), "pass")
            records = [json.loads(line) for line in ledger.path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["status"] for row in records], ["started", "failure", "started", "success"])
            self.assertEqual(completions.calls, 2)
            # The first possibly billed failed attempt remains conservatively
            # committed; only the successful reservation is reconciled.
            self.assertGreater(guard.committed_usd, records[-1]["estimated_cost_usd"])

    def test_deepseek_rejects_provider_model_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            ledger = RequestLedger(Path(temporary) / "requests.jsonl")
            generator = DeepSeekGenerator(
                DeepSeekConfig(max_retries=3),
                _Counter(),  # type: ignore[arg-type]
                ledger=ledger,
                cost_guard=CostGuard(1.0),
                no_api=False,
            )
            response = _response()
            response.model = "different-model"  # type: ignore[attr-defined]
            completions = _Completions([response, response, response, response])
            generator._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
            with self.assertRaisesRegex(ResponseValidationError, "different model identity"):
                generator.generate("complete this")
            self.assertEqual(completions.calls, 1)

    def test_hcp_embedding_retries_with_ledger_and_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            ledger = RequestLedger(Path(temporary) / "requests.jsonl")
            guard = CostGuard(1.0)
            embedder = OpenAITextEmbedder(
                model_id="text-embedding-ada-002",
                api_key_env="HCP_EMBEDDING_API_KEY",
                ledger=ledger,
                cost_guard=guard,
                token_counter=_ExplodingCounter(),  # type: ignore[arg-type]
                cost_per_million_tokens=0.1,
                no_api=False,
                max_retries=1,
                retry_min_seconds=0.001,
                retry_max_seconds=0.001,
            )
            embeddings = _Embeddings(
                [
                    RuntimeError("rate limited"),
                    SimpleNamespace(
                        model="text-embedding-ada-002",
                        data=[SimpleNamespace(embedding=[1.0, 0.0])],
                    ),
                ]
            )
            embedder._client = SimpleNamespace(embeddings=embeddings)
            with (
                patch.dict(os.environ, {"HCP_EMBEDDING_API_KEY": "test"}),
                patch.object(embedder, "_billing_tokens", return_value=5),
                patch("archgen.models.time.sleep", return_value=None),
            ):
                self.assertEqual(embedder.embed(["query"]), [[1.0, 0.0]])
            rows = [json.loads(line) for line in ledger.path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["status"] for row in rows], ["started", "failure", "started", "success"])
            self.assertEqual(embedder.consume_diagnostics()["retry_count"], 1)
            self.assertEqual(embeddings.calls, 2)

    def test_hcp_embedding_rejects_malformed_vectors(self) -> None:
        invalid = (
            ([], "wrong vector count"),
            ([[]], "empty vector"),
            ([[math.nan]], "non-finite vector"),
            ([[1.0], [1.0, 2.0]], "inconsistent dimensions"),
        )
        for vectors, message in invalid:
            expected_count = 2 if len(vectors) == 2 else 1
            with self.subTest(vectors=vectors), self.assertRaisesRegex(ResponseValidationError, message):
                OpenAITextEmbedder._validated_vectors(vectors, expected_count=expected_count)

    def test_hcp_embedding_rejects_provider_model_mismatch_without_retrying_success(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            ledger = RequestLedger(Path(temporary) / "requests.jsonl")
            embedder = OpenAITextEmbedder(
                model_id="text-embedding-ada-002",
                api_key_env="HCP_EMBEDDING_API_KEY",
                ledger=ledger,
                cost_guard=CostGuard(1.0),
                token_counter=_ExplodingCounter(),  # type: ignore[arg-type]
                cost_per_million_tokens=0.1,
                no_api=False,
                max_retries=3,
            )
            malformed_response = SimpleNamespace(
                model="different-model",
                data=[SimpleNamespace(embedding=[1.0, 0.0])],
            )
            embeddings = _Embeddings([malformed_response] * 4)
            embedder._client = SimpleNamespace(embeddings=embeddings)
            with (
                patch.dict(os.environ, {"HCP_EMBEDDING_API_KEY": "test"}),
                patch.object(embedder, "_billing_tokens", return_value=5),
                self.assertRaisesRegex(ResponseValidationError, "different model identity"),
            ):
                embedder.embed(["query"])
            self.assertEqual(embeddings.calls, 1)

    def test_success_persistence_failure_is_never_retried(self) -> None:
        ledger = _FailingSuccessLedger()
        generator = DeepSeekGenerator(
            DeepSeekConfig(max_retries=3),
            _Counter(),  # type: ignore[arg-type]
            ledger=ledger,  # type: ignore[arg-type]
            cost_guard=CostGuard(1.0),
            no_api=False,
        )
        completions = _Completions([_response(), _response()])
        generator._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        with self.assertRaisesRegex(OSError, "durable-write"):
            generator.generate("complete this")
        self.assertEqual(completions.calls, 1)

    def test_unresolved_request_never_calls_provider(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            ledger = RequestLedger(Path(temporary) / "requests.jsonl")
            generator = DeepSeekGenerator(
                DeepSeekConfig(),
                _Counter(),  # type: ignore[arg-type]
                ledger=ledger,
                cost_guard=CostGuard(1.0),
                no_api=False,
            )
            metadata = {"task_id": "one"}
            from archgen.artifacts import fingerprint

            request_fingerprint = fingerprint(
                generator.model_id,
                "complete this",
                metadata,
                {"temperature": 0.0, "top_p": 1.0, "max_tokens": 32, "thinking": "disabled"},
            )
            ledger.append(
                {
                    "request_fingerprint": request_fingerprint,
                    "status": "started",
                    "attempt": 1,
                    "reserved_cost_usd": 0.1,
                }
            )
            completions = _Completions([_response()])
            generator._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
            with self.assertRaises(AmbiguousRequestError):
                generator.generate("complete this", request_metadata=metadata)
            self.assertEqual(completions.calls, 0)

    def test_artifact_publication_never_clobbers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ArtifactStore(root, provenance={"run_id": "run-one"})
            store.write_json("artifact.json", {"value": 1})
            before = (root / "artifact.json").read_bytes()
            with self.assertRaises(ImmutableArtifactError):
                store.write_json("artifact.json", {"value": 2})
            self.assertEqual((root / "artifact.json").read_bytes(), before)

    def test_artifact_publication_repairs_exact_crash_window_idempotently(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ArtifactStore(root, provenance={"run_id": "run-one"})
            target = root / "artifact.json"
            target.write_text('{\n  "value": 1\n}\n', encoding="utf-8")
            store.write_json("artifact.json", {"value": 1})
            sidecar = target.with_suffix(".json.provenance.json")
            self.assertTrue(sidecar.is_file())
            before = sidecar.read_bytes()
            store.write_json("artifact.json", {"value": 1})
            self.assertEqual(sidecar.read_bytes(), before)

    def test_resolved_snapshot_hash_allows_contained_file_links_and_rejects_escape(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / "model"
            snapshot = cache / "snapshots" / "revision"
            blob = cache / "blobs" / "weight"
            snapshot.mkdir(parents=True)
            blob.parent.mkdir(parents=True)
            blob.write_bytes(b"locked")
            (snapshot / "weight").symlink_to(blob)
            assert sha256_resolved_tree(snapshot, containment_root=cache) is not None

            outside = root / "outside"
            outside.write_bytes(b"untrusted")
            (snapshot / "escape").symlink_to(outside)
            assert sha256_resolved_tree(snapshot, containment_root=cache) is None


if __name__ == "__main__":
    unittest.main()
