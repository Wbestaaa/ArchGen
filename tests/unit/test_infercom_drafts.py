from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from archgen.infercom_drafts import (  # noqa: E402
    INFERCOM_DRAFT_REPLAY_SCHEMA,
    INFERCOM_SOURCE_REVISION,
    InferComDraftReplayError,
    InferComDraftReplayGenerator,
    draft_prompt_sha256,
    load_infercom_draft_replay_artifact,
)
from archgen.protocols import CodeGenerator  # noqa: E402

PROMPT = "Complete this Python draft:\nvalue = useful("
DRAFT = "useful(value)"


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _payload() -> dict[str, object]:
    return {
        "schema": INFERCOM_DRAFT_REPLAY_SCHEMA,
        "source_revision": INFERCOM_SOURCE_REVISION,
        "entries": [
            {
                "task_id": "task-001",
                "repository": "fixture",
                "repository_revision": "git:abc:source-sha256:" + _digest("repository"),
                "task_hash": _digest("task"),
                "view_hash": _digest("view"),
                "draft_prompt_sha256": draft_prompt_sha256(PROMPT),
                "postprocessed_draft": DRAFT,
                "postprocessed_draft_sha256": _digest(DRAFT),
                "provider_id": "deepseek-official",
                "model_id": "deepseek-v4-pro",
                "generation_parameters": {
                    "max_tokens": 32,
                    "n": 1,
                    "stop": ["```"],
                    "temperature": 0.0,
                    "thinking": {"type": "disabled"},
                    "top_p": 1.0,
                },
                "request_fingerprint": _digest("request"),
                "response_sha256": _digest("raw provider response"),
                "timing": {
                    "wall_seconds": 1.25,
                    "network_seconds": 1.0,
                    "retry_count": 1,
                    "cache_hit": False,
                    "network": True,
                },
                "source": {
                    "run_id": "20260716-run-001",
                    "run_manifest_path": "runs/20260716-run-001/manifest.json",
                    "run_manifest_sha256": _digest("manifest"),
                    "request_ledger_path": "runs/20260716-run-001/request-ledger.jsonl",
                    "request_ledger_sha256": _digest("ledger"),
                    "request_ledger_record_index": 7,
                    "request_ledger_record_sha256": _digest("record"),
                },
            }
        ],
    }


def _write_payload(path: Path, payload: object) -> str:
    raw = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _lookup_arguments(payload: dict[str, object]) -> dict[str, object]:
    entry = payload["entries"][0]  # type: ignore[index]
    assert isinstance(entry, dict)
    return {
        "task_id": entry["task_id"],
        "repository": entry["repository"],
        "repository_revision": entry["repository_revision"],
        "task_hash": entry["task_hash"],
        "view_hash": entry["view_hash"],
        "draft_prompt_sha256": entry["draft_prompt_sha256"],
        "expected_provider_id": entry["provider_id"],
        "expected_model_id": entry["model_id"],
        "expected_generation_parameters": entry["generation_parameters"],
    }


class InferComDraftReplayTests(unittest.TestCase):
    def test_load_exact_lookup_and_network_free_generator(self) -> None:
        payload = _payload()
        with tempfile.TemporaryDirectory() as directory:
            artifact_path = Path(directory) / "drafts.json"
            seal = _write_payload(artifact_path, payload)
            artifact = load_infercom_draft_replay_artifact(
                artifact_path,
                expected_artifact_sha256=seal,
            )

        entry = artifact.entry(**_lookup_arguments(payload))  # type: ignore[arg-type]
        self.assertEqual(entry.postprocessed_draft, DRAFT)
        self.assertEqual(entry.source.request_ledger_record_index, 7)
        self.assertEqual(entry.timing.retry_count, 1)
        with self.assertRaises(TypeError):
            entry.generation_parameters["temperature"] = 0.5  # type: ignore[index]

        generator = InferComDraftReplayGenerator(artifact, **_lookup_arguments(payload))  # type: ignore[arg-type]
        self.assertIsInstance(generator, CodeGenerator)
        result = generator.generate(
            PROMPT,
            request_metadata={
                "task_id": "task-001",
                "method": "InferCom+ArchGen",
                "stage": "draft",
                "repository": "fixture",
                "view_hash": _digest("view"),
                "repetition": 2,
            },
        )
        self.assertEqual(result, DRAFT)
        diagnostics = generator.consume_diagnostics()
        self.assertEqual(
            {key: diagnostics[key] for key in ("cache_hit", "network", "retry_count", "replay")},
            {"cache_hit": True, "network": False, "retry_count": 0, "replay": True},
        )
        self.assertEqual(diagnostics["original"]["wall_seconds"], 1.25)
        self.assertEqual(generator.consume_diagnostics(), {})

    def test_whole_file_seal_and_every_lookup_dimension_fail_closed(self) -> None:
        payload = _payload()
        with tempfile.TemporaryDirectory() as directory:
            artifact_path = Path(directory) / "drafts.json"
            seal = _write_payload(artifact_path, payload)
            with self.assertRaisesRegex(InferComDraftReplayError, "seal"):
                load_infercom_draft_replay_artifact(
                    artifact_path,
                    expected_artifact_sha256=_digest("wrong file"),
                )
            artifact = load_infercom_draft_replay_artifact(
                artifact_path,
                expected_artifact_sha256=seal,
            )

        base = _lookup_arguments(payload)
        replacements: dict[str, object] = {
            "task_id": "task-002",
            "repository": "other",
            "repository_revision": "git:other",
            "task_hash": _digest("other-task"),
            "view_hash": _digest("other-view"),
            "draft_prompt_sha256": _digest("other-prompt"),
            "expected_provider_id": "other-provider",
            "expected_model_id": "other-model",
            "expected_generation_parameters": {"temperature": 0.5},
        }
        for field, replacement in replacements.items():
            with self.subTest(field=field), self.assertRaises(InferComDraftReplayError):
                arguments = dict(base)
                arguments[field] = replacement
                artifact.entry(**arguments)  # type: ignore[arg-type]

    def test_generator_rejects_changed_prompt_or_task_metadata(self) -> None:
        payload = _payload()
        with tempfile.TemporaryDirectory() as directory:
            artifact_path = Path(directory) / "drafts.json"
            seal = _write_payload(artifact_path, payload)
            artifact = load_infercom_draft_replay_artifact(
                artifact_path,
                expected_artifact_sha256=seal,
            )
        generator = InferComDraftReplayGenerator(artifact, **_lookup_arguments(payload))  # type: ignore[arg-type]

        invalid_calls = (
            (PROMPT + " ", {"task_id": "task-001", "stage": "draft"}),
            (PROMPT, None),
            (PROMPT, {"task_id": "task-002", "stage": "draft"}),
            (PROMPT, {"task_id": "task-001", "stage": "final"}),
            (PROMPT, {"task_id": "task-001", "stage": "draft", "view_hash": _digest("wrong")}),
            (PROMPT, {"task_id": "task-001", "stage": "draft", "method": "ReACC"}),
            (PROMPT, {"task_id": "task-001", "stage": "draft", "groundtruth": "canary"}),
        )
        for prompt, metadata in invalid_calls:
            with self.subTest(prompt=prompt, metadata=metadata), self.assertRaises(InferComDraftReplayError):
                generator.generate(prompt, request_metadata=metadata)

    def test_strict_json_duplicate_nonfinite_utf8_symlink_and_size_guards(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            duplicate = root / "duplicate.json"
            duplicate.write_text('{"schema":"one","schema":"two"}', encoding="utf-8")
            with self.assertRaisesRegex(InferComDraftReplayError, "duplicate"):
                load_infercom_draft_replay_artifact(
                    duplicate,
                    expected_artifact_sha256=_digest("irrelevant"),
                )

            nonfinite = root / "nonfinite.json"
            nonfinite.write_text('{"value":1e999}', encoding="utf-8")
            with self.assertRaisesRegex(InferComDraftReplayError, "non-finite"):
                load_infercom_draft_replay_artifact(
                    nonfinite,
                    expected_artifact_sha256=_digest("irrelevant"),
                )

            invalid_utf8 = root / "invalid.json"
            invalid_utf8.write_bytes(b"\xff")
            with self.assertRaisesRegex(InferComDraftReplayError, "UTF-8"):
                load_infercom_draft_replay_artifact(
                    invalid_utf8,
                    expected_artifact_sha256=_digest("irrelevant"),
                )

            real = root / "real.json"
            real.write_text("{}", encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(real)
            with self.assertRaisesRegex(InferComDraftReplayError, "symbolic"):
                load_infercom_draft_replay_artifact(
                    link,
                    expected_artifact_sha256=_digest("irrelevant"),
                )

            wrong_suffix = root / "drafts.jsonl"
            wrong_suffix.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(InferComDraftReplayError, "suffix"):
                load_infercom_draft_replay_artifact(
                    wrong_suffix,
                    expected_artifact_sha256=_digest("irrelevant"),
                )

            oversized = root / "oversized.json"
            oversized.write_text("{}", encoding="utf-8")
            with mock.patch("archgen.infercom_drafts._MAX_ARTIFACT_BYTES", 1):
                with self.assertRaisesRegex(InferComDraftReplayError, "size"):
                    load_infercom_draft_replay_artifact(
                        oversized,
                        expected_artifact_sha256=_digest("irrelevant"),
                    )

            environment = root / ".env.drafts.json"
            environment.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(InferComDraftReplayError, "environment"):
                load_infercom_draft_replay_artifact(
                    environment,
                    expected_artifact_sha256=_digest("irrelevant"),
                )

    def test_schema_content_timing_provenance_and_identity_invariants(self) -> None:
        base = _payload()
        mutations: list[tuple[str, dict[str, object]]] = []

        unknown = copy.deepcopy(base)
        unknown["unexpected"] = True
        mutations.append(("unknown", unknown))

        draft_mismatch = copy.deepcopy(base)
        draft_mismatch["entries"][0]["postprocessed_draft_sha256"] = _digest("wrong")  # type: ignore[index]
        mutations.append(("draft mismatch", draft_mismatch))

        bad_timing = copy.deepcopy(base)
        bad_timing["entries"][0]["timing"]["network_seconds"] = 2.0  # type: ignore[index]
        mutations.append(("bad timing", bad_timing))

        ambiguous_timing = copy.deepcopy(base)
        ambiguous_timing["entries"][0]["timing"]["cache_hit"] = True  # type: ignore[index]
        mutations.append(("ambiguous timing", ambiguous_timing))

        traversal = copy.deepcopy(base)
        traversal["entries"][0]["source"]["run_manifest_path"] = "../manifest.json"  # type: ignore[index]
        mutations.append(("traversal", traversal))

        duplicate = copy.deepcopy(base)
        duplicate_entries = duplicate["entries"]
        assert isinstance(duplicate_entries, list)
        duplicate_entries.append(copy.deepcopy(duplicate_entries[0]))
        mutations.append(("duplicate identity", duplicate))

        unsorted = copy.deepcopy(base)
        unsorted_entries = unsorted["entries"]
        assert isinstance(unsorted_entries, list)
        earlier = copy.deepcopy(unsorted_entries[0])
        assert isinstance(earlier, dict)
        earlier["repository"] = "aaa"
        unsorted_entries.append(earlier)
        mutations.append(("canonical order", unsorted))

        invalid_parameter = copy.deepcopy(base)
        invalid_parameter["entries"][0]["generation_parameters"]["bad"] = "\ud800"  # type: ignore[index]
        mutations.append(("invalid unicode parameter", invalid_parameter))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, payload in mutations:
                with self.subTest(name=name):
                    path = root / f"{name.replace(' ', '-')}.json"
                    seal = _write_payload(path, payload)
                    with self.assertRaises(InferComDraftReplayError):
                        load_infercom_draft_replay_artifact(
                            path,
                            expected_artifact_sha256=seal,
                        )

    def test_cached_source_measurement_is_accepted_but_replay_remains_distinct(self) -> None:
        payload = _payload()
        timing = payload["entries"][0]["timing"]  # type: ignore[index]
        assert isinstance(timing, dict)
        timing.update(
            {
                "wall_seconds": 0.001,
                "network_seconds": 0,
                "retry_count": 0,
                "cache_hit": True,
                "network": False,
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cached.json"
            seal = _write_payload(path, payload)
            artifact = load_infercom_draft_replay_artifact(path, expected_artifact_sha256=seal)
        generator = InferComDraftReplayGenerator(artifact, **_lookup_arguments(payload))  # type: ignore[arg-type]
        self.assertEqual(
            generator.generate(PROMPT, request_metadata={"task_id": "task-001", "stage": "draft"}),
            DRAFT,
        )
        self.assertTrue(generator.consume_diagnostics()["original"]["cache_hit"])


if __name__ == "__main__":
    unittest.main()
