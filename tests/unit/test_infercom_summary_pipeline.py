from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from archgen.baseline_artifacts import INFERCOM_SOURCE_REVISION
from archgen.datasets import load_crosscodeeval
from archgen.infercom_drafts import (
    INFERCOM_DRAFT_REPLAY_SCHEMA,
    InferComDraftEntry,
    InferComDraftSource,
    InferComDraftTiming,
    draft_prompt_sha256,
)
from archgen.infercom_summary_pipeline import (
    INFERCOM_SUMMARY_RAW_RESULTS_SCHEMA,
    InferComSummaryPipelineError,
    build_infercom_summary_input_pack,
    build_infercom_summary_task_input,
    canonical_json_bytes,
    convert_infercom_summary_results,
    infercom_task_hash,
    load_strict_json_object,
    sha256_text,
    validate_infercom_summary_input_pack,
    validate_infercom_summary_raw_results,
)
from archgen.prompts import build_draft_prompt
from archgen.reacc_input_pack import ReACCCandidateScopeEntry
from archgen.task_view import SharedSafeRepository, TaskVisibleRepository
from archgen.types import ArchGenMode, CompletionTask

ROOT = Path(__file__).resolve().parents[2]
PROMPT_TEMPLATE_PATH = ROOT / "utils" / "InferCom-official" / "utils" / "python.prompt"
if not PROMPT_TEMPLATE_PATH.is_file():
    pytest.skip(
        "requires the pinned external InferCom checkout under utils/InferCom-official",
        allow_module_level=True,
    )
PROMPT_TEMPLATE = PROMPT_TEMPLATE_PATH.read_text(encoding="utf-8")


def _converter_module():
    path = ROOT / "scripts" / "convert_infercom_summary_results.py"
    specification = importlib.util.spec_from_file_location("_archgen_infercom_converter_test", path)
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _task() -> CompletionTask:
    return CompletionTask(
        task_id="task-001",
        repository="fixture-repo",
        language="python",
        file_path="pkg/current.py",
        prefix="def target():\n    return ",
        cursor_prefix="def target():\n    return ",
        cursor_line=2,
        metadata={"context_start_lineno": 0},
    )


def _view(root: Path, task: CompletionTask) -> TaskVisibleRepository:
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "current.py").write_text(
        task.prefix + "TARGET_SUFFIX_CANARY\n",
        encoding="utf-8",
    )
    (root / "api.py").write_text(
        "def useful(value: int) -> int:\n    return value + 1\n",
        encoding="utf-8",
    )
    base = SharedSafeRepository(
        root,
        repository=task.repository,
        language="python",
        opaque_paths=(task.file_path,),
    )
    return TaskVisibleRepository(base, task)


def _draft(task: CompletionTask, view: TaskVisibleRepository) -> InferComDraftEntry:
    draft = "useful(1)"
    return InferComDraftEntry(
        task_id=task.task_id,
        repository=task.repository,
        repository_revision=view.revision().revision,
        task_hash=infercom_task_hash(task),
        view_hash=view.view_hash(),
        draft_prompt_sha256=draft_prompt_sha256(build_draft_prompt(task)),
        postprocessed_draft=draft,
        postprocessed_draft_sha256=sha256_text(draft),
        provider_id="deepseek-official",
        model_id="deepseek-v4-pro",
        generation_parameters={"temperature": 0.0},
        request_fingerprint=sha256_text("request"),
        response_sha256=sha256_text("response"),
        timing=InferComDraftTiming(
            wall_seconds=1.0,
            network_seconds=0.8,
            retry_count=0,
            cache_hit=False,
            network=True,
        ),
        source=InferComDraftSource(
            run_id="stage-001",
            run_manifest_path="runs/stage-001/manifest.json",
            run_manifest_sha256=sha256_text("manifest"),
            request_ledger_path="runs/stage-001/request-ledger.jsonl",
            request_ledger_sha256=sha256_text("ledger"),
            request_ledger_record_index=0,
            request_ledger_record_sha256=sha256_text("record"),
        ),
    )


def _pack(root: Path, *, with_scope: bool = False) -> dict[str, object]:
    task = _task()
    view = _view(root, task)
    scope = None
    if with_scope:
        scope = ReACCCandidateScopeEntry(
            repository=task.repository,
            task_id=task.task_id,
            repository_revision=view.revision().revision,
            view_hash=view.view_hash(),
            mode=ArchGenMode.SCOPE_INTENT,
            current_module_id="module-1",
            intent="call the useful helper",
            external_budget=1,
            allowed_files=("api.py",),
        )
    row = build_infercom_summary_task_input(
        task,
        view,
        _draft(task, view),
        candidate_scope=scope,
    )
    return build_infercom_summary_input_pack(
        [row],
        mode="fixture",
        dataset_name="crosscodeeval-fixture",
        dataset_source_revision="fixture-v1",
        dataset_sha256=sha256_text("dataset"),
        expected_task_count=1,
        draft_artifact_sha256=sha256_text("draft-artifact"),
        prompt_template=PROMPT_TEMPLATE,
        candidate_scope_manifest_sha256=(sha256_text("scope") if with_scope else None),
    )


def _raw(pack: dict[str, object]) -> dict[str, object]:
    pack_bytes = canonical_json_bytes(pack)
    result_tasks: list[dict[str, object]] = []
    for packed in pack["tasks"]:  # type: ignore[index,union-attr]
        result_tasks.append(
            {
                "repository": packed["repository"],
                "task_id": packed["task_id"],
                "repository_revision": packed["repository_revision"],
                "task_hash": packed["task_hash"],
                "view_hash": packed["view_hash"],
                "functions": [
                    {
                        "ordinal": row["ordinal"],
                        "input_id": row["input_id"],
                        "function_id": row["function_id"],
                        "body_sha256": row["body_sha256"],
                        "response": "Summary: Adds one to the supplied value.",
                        "response_sha256": sha256_text("Summary: Adds one to the supplied value."),
                    }
                    for row in packed["functions"]
                ],
                "queries": [
                    {
                        "ordinal": row["ordinal"],
                        "input_id": row["input_id"],
                        "task_id": row["task_id"],
                        "code_sha256": row["code_sha256"],
                        "response": "Here is the summary: Calls the useful helper.",
                        "response_sha256": sha256_text("Here is the summary: Calls the useful helper."),
                    }
                    for row in packed["queries"]
                ],
            }
        )
    return {
        "schema": INFERCOM_SUMMARY_RAW_RESULTS_SCHEMA,
        "source_revision": "423e8c63ce16ca7122f27bc8a03659b4ccfa268d",
        "input_pack_sha256": hashlib.sha256(pack_bytes).hexdigest(),
        "mode": pack["mode"],
        "model": {
            "model_id": "meta-llama/Meta-Llama-3-8B-Instruct",
            "model_revision": "revision-001",
            "model_checksum_sha256": sha256_text("model"),
        },
        "backend": {
            "backend_id": "transformers-generate",
            "backend_version": "4.52.0",
            "backend_config_sha256": sha256_text("backend-config"),
        },
        "tasks": result_tasks,
    }


def test_build_pack_excludes_target_and_binds_exact_fsr_queries(tmp_path: Path) -> None:
    pack = _pack(tmp_path, with_scope=True)
    validate_infercom_summary_input_pack(pack)
    task = pack["tasks"][0]  # type: ignore[index]
    assert [row["path"] for row in task["functions"]] == ["api.py"]
    assert "TARGET_SUFFIX_CANARY" not in json.dumps(pack)
    assert task["target_exclusion_audit"]["current_target_in_loaded_function_shards"] is False
    assert [row["roles"] for row in task["queries"]] == [["baseline"], ["archgen"]]
    assert task["queries"][0]["code_sha256"] != task["queries"][1]["code_sha256"]


def test_raw_conversion_is_exact_ordered_and_officially_postprocessed(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    raw = _raw(pack)
    pack_sha = hashlib.sha256(canonical_json_bytes(pack)).hexdigest()
    raw_sha = hashlib.sha256(canonical_json_bytes(raw)).hexdigest()
    validate_infercom_summary_raw_results(raw, pack, input_pack_sha256=pack_sha)
    artifacts, manifest = convert_infercom_summary_results(
        pack,
        raw,
        input_pack_sha256=pack_sha,
        raw_results_sha256=raw_sha,
    )
    assert artifacts[0]["schema"] == "archgen.infercom.summaries/v1"
    assert artifacts[0]["functions"][0]["summary"] == "adds one to the supplied value."
    assert artifacts[0]["queries"][0]["summary"] == "calls the useful helper."
    assert manifest["backend"] == raw["backend"]
    assert manifest["tasks"][0]["artifact_sha256"] == hashlib.sha256(canonical_json_bytes(artifacts[0])).hexdigest()


def test_interchange_payloads_match_published_json_schemas(tmp_path: Path) -> None:
    if importlib.util.find_spec("jsonschema") is None:
        pytest.skip("jsonschema is optional")
    from jsonschema import Draft202012Validator

    pack = _pack(tmp_path)
    raw = _raw(pack)
    artifacts, manifest = convert_infercom_summary_results(
        pack,
        raw,
        input_pack_sha256=hashlib.sha256(canonical_json_bytes(pack)).hexdigest(),
        raw_results_sha256=hashlib.sha256(canonical_json_bytes(raw)).hexdigest(),
    )
    del artifacts
    cases = (
        ("infercom_summary_input_pack.schema.json", pack),
        ("infercom_summary_raw_results.schema.json", raw),
        ("infercom_summary_conversion_manifest.schema.json", manifest),
    )
    for filename, payload in cases:
        schema = json.loads((ROOT / "artifacts" / "baselines" / filename).read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(payload)


@pytest.mark.parametrize(
    "mutation",
    (
        lambda pack: pack["tasks"][0]["functions"][0].__setitem__("body_sha256", "0" * 64),
        lambda pack: pack["tasks"][0]["queries"][0].__setitem__("code", "changed"),
        lambda pack: pack["tasks"][0]["target_exclusion_audit"]["candidate_paths_before_load"].append("pkg/current.py"),
    ),
)
def test_pack_rejects_content_query_and_target_tampering(tmp_path: Path, mutation: object) -> None:
    pack = copy.deepcopy(_pack(tmp_path))
    mutation(pack)  # type: ignore[operator]
    with pytest.raises(InferComSummaryPipelineError):
        validate_infercom_summary_input_pack(pack)


def test_raw_rejects_missing_reordered_and_wrong_identity(tmp_path: Path) -> None:
    pack = _pack(tmp_path, with_scope=True)
    pack_sha = hashlib.sha256(canonical_json_bytes(pack)).hexdigest()
    for mutate in (
        lambda raw: raw["tasks"][0]["queries"].pop(),
        lambda raw: raw["tasks"][0]["queries"].reverse(),
        lambda raw: raw["tasks"][0].__setitem__("view_hash", "0" * 64),
    ):
        raw = _raw(pack)
        mutate(raw)
        with pytest.raises(InferComSummaryPipelineError):
            validate_infercom_summary_raw_results(raw, pack, input_pack_sha256=pack_sha)


def test_strict_json_loader_rejects_duplicate_nan_env_and_symlink(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schema":"one","schema":"two"}', encoding="utf-8")
    nonfinite = tmp_path / "nan.json"
    nonfinite.write_text('{"value":NaN}', encoding="utf-8")
    env = tmp_path / ".env.json"
    env.write_text("{}", encoding="utf-8")
    target = tmp_path / "target.json"
    target.write_text("{}", encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    for path in (duplicate, nonfinite, env, link):
        with pytest.raises(InferComSummaryPipelineError):
            load_strict_json_object(path)


def test_conversion_cli_publishes_once_and_requires_explicit_fixture_mode(tmp_path: Path) -> None:
    pack = _pack(tmp_path / "repository")
    raw = _raw(pack)
    pack_bytes = canonical_json_bytes(pack)
    raw_bytes = canonical_json_bytes(raw)
    pack_path = tmp_path / "pack.json"
    raw_path = tmp_path / "raw.json"
    pack_path.write_bytes(pack_bytes)
    raw_path.write_bytes(raw_bytes)
    output = tmp_path / "converted"
    output.mkdir()
    (output / "draft-replay.json").write_text("sealed draft remains untouched\n", encoding="utf-8")
    command = [
        sys.executable,
        str(ROOT / "scripts" / "convert_infercom_summary_results.py"),
        "--input-pack",
        str(pack_path),
        "--input-pack-sha256",
        hashlib.sha256(pack_bytes).hexdigest(),
        "--raw-results",
        str(raw_path),
        "--raw-results-sha256",
        hashlib.sha256(raw_bytes).hexdigest(),
        "--output-dir",
        str(output),
        "--expected-model-id",
        "meta-llama/Meta-Llama-3-8B-Instruct",
        "--expected-model-revision",
        "revision-001",
        "--expected-model-checksum-sha256",
        sha256_text("model"),
        "--expected-backend-id",
        "transformers-generate",
        "--expected-backend-version",
        "4.52.0",
        "--expected-backend-config-sha256",
        sha256_text("backend-config"),
        "--fixture-mode",
        "--no-api",
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert (output / "fixture-repo" / "task-001.summaries.json").is_file()
    assert (output / "conversion-manifest.json").is_file()
    assert (output / "draft-replay.json").read_text(encoding="utf-8") == "sealed draft remains untouched\n"
    assert subprocess.run(command, check=False, capture_output=True).returncode == 1

    summary = output / "fixture-repo" / "task-001.summaries.json"
    summary_before = summary.read_bytes()
    manifest = output / "conversion-manifest.json"
    manifest.unlink()
    repaired = subprocess.run(command, check=False, capture_output=True, text=True)
    assert repaired.returncode == 0, repaired.stderr
    assert summary.read_bytes() == summary_before
    assert manifest.is_file()

    manifest.unlink()
    drifted = b"user-owned-drift\n"
    summary.write_bytes(drifted)
    mismatch = subprocess.run(command, check=False, capture_output=True, text=True)
    assert mismatch.returncode == 1
    assert summary.read_bytes() == drifted
    assert not manifest.exists()

    missing_fixture = command.copy()
    missing_fixture.remove("--fixture-mode")
    missing_fixture[missing_fixture.index(str(output))] = str(tmp_path / "without-fixture-flag")
    assert subprocess.run(missing_fixture, check=False, capture_output=True).returncode == 1


def test_conversion_manifest_is_not_committed_after_precommit_output_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _converter_module()
    staging = tmp_path / "staging"
    data = staging / "repo" / "task.summaries.json"
    marker = staging / "conversion-manifest.json"
    data.parent.mkdir(parents=True)
    data.write_bytes(b"sealed-summary\n")
    marker.write_bytes(b"sealed-manifest\n")
    output = tmp_path / "output"
    data_destination = output / "repo" / "task.summaries.json"
    original_link = module.os.link

    def link_then_tamper(source: Path, destination: Path) -> None:
        original_link(source, destination)
        if destination == data_destination:
            destination.unlink()
            destination.write_bytes(b"drift\n")

    monkeypatch.setattr(module.os, "link", link_then_tamper)
    with pytest.raises(InferComSummaryPipelineError, match="exact repair bytes"):
        module._publish_directory(staging, output)
    assert not data_destination.exists()
    assert not (output / "conversion-manifest.json").exists()


def test_export_cli_builds_provider_free_fixture_pack_and_refuses_overwrite(tmp_path: Path) -> None:
    repository_root = tmp_path / "repositories" / "fixture-repo"
    repository_root.mkdir(parents=True)
    (repository_root / "current.py").write_text(
        "def target():\n    return TARGET_SUFFIX_CANARY\n",
        encoding="utf-8",
    )
    (repository_root / "api.py").write_text(
        "def useful(value):\n    return value + 1\n",
        encoding="utf-8",
    )
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "prompt": "def target():\n    return ",
                "groundtruth": "TARGET_SUFFIX_CANARY",
                "right_context": "\n",
                "metadata": {
                    "task_id": "task-001",
                    "repository": "fixture-repo",
                    "file": "current.py",
                    "context_start_lineno": 0,
                    "groundtruth_start_lineno": 1,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    record = load_crosscodeeval(dataset, language="python")[0]
    base = SharedSafeRepository(
        repository_root,
        repository=record.task.repository,
        language="python",
        opaque_paths=(record.task.file_path,),
    )
    view = TaskVisibleRepository(base, record.task)
    draft = _draft(record.task, view)
    draft_payload = {
        "schema": INFERCOM_DRAFT_REPLAY_SCHEMA,
        "source_revision": INFERCOM_SOURCE_REVISION,
        "entries": [asdict(draft)],
    }
    draft_path = tmp_path / "drafts.json"
    draft_path.write_bytes(canonical_json_bytes(draft_payload))
    output = tmp_path / "summary-input-pack.json"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "export_infercom_summary_input_pack.py"),
        "--dataset",
        str(dataset),
        "--repositories-root",
        str(tmp_path / "repositories"),
        "--dataset-name",
        "crosscodeeval-fixture",
        "--dataset-source-revision",
        "fixture-v1",
        "--expected-tasks",
        "2665",
        "--draft-artifact",
        str(draft_path),
        "--draft-artifact-sha256",
        hashlib.sha256(draft_path.read_bytes()).hexdigest(),
        "--official-checkout",
        str(ROOT / "utils" / "InferCom-official"),
        "--output",
        str(output),
        "--task-id",
        "task-001",
        "--fixture-mode",
        "--no-api",
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    payload, _digest = load_strict_json_object(output)
    validate_infercom_summary_input_pack(payload)
    assert payload["mode"] == "fixture"
    assert "TARGET_SUFFIX_CANARY" not in output.read_text(encoding="utf-8")
    assert subprocess.run(command, check=False, capture_output=True).returncode == 1
