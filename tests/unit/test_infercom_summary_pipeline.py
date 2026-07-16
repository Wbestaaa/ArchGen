from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import os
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
from archgen.infercom_summary_producer import (
    ADAPTED_PROFILE,
    FIXTURE_MODEL_ID,
    UPSTREAM_PROFILE,
    InferComSummaryProducerError,
    build_producer_identity,
    validate_producer_identity,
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


def test_strict_summary_producer_fixture_is_deterministic_and_schema_valid(tmp_path: Path) -> None:
    pack = _pack(tmp_path / "repository")
    pack_path = tmp_path / "pack.json"
    pack_path.write_bytes(canonical_json_bytes(pack))
    lock = tmp_path / "fixture-requirements.lock"
    lock.write_text("stdlib-fixture==1\n", encoding="utf-8")
    identity_path = tmp_path / "identity.json"
    identity_command = [
        sys.executable,
        "-m",
        "archgen.infercom_summary_producer",
        "identity",
        "--profile",
        "fixture",
        "--dependency-lock",
        str(lock),
        "--output",
        str(identity_path),
        "--no-api",
    ]
    identity_result = subprocess.run(identity_command, check=False, capture_output=True, text=True)
    assert identity_result.returncode == 0, identity_result.stderr
    identity_sha = hashlib.sha256(identity_path.read_bytes()).hexdigest()
    environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    outputs = [tmp_path / "raw-first.json", tmp_path / "raw-second.json"]
    for output in outputs:
        command = [
            sys.executable,
            "-m",
            "archgen.infercom_summary_producer",
            "produce",
            "--input",
            str(pack_path),
            "--identity",
            str(identity_path),
            "--identity-sha256",
            identity_sha,
            "--dependency-lock",
            str(lock),
            "--official-checkout",
            str(ROOT / "utils" / "InferCom-official"),
            "--raw-output",
            str(output),
            "--no-api",
        ]
        completed = subprocess.run(command, env=environment, check=False, capture_output=True, text=True)
        assert completed.returncode == 0, completed.stderr
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    raw, _digest = load_strict_json_object(outputs[0])
    validate_infercom_summary_raw_results(
        raw,
        pack,
        input_pack_sha256=hashlib.sha256(pack_path.read_bytes()).hexdigest(),
    )
    assert raw["model"]["model_id"] == FIXTURE_MODEL_ID
    assert raw["tasks"][0]["functions"][0]["response"].startswith("Summary: deterministic fixture ")

    if importlib.util.find_spec("jsonschema") is not None:
        from jsonschema import Draft202012Validator

        schema = json.loads(
            (ROOT / "artifacts" / "baselines" / "infercom_summary_producer_identity.schema.json").read_text(
                encoding="utf-8"
            )
        )
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(identity)


def test_summary_producer_profiles_and_local_model_identity_fail_closed(tmp_path: Path) -> None:
    lock = tmp_path / "formal-requirements.lock"
    lock.write_text(
        f"torch=={importlib.metadata.version('torch')}\n"
        f"transformers=={importlib.metadata.version('transformers')}\n",
        encoding="utf-8",
    )
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}\n", encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"not-loaded-by-this-test")
    identity = build_producer_identity(
        profile=ADAPTED_PROFILE,
        dependency_lock=lock,
        model_root=model,
        model_id="reviewed/model",
        model_revision="0123456789abcdef",
    )
    validate_producer_identity(identity, dependency_lock=lock, model_root=model)
    assert identity["environment"]["packages"] == {
        "torch": importlib.metadata.version("torch"),
        "transformers": importlib.metadata.version("transformers"),
    }
    with pytest.raises(InferComSummaryProducerError, match="explicit local model path"):
        validate_producer_identity(identity, dependency_lock=lock, model_root=None)

    (model / "pytorch_model.bin").write_bytes(b"pickle-capable-format-is-forbidden")
    with pytest.raises(InferComSummaryProducerError, match="executable checkpoint"):
        build_producer_identity(
            profile=ADAPTED_PROFILE,
            dependency_lock=lock,
            model_root=model,
            model_id="reviewed/model",
            model_revision="0123456789abcdef",
        )
    (model / "pytorch_model.bin").unlink()
    with pytest.raises(InferComSummaryProducerError, match="placeholder"):
        build_producer_identity(
            profile=ADAPTED_PROFILE,
            dependency_lock=lock,
            model_root=model,
            model_id="reviewed/model",
            model_revision="latest",
        )
    with pytest.raises(InferComSummaryProducerError, match="private llama3-8b-instruct"):
        build_producer_identity(profile=UPSTREAM_PROFILE, dependency_lock=lock)

    non_exact_lock = tmp_path / "non-exact.lock"
    non_exact_lock.write_text("torch>=2\ntransformers==4.57.3\n", encoding="utf-8")
    with pytest.raises(InferComSummaryProducerError, match="exact == version"):
        build_producer_identity(
            profile=ADAPTED_PROFILE,
            dependency_lock=non_exact_lock,
            model_root=model,
            model_id="reviewed/model",
            model_revision="0123456789abcdef",
        )


def test_fixture_summary_producer_rejects_full_dataset_label_and_identity_tamper(tmp_path: Path) -> None:
    pack = _pack(tmp_path / "repository")
    pack["mode"] = "full_dataset"
    pack_path = tmp_path / "pack.json"
    pack_path.write_bytes(canonical_json_bytes(pack))
    lock = tmp_path / "fixture.lock"
    lock.write_text("fixture\n", encoding="utf-8")
    identity = build_producer_identity(profile="fixture", dependency_lock=lock)
    identity_path = tmp_path / "identity.json"
    identity_path.write_bytes(canonical_json_bytes(identity))
    environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}

    def execute(payload: dict[str, object], name: str) -> subprocess.CompletedProcess[str]:
        identity_path.write_bytes(canonical_json_bytes(payload))
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "archgen.infercom_summary_producer",
                "produce",
                "--input",
                str(pack_path),
                "--identity",
                str(identity_path),
                "--identity-sha256",
                hashlib.sha256(identity_path.read_bytes()).hexdigest(),
                "--dependency-lock",
                str(lock),
                "--official-checkout",
                str(ROOT / "utils" / "InferCom-official"),
                "--raw-output",
                str(tmp_path / name),
                "--no-api",
            ],
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )

    assert execute(identity, "full-labelled.json").returncode == 2
    tampered = copy.deepcopy(identity)
    tampered["adapter"]["adapter_source_sha256"] = "0" * 64
    assert execute(tampered, "tampered.json").returncode == 2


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
