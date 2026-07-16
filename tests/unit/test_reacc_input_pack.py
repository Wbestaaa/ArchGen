from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from archgen.baseline_artifacts import (  # noqa: E402
    REACC_DENSE_BACKEND_ID,
    REACC_DENSE_MODEL_ID,
    REACC_DENSE_SCHEMA,
    REACC_SOURCE_REVISION,
    REACC_SPARSE_BACKEND_ID,
    REACC_SPARSE_SCHEMA,
    load_reacc_dense_score_artifact,
    load_reacc_sparse_score_artifact,
)
from archgen.config import ExperimentConfig  # noqa: E402
from archgen.fine_retrieval import WhitespaceChunk  # noqa: E402
from archgen.leakage import LeakageGuard  # noqa: E402
from archgen.reacc_input_pack import (  # noqa: E402
    REACC_CANDIDATE_SCOPE_MANIFEST_SCHEMA,
    ReACCCandidateScopeEntry,
    ReACCInputPackError,
    build_reacc_input_pack,
    canonical_reacc_input_pack_bytes,
    load_reacc_candidate_scope_manifest,
    reacc_scope_protocol_fingerprint,
    validate_reacc_input_pack,
)
from archgen.runner import ExperimentRunner, RunOptions  # noqa: E402
from archgen.task_view import SharedSafeRepository, TaskVisibleRepository  # noqa: E402
from archgen.types import ArchGenMode, CandidateScope, CompletionTask, EvaluationLabel  # noqa: E402

CLI = ROOT / "scripts" / "export_reacc_input_pack.py"
PACK_SCHEMA = ROOT / "artifacts" / "baselines" / "reacc_input_pack.schema.json"
SCOPE_SCHEMA = ROOT / "artifacts" / "baselines" / "reacc_candidate_scope_replay.schema.json"
DATASET_SHA = hashlib.sha256(b"dataset").hexdigest()
CONFIG_ENTRY_SHA = hashlib.sha256(b"config-entry").hexdigest()
SCOPE_MANIFEST_SHA = hashlib.sha256(b"scope-manifest").hexdigest()


def _config(*, mode: str = "scope_only", include_baseline: bool = True) -> ExperimentConfig:
    options = {
        "artifact_lock_manifest": "artifacts/baselines/reacc/lock.json",
        "dense_artifact": "artifacts/baselines/reacc/{repository}/{task_id}.dense.json",
        "sparse_artifact": "artifacts/baselines/reacc/{repository}/{task_id}.sparse.json",
    }
    methods: list[dict[str, object]] = []
    if include_baseline:
        methods.append(
            {
                "name": "reacc",
                "profile": "official_python",
                "fidelity": "upstream",
                "options": options,
            }
        )
    methods.append(
        {
            "name": "reacc_archgen",
            "profile": "official_python",
            "fidelity": "upstream",
            "options": options,
        }
    )
    return ExperimentConfig.model_validate(
        {
            "experiment_name": "reacc_pack_test",
            "dataset": {
                "name": "crosscodeeval",
                "language": "python",
                "task_file": "data/tasks.jsonl",
                "repositories_root": "data/repositories",
                "expected_tasks": 1,
                "source_revision": "fixture-snapshot",
            },
            "archgen_mode": mode,
            "methods": methods,
        }
    )


def _task() -> CompletionTask:
    return CompletionTask(
        task_id="task-001",
        repository="repo",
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
        task.prefix + "TARGET_SUFFIX_CANARY_DO_NOT_EXPORT\n",
        encoding="utf-8",
    )
    (root / "a.py").write_text(" ".join(f"tok{i}" for i in range(305)), encoding="utf-8")
    (root / "pkg" / "b.py").write_text("x = 1\n", encoding="utf-8")
    base = SharedSafeRepository(
        root,
        repository=task.repository,
        language="python",
        opaque_paths=(task.file_path,),
    )
    return TaskVisibleRepository(base, task)


def _scope(view: TaskVisibleRepository, *, mode: ArchGenMode, intent: str = "") -> ReACCCandidateScopeEntry:
    return ReACCCandidateScopeEntry(
        repository="repo",
        task_id="task-001",
        repository_revision=view.revision().revision,
        view_hash=view.view_hash(),
        mode=mode,
        current_module_id="module-current",
        intent=intent,
        external_budget=1,
        allowed_files=("a.py", "pkg/current.py"),
    )


def test_pack_has_stable_integer_map_exact_scopes_and_target_exclusion() -> None:
    with tempfile.TemporaryDirectory() as directory:
        task = _task()
        view = _view(Path(directory), task)
        config = _config()
        pack = build_reacc_input_pack(
            config,
            task,
            view,
            dataset_sha256=DATASET_SHA,
            config_entry_sha256=CONFIG_ENTRY_SHA,
            candidate_scope=_scope(view, mode=ArchGenMode.SCOPE_ONLY),
            candidate_scope_manifest_sha256=SCOPE_MANIFEST_SHA,
        )

        assert [row["chunk_id"] for row in pack["chunks"]] == list(range(len(pack["chunks"])))
        assert [(row["path"], row["index"]) for row in pack["chunks"]] == [
            ("a.py", 0),
            ("a.py", 1),
            ("pkg/b.py", 0),
        ]
        assert [row["token_count"] for row in pack["chunks"]] == [300, 5, 3]
        assert [row["method"] for row in pack["scopes"]] == ["reacc", "reacc_archgen"]
        assert pack["scopes"][0]["corpus_ordinals"] == [0, 1, 2]
        assert pack["scopes"][1]["corpus_ordinals"] == [0, 1]
        assert pack["scopes"][1]["query"] == task.prefix
        assert pack["target_exclusion_audit"]["loaded_paths"] == ["a.py", "pkg/b.py"]
        assert "pkg/current.py" not in pack["target_exclusion_audit"]["candidate_paths_before_load"]
        rendered = canonical_reacc_input_pack_bytes(pack)
        assert rendered == canonical_reacc_input_pack_bytes(pack)
        assert b"TARGET_SUFFIX_CANARY_DO_NOT_EXPORT" not in rendered
        validate_reacc_input_pack(pack)


def test_scope_intent_query_and_scope_hash_are_exact() -> None:
    with tempfile.TemporaryDirectory() as directory:
        task = _task()
        view = _view(Path(directory), task)
        config = _config(mode="scope_intent", include_baseline=False)
        intent = "Complete the return expression.\nPreserve the API."
        pack = build_reacc_input_pack(
            config,
            task,
            view,
            dataset_sha256=DATASET_SHA,
            config_entry_sha256=CONFIG_ENTRY_SHA,
            candidate_scope=_scope(view, mode=ArchGenMode.SCOPE_INTENT, intent=intent),
            candidate_scope_manifest_sha256=SCOPE_MANIFEST_SHA,
        )
        row = pack["scopes"][0]
        assert row["query"] == f"{task.prefix}\n{intent}"
        assert row["query_sha256"] == hashlib.sha256(row["query"].encode()).hexdigest()
        assert row["retrieval_allowed_files"] == ["a.py"]


def test_current_suffix_changes_cannot_change_pack_bytes_or_revision() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        task = _task()
        first_view = _view(root, task)
        config = _config()
        first = build_reacc_input_pack(
            config,
            task,
            first_view,
            dataset_sha256=DATASET_SHA,
            config_entry_sha256=CONFIG_ENTRY_SHA,
            candidate_scope=_scope(first_view, mode=ArchGenMode.SCOPE_ONLY),
            candidate_scope_manifest_sha256=SCOPE_MANIFEST_SHA,
        )
        (root / "pkg" / "current.py").write_text(
            task.prefix + "A_COMPLETELY_DIFFERENT_HIDDEN_SUFFIX\n",
            encoding="utf-8",
        )
        base = SharedSafeRepository(
            root,
            repository=task.repository,
            language="python",
            opaque_paths=(task.file_path,),
        )
        second_view = TaskVisibleRepository(base, task)
        second = build_reacc_input_pack(
            config,
            task,
            second_view,
            dataset_sha256=DATASET_SHA,
            config_entry_sha256=CONFIG_ENTRY_SHA,
            candidate_scope=_scope(second_view, mode=ArchGenMode.SCOPE_ONLY),
            candidate_scope_manifest_sha256=SCOPE_MANIFEST_SHA,
        )
        assert first["task"]["repository_revision"] == second["task"]["repository_revision"]
        assert canonical_reacc_input_pack_bytes(first) == canonical_reacc_input_pack_bytes(second)


def test_runner_live_scope_verification_matches_exact_replay_and_fails_on_drift() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        task = _task()
        view = _view(root, task)
        entry = _scope(view, mode=ArchGenMode.SCOPE_ONLY)
        payload = {
            "schema": REACC_CANDIDATE_SCOPE_MANIFEST_SCHEMA,
            "scope_protocol_fingerprint": reacc_scope_protocol_fingerprint(_config()),
            "producer_config_fingerprint": _config().fingerprint(),
            "dataset_sha256": DATASET_SHA,
            "entries": [
                {
                    "repository": entry.repository,
                    "task_id": entry.task_id,
                    "repository_revision": entry.repository_revision,
                    "view_hash": entry.view_hash,
                    "mode": entry.mode.value,
                    "current_module_id": entry.current_module_id,
                    "intent": entry.intent,
                    "external_budget": entry.external_budget,
                    "allowed_files": list(entry.allowed_files),
                }
            ],
        }
        artifact = root / "scope.json"
        artifact.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        artifact_sha = hashlib.sha256(artifact.read_bytes()).hexdigest()
        raw_config = _config().model_dump(mode="json", by_alias=True)
        raw_config["archgen_scope_replay"] = {
            "artifact": "scope.json",
            "artifact_sha256": artifact_sha,
            "mode": "live_verify",
            "provider_id": "fixture",
        }
        config = ExperimentConfig.model_validate(raw_config)
        manifest = load_reacc_candidate_scope_manifest(
            artifact,
            expected_sha256=artifact_sha,
            expected_scope_protocol_fingerprint=reacc_scope_protocol_fingerprint(config),
            expected_dataset_sha256=DATASET_SHA,
        )
        runner = ExperimentRunner(config, project_root=root, options=RunOptions(no_api=True))
        runner._scope_replay_cache = manifest
        observed = CandidateScope(
            task_id=task.task_id,
            current_module_id=entry.current_module_id,
            modules=(),
            allowed_files=entry.allowed_files,
            intent=entry.intent,
            external_budget=entry.external_budget,
            mode=entry.mode,
        )
        guard = LeakageGuard.for_task(task, EvaluationLabel(groundtruth="SAFE_LABEL", right_context=""))
        runner._verify_live_scope(task, view, observed, guard)
        with pytest.raises(ReACCInputPackError, match="differs"):
            runner._verify_live_scope(
                task,
                view,
                CandidateScope(
                    task_id=task.task_id,
                    current_module_id=entry.current_module_id,
                    modules=(),
                    allowed_files=("pkg/b.py",),
                    intent=entry.intent,
                    external_budget=entry.external_budget,
                    mode=entry.mode,
                ),
                guard,
            )


def test_pack_fails_closed_without_or_with_drifted_archgen_scope() -> None:
    with tempfile.TemporaryDirectory() as directory:
        task = _task()
        view = _view(Path(directory), task)
        config = _config()
        with pytest.raises(ReACCInputPackError, match="checksum-pinned"):
            build_reacc_input_pack(
                config,
                task,
                view,
                dataset_sha256=DATASET_SHA,
                config_entry_sha256=CONFIG_ENTRY_SHA,
            )
        bad_scope = ReACCCandidateScopeEntry(
            repository="repo",
            task_id="task-001",
            repository_revision="different-revision",
            view_hash=view.view_hash(),
            mode=ArchGenMode.SCOPE_ONLY,
            current_module_id=None,
            intent="",
            external_budget=0,
            allowed_files=(),
        )
        with pytest.raises(ReACCInputPackError, match="exact task/config snapshot"):
            build_reacc_input_pack(
                config,
                task,
                view,
                dataset_sha256=DATASET_SHA,
                config_entry_sha256=CONFIG_ENTRY_SHA,
                candidate_scope=bad_scope,
                candidate_scope_manifest_sha256=SCOPE_MANIFEST_SHA,
            )


def test_scope_manifest_requires_whole_file_hash_and_exact_snapshot() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        payload = {
            "schema": REACC_CANDIDATE_SCOPE_MANIFEST_SCHEMA,
            "scope_protocol_fingerprint": "1" * 64,
            "producer_config_fingerprint": "4" * 64,
            "dataset_sha256": "2" * 64,
            "entries": [
                {
                    "repository": "repo",
                    "task_id": "task-001",
                    "repository_revision": "revision",
                    "view_hash": "3" * 64,
                    "mode": "scope_intent",
                    "current_module_id": "module",
                    "intent": "line one\nline two",
                    "external_budget": 1,
                    "allowed_files": ["a.py", "pkg/current.py"],
                }
            ],
        }
        raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
        path = root / "scopes.json"
        path.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        manifest = load_reacc_candidate_scope_manifest(
            path,
            expected_sha256=digest,
            expected_scope_protocol_fingerprint="1" * 64,
            expected_dataset_sha256="2" * 64,
        )
        assert manifest.entry(
            repository="repo",
            task_id="task-001",
            repository_revision="revision",
            view_hash="3" * 64,
            mode=ArchGenMode.SCOPE_INTENT,
        ).intent == "line one\nline two"
        with pytest.raises(ReACCInputPackError, match="checksum"):
            load_reacc_candidate_scope_manifest(
                path,
                expected_sha256="0" * 64,
                expected_scope_protocol_fingerprint="1" * 64,
                expected_dataset_sha256="2" * 64,
            )
        link = root / "linked.json"
        link.symlink_to(path)
        with pytest.raises(ReACCInputPackError, match="symbolic"):
            load_reacc_candidate_scope_manifest(
                link,
                expected_sha256=digest,
                expected_scope_protocol_fingerprint="1" * 64,
                expected_dataset_sha256="2" * 64,
            )


def test_scope_protocol_fingerprint_avoids_artifact_lock_cycle() -> None:
    config = _config()
    payload = config.model_dump(mode="json", by_alias=True)
    for method in payload["methods"]:
        method["options"]["artifact_lock_manifest_sha256"] = "a" * 64
    locked = ExperimentConfig.model_validate(payload)
    assert config.fingerprint() != locked.fingerprint()
    assert reacc_scope_protocol_fingerprint(config) == reacc_scope_protocol_fingerprint(locked)

    changed_payload = config.model_dump(mode="json", by_alias=True)
    changed_payload["coarse"]["lambda"] = 0.6
    changed = ExperimentConfig.model_validate(changed_payload)
    assert reacc_scope_protocol_fingerprint(config) != reacc_scope_protocol_fingerprint(changed)


def test_integer_map_and_hashes_feed_strict_reacc_v2_artifacts_without_translation_guessing() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        task = _task()
        view = _view(root / "repository", task)
        pack = build_reacc_input_pack(
            _config(),
            task,
            view,
            dataset_sha256=DATASET_SHA,
            config_entry_sha256=CONFIG_ENTRY_SHA,
            candidate_scope=_scope(view, mode=ArchGenMode.SCOPE_ONLY),
            candidate_scope_manifest_sha256=SCOPE_MANIFEST_SHA,
        )
        chunk_identities = [
            {
                "path": row["path"],
                "index": row["index"],
                "content_sha256": row["content_sha256"],
            }
            for row in pack["chunks"]
        ]
        runtime_chunks = [
            WhitespaceChunk(
                path=row["path"],
                index=row["index"],
                content=row["content"],
                start_line=1,
                end_line=1,
                tokens=(),
            )
            for row in pack["chunks"]
        ]
        sparse_queries: list[dict[str, object]] = []
        dense_queries: list[dict[str, object]] = []
        for scope_row in pack["scopes"]:
            ordinals = scope_row["corpus_ordinals"]
            sparse_scores = [float(len(ordinals) - rank) for rank in range(len(ordinals))]
            sparse_queries.append(
                {
                    "query_sha256": scope_row["query_sha256"],
                    "corpus_sha256": scope_row["corpus_sha256"],
                    "corpus_ordinals": ordinals,
                    "candidate_depth": 1000,
                    "actual_returned_count": len(ordinals),
                    "missing_score_floor": min(sparse_scores, default=0.0),
                    "returned": [
                        {"rank": rank, "chunk_ordinal": ordinal, "score": score}
                        for rank, (ordinal, score) in enumerate(
                            zip(ordinals, sparse_scores, strict=True),
                            start=1,
                        )
                    ],
                }
            )
            score_rows = [
                [float(1000 - ordinal * 10 - vector) for vector in range(8)]
                for ordinal in ordinals
            ]
            hits = sorted(
                (
                    (score, ordinal)
                    for ordinal, scores in zip(ordinals, score_rows, strict=True)
                    for score in scores
                ),
                reverse=True,
            )[:100]
            dense_queries.append(
                {
                    "query_sha256": scope_row["query_sha256"],
                    "corpus_sha256": scope_row["corpus_sha256"],
                    "corpus_ordinals": ordinals,
                    "vector_candidate_depth": 100,
                    "actual_vector_hit_count": len(hits),
                    "scores": score_rows,
                    "vector_hits": [
                        {"rank": rank, "chunk_ordinal": ordinal, "score": score}
                        for rank, (score, ordinal) in enumerate(hits, start=1)
                    ],
                }
            )

        repository_revision = pack["task"]["repository_revision"]
        sparse_payload = {
            "schema": REACC_SPARSE_SCHEMA,
            "source_revision": REACC_SOURCE_REVISION,
            "repository_revision": repository_revision,
            "backend_id": REACC_SPARSE_BACKEND_ID,
            "backend_version": "fixture-backend",
            "backend_config_sha256": "1" * 64,
            "chunks": chunk_identities,
            "queries": sparse_queries,
        }
        dense_payload = {
            "schema": REACC_DENSE_SCHEMA,
            "source_revision": REACC_SOURCE_REVISION,
            "repository_revision": repository_revision,
            "backend_id": REACC_DENSE_BACKEND_ID,
            "backend_version": "fixture-faiss",
            "model_id": REACC_DENSE_MODEL_ID,
            "model_revision": "fixture-model",
            "model_checksum_sha256": "2" * 64,
            "vector_count": 8,
            "chunks": chunk_identities,
            "queries": dense_queries,
        }
        sparse_path = root / "sparse.json"
        dense_path = root / "dense.json"
        sparse_path.write_text(json.dumps(sparse_payload, sort_keys=True), encoding="utf-8")
        dense_path.write_text(json.dumps(dense_payload, sort_keys=True), encoding="utf-8")
        sparse = load_reacc_sparse_score_artifact(
            sparse_path,
            expected_repository_revision=repository_revision,
        )
        dense = load_reacc_dense_score_artifact(
            dense_path,
            expected_repository_revision=repository_revision,
        )
        for scope_row in pack["scopes"]:
            chunks = [runtime_chunks[ordinal] for ordinal in scope_row["corpus_ordinals"]]
            assert sparse.returned_indices(scope_row["query"], chunks, 1000) == tuple(range(len(chunks)))
            assert dense.returned_indices(scope_row["query"], chunks, 100) == tuple(range(len(chunks)))


def test_validator_rejects_target_chunk_and_tampered_hashes() -> None:
    with tempfile.TemporaryDirectory() as directory:
        task = _task()
        view = _view(Path(directory), task)
        pack = build_reacc_input_pack(
            _config(),
            task,
            view,
            dataset_sha256=DATASET_SHA,
            config_entry_sha256=CONFIG_ENTRY_SHA,
            candidate_scope=_scope(view, mode=ArchGenMode.SCOPE_ONLY),
            candidate_scope_manifest_sha256=SCOPE_MANIFEST_SHA,
        )
        tampered = copy.deepcopy(pack)
        tampered["chunks"][0]["content"] = "changed"
        with pytest.raises(ReACCInputPackError, match="chunk content"):
            validate_reacc_input_pack(tampered)
        target = copy.deepcopy(pack)
        target["chunks"][-1]["path"] = "pkg/current.py"
        with pytest.raises(ReACCInputPackError, match="current target"):
            validate_reacc_input_pack(target)


def test_json_schemas_are_strict_and_accept_generated_fixtures() -> None:
    if importlib.util.find_spec("jsonschema") is None:
        pytest.skip("jsonschema is optional")
    from jsonschema import Draft202012Validator

    for schema_path in (PACK_SCHEMA, SCOPE_SCHEMA):
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)

    with tempfile.TemporaryDirectory() as directory:
        task = _task()
        view = _view(Path(directory), task)
        pack = build_reacc_input_pack(
            _config(),
            task,
            view,
            dataset_sha256=DATASET_SHA,
            config_entry_sha256=CONFIG_ENTRY_SHA,
            candidate_scope=_scope(view, mode=ArchGenMode.SCOPE_ONLY),
            candidate_scope_manifest_sha256=SCOPE_MANIFEST_SHA,
        )
        Draft202012Validator(json.loads(PACK_SCHEMA.read_text(encoding="utf-8"))).validate(pack)


def test_cli_requires_no_api_exports_selected_task_and_refuses_overwrite() -> None:
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        root = Path(directory)
        (root / "repositories" / "repo" / "pkg").mkdir(parents=True)
        prefix = "def target():\n    return "
        suffix = "CLI_TARGET_SUFFIX_CANARY"
        (root / "repositories" / "repo" / "pkg" / "current.py").write_text(
            prefix + suffix,
            encoding="utf-8",
        )
        (root / "repositories" / "repo" / "helper.py").write_text(
            "def helper():\n    return 1\n",
            encoding="utf-8",
        )
        task = {
            "prompt": prefix,
            "groundtruth": suffix,
            "right_context": "",
            "metadata": {
                "task_id": "task-cli",
                "repository": "repo",
                "file": "pkg/current.py",
                "context_start_lineno": 0,
                "groundtruth_start_lineno": 1,
            },
        }
        task_file = root / "tasks.jsonl"
        task_file.write_text(json.dumps(task) + "\n", encoding="utf-8")
        relative = root.relative_to(ROOT).as_posix()
        config = root / "config.yaml"
        config.write_text(
            "\n".join(
                (
                    "experiment_name: reacc_cli_test",
                    "dataset:",
                    "  name: crosscodeeval",
                    "  language: python",
                    f"  task_file: {relative}/tasks.jsonl",
                    f"  repositories_root: {relative}/repositories",
                    "  expected_tasks: 1",
                    "  source_revision: fixture",
                    "methods:",
                    "  - name: reacc",
                    "    profile: official_python",
                    "    fidelity: upstream",
                    "    options:",
                    "      artifact_lock_manifest: artifacts/baselines/reacc/lock.json",
                    "      dense_artifact: artifacts/baselines/reacc/{repository}/{task_id}.dense.json",
                    "      sparse_artifact: artifacts/baselines/reacc/{repository}/{task_id}.sparse.json",
                    "",
                )
            ),
            encoding="utf-8",
        )
        output = root / "packs"
        command = [
            sys.executable,
            str(CLI),
            "--config",
            str(config),
            "--output-dir",
            str(output),
            "--task-id",
            "task-cli",
        ]
        blocked = subprocess.run(command, check=False, capture_output=True, text=True)
        assert blocked.returncode == 1
        assert not output.exists()
        assert json.loads(blocked.stderr)["status"] == "invalid"

        real_output = root / "real-packs"
        real_output.mkdir()
        linked_output = root / "linked-packs"
        linked_output.symlink_to(real_output, target_is_directory=True)
        linked_command = [
            value if value != str(output) else str(linked_output)
            for value in command
        ]
        linked = subprocess.run(
            [*linked_command, "--no-api"],
            check=False,
            capture_output=True,
            text=True,
        )
        assert linked.returncode == 1
        assert not tuple(real_output.iterdir())

        exported = subprocess.run([*command, "--no-api"], check=False, capture_output=True, text=True)
        assert exported.returncode == 0, exported.stderr
        receipt = json.loads(exported.stdout)
        assert receipt["no_api"] is True
        assert receipt["official_code_invoked"] is False
        files = tuple(output.glob("*.json"))
        assert len(files) == 1
        assert suffix not in files[0].read_text(encoding="utf-8")

        repeated = subprocess.run([*command, "--no-api"], check=False, capture_output=True, text=True)
        assert repeated.returncode == 1
        assert json.loads(repeated.stderr)["status"] == "invalid"
