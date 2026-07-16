from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from archgen.baseline_artifacts import (  # noqa: E402
    REACC_DENSE_BACKEND_ID,
    REACC_DENSE_MODEL_ID,
    REACC_SOURCE_REVISION,
    REACC_SPARSE_BACKEND_ID,
    load_reacc_dense_score_artifact,
    load_reacc_sparse_score_artifact,
    reacc_corpus_sha256,
)
from archgen.fine_retrieval import WhitespaceChunk  # noqa: E402
from archgen.reacc_input_pack import (  # noqa: E402
    REACC_INPUT_PACK_EXPORTER_VERSION,
    REACC_INPUT_PACK_SCHEMA,
    canonical_reacc_input_pack_bytes,
)
from archgen.reacc_official_results import (  # noqa: E402
    REACC_CONVERSION_RECEIPT_SCHEMA,
    REACC_OFFICIAL_CONVERTER_VERSION,
    REACC_OFFICIAL_DENSE_RESULT_SCHEMA,
    REACC_OFFICIAL_SPARSE_RESULT_SCHEMA,
    ReACCOfficialResultError,
    canonical_reacc_conversion_receipt_bytes,
    canonical_reacc_v2_bytes,
    convert_reacc_official_results,
    load_reacc_conversion_receipt,
    load_reacc_input_pack_file,
    load_reacc_official_dense_result,
    validate_reacc_conversion_receipt,
)

CLI = ROOT / "scripts" / "convert_reacc_official_results.py"
DENSE_BACKEND_VERSION = "faiss-1.8.0"
DENSE_MODEL_REVISION = "reacc-model-revision"
DENSE_MODEL_SHA = hashlib.sha256(b"dense-model").hexdigest()
SPARSE_BACKEND_VERSION = "beir-0.2.3+elasticsearch-7.17.10"
SPARSE_CONFIG_SHA = hashlib.sha256(b"sparse-config").hexdigest()


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _chunks() -> tuple[WhitespaceChunk, ...]:
    return (
        WhitespaceChunk("a.py", 0, "alpha beta", 1, 1, ()),
        WhitespaceChunk("b.py", 0, "gamma delta", 1, 1, ()),
    )


def _pack(*, include_archgen: bool = False) -> dict[str, Any]:
    chunks = _chunks()
    chunk_rows = [
        {
            "chunk_id": ordinal,
            "path": chunk.path,
            "index": chunk.index,
            "content": chunk.normalized_content,
            "content_sha256": _sha(chunk.normalized_content),
            "token_count": len(chunk.normalized_content.split()),
        }
        for ordinal, chunk in enumerate(chunks)
    ]
    scope_without_hash = {
        "candidate_scope": None,
        "corpus_ordinals": [0, 1],
        "corpus_sha256": reacc_corpus_sha256(chunks),
        "method": "reacc",
        "query": "def target():\n    return ",
        "query_sha256": _sha("def target():\n    return "),
        "retrieval_allowed_files": ["a.py", "b.py"],
    }
    loaded_paths = ["a.py", "b.py"]
    scopes = [
        {
            **scope_without_hash,
            "scope_sha256": _sha(_canonical(scope_without_hash)),
        }
    ]
    if include_archgen:
        archgen_scope_without_hash = {
            "candidate_scope": {
                "allowed_files": ["a.py", "current.py"],
                "current_module_id": "module-a",
                "external_budget": 1,
                "intent": "",
                "mode": "scope_only",
                "replay_manifest_sha256": "7" * 64,
            },
            "corpus_ordinals": [0],
            "corpus_sha256": reacc_corpus_sha256(chunks[:1]),
            "method": "reacc_archgen",
            "query": "def target():\n    return ",
            "query_sha256": _sha("def target():\n    return "),
            "retrieval_allowed_files": ["a.py"],
        }
        scopes.append(
            {
                **archgen_scope_without_hash,
                "scope_sha256": _sha(_canonical(archgen_scope_without_hash)),
            }
        )
    return {
        "schema": REACC_INPUT_PACK_SCHEMA,
        "source_revision": REACC_SOURCE_REVISION,
        "exporter_version": REACC_INPUT_PACK_EXPORTER_VERSION,
        "config_fingerprint": "1" * 64,
        "scope_protocol_fingerprint": "2" * 64,
        "config_entry_sha256": "3" * 64,
        "dataset": {
            "language": "python",
            "name": "fixture",
            "sha256": "4" * 64,
            "source_revision": "fixture-revision",
        },
        "task": {
            "file_path": "current.py",
            "language": "python",
            "repository": "repo",
            "repository_dirty": False,
            "repository_revision": "git:fixture:path-only",
            "task_hash": "5" * 64,
            "task_id": "task-001",
            "view_hash": "6" * 64,
        },
        "chunking": {
            "chunk_size": 300,
            "id_space": "zero_based_integer_chunk_ordinal",
            "ordering": "path_then_file_chunk_index",
            "serialization": "strip_split_whitespace_join",
            "unit": "whitespace_token",
        },
        "chunks": chunk_rows,
        "scopes": scopes,
        "target_exclusion_audit": {
            "candidate_paths_before_load": loaded_paths,
            "current_target_chunk_count": 0,
            "current_target_in_loaded_paths": False,
            "current_target_in_requested_paths": False,
            "exclude_before_read": True,
            "loaded_path_count": 2,
            "loaded_paths": loaded_paths,
            "loaded_paths_sha256": _sha(_canonical(loaded_paths)),
            "passed": True,
            "target_path": "current.py",
            "target_was_path_only_during_revision": True,
        },
    }


def _result_task(pack: dict[str, Any]) -> dict[str, Any]:
    task = pack["task"]
    return {
        "repository": task["repository"],
        "task_id": task["task_id"],
        "repository_revision": task["repository_revision"],
        "task_hash": task["task_hash"],
        "view_hash": task["view_hash"],
    }


def _dense_result(pack: dict[str, Any], pack_sha: str) -> dict[str, Any]:
    vectors = {
        0: [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
        1: [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8],
    }
    queries: list[dict[str, Any]] = []
    for scope in pack["scopes"]:
        score_rows = [
            {"chunk_id": chunk_id, "vector_scores": vectors[chunk_id]} for chunk_id in scope["corpus_ordinals"]
        ]
        ranked = [(row["chunk_id"], score) for row in score_rows for score in row["vector_scores"]]
        hits = [
            {"rank": rank, "chunk_id": chunk_id, "score": score}
            for rank, (chunk_id, score) in enumerate(
                sorted(ranked, key=lambda item: item[1], reverse=True),
                start=1,
            )
        ]
        queries.append(
            {
                "method": scope["method"],
                "scope_sha256": scope["scope_sha256"],
                "query_sha256": scope["query_sha256"],
                "corpus_sha256": scope["corpus_sha256"],
                "corpus_chunk_ids": scope["corpus_ordinals"],
                "vector_candidate_depth": 100,
                "actual_vector_hit_count": len(hits),
                "scores": score_rows,
                "vector_hits": hits,
            }
        )
    return {
        "schema": REACC_OFFICIAL_DENSE_RESULT_SCHEMA,
        "source_revision": REACC_SOURCE_REVISION,
        "input_pack_sha256": pack_sha,
        "task": _result_task(pack),
        "backend_id": REACC_DENSE_BACKEND_ID,
        "backend_version": DENSE_BACKEND_VERSION,
        "model_id": REACC_DENSE_MODEL_ID,
        "model_revision": DENSE_MODEL_REVISION,
        "model_checksum_sha256": DENSE_MODEL_SHA,
        "vector_count": 8,
        "queries": queries,
    }


def _sparse_result(pack: dict[str, Any], pack_sha: str) -> dict[str, Any]:
    queries: list[dict[str, Any]] = []
    for scope in pack["scopes"]:
        ranked_ids = sorted(scope["corpus_ordinals"], reverse=True)
        returned = [
            {"rank": rank, "chunk_id": chunk_id, "score": float(chunk_id + 1)}
            for rank, chunk_id in enumerate(ranked_ids, start=1)
        ]
        queries.append(
            {
                "method": scope["method"],
                "scope_sha256": scope["scope_sha256"],
                "query_sha256": scope["query_sha256"],
                "corpus_sha256": scope["corpus_sha256"],
                "corpus_chunk_ids": scope["corpus_ordinals"],
                "candidate_depth": 1000,
                "actual_returned_count": len(returned),
                "returned": returned,
            }
        )
    return {
        "schema": REACC_OFFICIAL_SPARSE_RESULT_SCHEMA,
        "source_revision": REACC_SOURCE_REVISION,
        "input_pack_sha256": pack_sha,
        "task": _result_task(pack),
        "backend_id": REACC_SPARSE_BACKEND_ID,
        "backend_version": SPARSE_BACKEND_VERSION,
        "backend_config_sha256": SPARSE_CONFIG_SHA,
        "queries": queries,
    }


def _write(path: Path, payload: object) -> str:
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _convert(pack: dict[str, Any], pack_sha: str) -> tuple[dict[str, Any], dict[str, Any]]:
    converted = convert_reacc_official_results(
        input_pack=pack,
        input_pack_sha256=pack_sha,
        dense_result=_dense_result(pack, pack_sha),
        sparse_result=_sparse_result(pack, pack_sha),
        expected_dense_backend_version=DENSE_BACKEND_VERSION,
        expected_dense_model_revision=DENSE_MODEL_REVISION,
        expected_dense_model_checksum_sha256=DENSE_MODEL_SHA,
        expected_sparse_backend_version=SPARSE_BACKEND_VERSION,
        expected_sparse_backend_config_sha256=SPARSE_CONFIG_SHA,
    )
    return converted.dense, converted.sparse


def test_conversion_is_exact_and_accepted_by_runtime_loaders(tmp_path: Path) -> None:
    pack = _pack()
    pack_raw = canonical_reacc_input_pack_bytes(pack)
    pack_sha = hashlib.sha256(pack_raw).hexdigest()
    dense, sparse = _convert(pack, pack_sha)
    dense_path = tmp_path / "dense.json"
    sparse_path = tmp_path / "sparse.json"
    dense_path.write_bytes(canonical_reacc_v2_bytes(dense))
    sparse_path.write_bytes(canonical_reacc_v2_bytes(sparse))

    dense_artifact = load_reacc_dense_score_artifact(
        dense_path,
        expected_repository_revision="git:fixture:path-only",
        expected_backend_version=DENSE_BACKEND_VERSION,
        expected_model_revision=DENSE_MODEL_REVISION,
        expected_model_checksum_sha256=DENSE_MODEL_SHA,
    )
    sparse_artifact = load_reacc_sparse_score_artifact(
        sparse_path,
        expected_repository_revision="git:fixture:path-only",
        expected_backend_version=SPARSE_BACKEND_VERSION,
        expected_backend_config_sha256=SPARSE_CONFIG_SHA,
    )
    assert dense_artifact.vector_scores(pack["scopes"][0]["query"], _chunks())[0][0] == 0.8
    assert dense_artifact.returned_indices(pack["scopes"][0]["query"], _chunks(), 100) == (0, 1)
    assert sparse_artifact.returned_indices(pack["scopes"][0]["query"], _chunks(), 1000) == (1, 0)
    assert sparse["queries"][0]["missing_score_floor"] == 1.0
    assert all(row["path"] != pack["task"]["file_path"] for row in dense["chunks"])


def test_conversion_preserves_baseline_and_archgen_scope_rows() -> None:
    pack = _pack(include_archgen=True)
    pack_sha = hashlib.sha256(canonical_reacc_input_pack_bytes(pack)).hexdigest()
    dense, sparse = _convert(pack, pack_sha)
    assert [row["corpus_ordinals"] for row in dense["queries"]] == [[0, 1], [0]]
    assert [row["actual_vector_hit_count"] for row in dense["queries"]] == [16, 8]
    assert [row["corpus_ordinals"] for row in sparse["queries"]] == [[0, 1], [0]]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda payload: payload["queries"][0].update(corpus_chunk_ids=[1, 0]), "corpus IDs"),
        (lambda payload: payload["queries"][0]["vector_hits"].pop(), "count"),
        (lambda payload: payload.update(model_revision="different"), "external lock"),
    ],
)
def test_dense_result_rejects_scope_order_set_and_identity_drift(
    tmp_path: Path,
    mutation: Any,
    message: str,
) -> None:
    pack = _pack()
    pack_path = tmp_path / "pack.json"
    pack_path.write_bytes(canonical_reacc_input_pack_bytes(pack))
    pack_sha = hashlib.sha256(pack_path.read_bytes()).hexdigest()
    payload = _dense_result(pack, pack_sha)
    mutation(payload)
    result_path = tmp_path / "dense-raw.json"
    result_sha = _write(result_path, payload)
    with pytest.raises(ReACCOfficialResultError, match=message):
        load_reacc_official_dense_result(
            result_path,
            expected_sha256=result_sha,
            input_pack=pack,
            input_pack_sha256=pack_sha,
            expected_backend_version=DENSE_BACKEND_VERSION,
            expected_model_revision=DENSE_MODEL_REVISION,
            expected_model_checksum_sha256=DENSE_MODEL_SHA,
        )


def test_strict_load_rejects_duplicate_keys_nan_and_symlink(tmp_path: Path) -> None:
    pack = _pack()
    pack_path = tmp_path / "pack.json"
    pack_path.write_bytes(canonical_reacc_input_pack_bytes(pack))
    pack_sha = hashlib.sha256(pack_path.read_bytes()).hexdigest()

    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schema":"x","schema":"y"}', encoding="utf-8")
    duplicate_sha = hashlib.sha256(duplicate.read_bytes()).hexdigest()
    with pytest.raises(ReACCOfficialResultError, match="duplicate"):
        load_reacc_official_dense_result(
            duplicate,
            expected_sha256=duplicate_sha,
            input_pack=pack,
            input_pack_sha256=pack_sha,
            expected_backend_version=DENSE_BACKEND_VERSION,
            expected_model_revision=DENSE_MODEL_REVISION,
            expected_model_checksum_sha256=DENSE_MODEL_SHA,
        )

    nan_payload = _dense_result(pack, pack_sha)
    nan_payload["queries"][0]["scores"][0]["vector_scores"][0] = float("nan")
    nan_path = tmp_path / "nan.json"
    nan_path.write_text(json.dumps(nan_payload), encoding="utf-8")
    with pytest.raises(ReACCOfficialResultError, match="non-finite"):
        load_reacc_official_dense_result(
            nan_path,
            expected_sha256=hashlib.sha256(nan_path.read_bytes()).hexdigest(),
            input_pack=pack,
            input_pack_sha256=pack_sha,
            expected_backend_version=DENSE_BACKEND_VERSION,
            expected_model_revision=DENSE_MODEL_REVISION,
            expected_model_checksum_sha256=DENSE_MODEL_SHA,
        )

    link = tmp_path / "linked-pack.json"
    link.symlink_to(pack_path)
    with pytest.raises(ReACCOfficialResultError, match="symbolic"):
        load_reacc_input_pack_file(link, expected_sha256=pack_sha)


def test_raw_result_schemas_are_strict_json() -> None:
    for name in (
        "reacc_official_dense_result.schema.json",
        "reacc_official_sparse_result.schema.json",
        "reacc_official_result_conversion_receipt.schema.json",
    ):
        payload = json.loads((ROOT / "artifacts" / "baselines" / name).read_text(encoding="utf-8"))
        assert payload["additionalProperties"] is False


def test_cli_converts_pair_without_overwrite_or_api() -> None:
    with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
        root = Path(directory)
        pack = _pack()
        pack_path = root / "pack.json"
        pack_path.write_bytes(canonical_reacc_input_pack_bytes(pack))
        pack_sha = hashlib.sha256(pack_path.read_bytes()).hexdigest()
        dense_path = root / "dense-raw.json"
        sparse_path = root / "sparse-raw.json"
        dense_sha = _write(dense_path, _dense_result(pack, pack_sha))
        sparse_sha = _write(sparse_path, _sparse_result(pack, pack_sha))
        dense_output = root / "published" / "dense.json"
        sparse_output = root / "published" / "sparse.json"
        receipt_output = root / "published" / "conversion-receipt.json"
        command = [
            sys.executable,
            str(CLI),
            "--input-pack",
            str(pack_path.relative_to(ROOT)),
            "--input-pack-sha256",
            pack_sha,
            "--dense-result",
            str(dense_path.relative_to(ROOT)),
            "--dense-result-sha256",
            dense_sha,
            "--sparse-result",
            str(sparse_path.relative_to(ROOT)),
            "--sparse-result-sha256",
            sparse_sha,
            "--dense-output",
            str(dense_output.relative_to(ROOT)),
            "--sparse-output",
            str(sparse_output.relative_to(ROOT)),
            "--conversion-receipt",
            str(receipt_output.relative_to(ROOT)),
            "--dense-backend-version",
            DENSE_BACKEND_VERSION,
            "--dense-model-revision",
            DENSE_MODEL_REVISION,
            "--dense-model-checksum-sha256",
            DENSE_MODEL_SHA,
            "--sparse-backend-version",
            SPARSE_BACKEND_VERSION,
            "--sparse-backend-config-sha256",
            SPARSE_CONFIG_SHA,
        ]
        without_gate = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
        assert without_gate.returncode == 2
        assert "--no-api is required" in without_gate.stderr

        environment_command = list(command)
        environment_command[environment_command.index("--input-pack") + 1] = ".env"
        environment_result = subprocess.run(
            [*environment_command, "--no-api"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        assert environment_result.returncode == 2
        assert "environment file" in environment_result.stderr

        absolute_receipt_command = list(command)
        absolute_receipt_command[absolute_receipt_command.index("--conversion-receipt") + 1] = str(receipt_output)
        absolute_receipt_result = subprocess.run(
            [*absolute_receipt_command, "--no-api"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        assert absolute_receipt_result.returncode == 2
        assert "project-relative" in absolute_receipt_result.stderr

        receipt_output.parent.mkdir(parents=True)
        receipt_output.write_text("{}\n", encoding="utf-8")
        conflict = subprocess.run([*command, "--no-api"], cwd=ROOT, text=True, capture_output=True, check=False)
        assert conflict.returncode == 2
        assert not dense_output.exists() and not sparse_output.exists()
        receipt_output.unlink()

        completed = subprocess.run([*command, "--no-api"], cwd=ROOT, text=True, capture_output=True, check=False)
        assert completed.returncode == 0, completed.stderr
        receipt = json.loads(completed.stdout)
        assert receipt["schema"] == REACC_CONVERSION_RECEIPT_SCHEMA
        assert receipt["converter_version"] == REACC_OFFICIAL_CONVERTER_VERSION
        assert receipt["input_pack"]["sha256"] == pack_sha
        assert dense_output.is_file() and sparse_output.is_file() and receipt_output.is_file()
        receipt_sha = hashlib.sha256(receipt_output.read_bytes()).hexdigest()
        loaded = load_reacc_conversion_receipt(receipt_output, project_root=ROOT, expected_sha256=receipt_sha)
        assert loaded.payload == receipt

        repeated = subprocess.run([*command, "--no-api"], cwd=ROOT, text=True, capture_output=True, check=False)
        assert repeated.returncode == 2
        assert "refusing to overwrite" in repeated.stderr

        dense_before = dense_output.read_bytes()
        sparse_before = sparse_output.read_bytes()
        receipt_output.unlink()
        sparse_output.unlink()
        repaired = subprocess.run([*command, "--no-api"], cwd=ROOT, text=True, capture_output=True, check=False)
        assert repaired.returncode == 0, repaired.stderr
        assert dense_output.read_bytes() == dense_before
        assert sparse_output.read_bytes() == sparse_before
        assert receipt_output.is_file()

        # With no commit marker, a byte-for-byte exact partial is repairable;
        # drift is never overwritten and no new marker is committed.
        receipt_output.unlink()
        sparse_output.unlink()
        drifted = b"user-owned-drift\n"
        dense_output.write_bytes(drifted)
        mismatch = subprocess.run([*command, "--no-api"], cwd=ROOT, text=True, capture_output=True, check=False)
        assert mismatch.returncode == 2
        assert "exact repair bytes" in mismatch.stderr
        assert dense_output.read_bytes() == drifted
        assert not sparse_output.exists() and not receipt_output.exists()


def test_conversion_receipt_loader_rejects_unknown_duplicate_nan_unsafe_and_symlink() -> None:
    with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
        root = Path(directory)
        pack = _pack()
        pack_path = root / "pack.json"
        pack_path.write_bytes(canonical_reacc_input_pack_bytes(pack))
        pack_sha = hashlib.sha256(pack_path.read_bytes()).hexdigest()
        dense_raw_path = root / "dense-raw.json"
        sparse_raw_path = root / "sparse-raw.json"
        dense_raw_sha = _write(dense_raw_path, _dense_result(pack, pack_sha))
        sparse_raw_sha = _write(sparse_raw_path, _sparse_result(pack, pack_sha))
        dense, sparse = _convert(pack, pack_sha)
        dense_path = root / "dense-v2.json"
        sparse_path = root / "sparse-v2.json"
        dense_path.write_bytes(canonical_reacc_v2_bytes(dense))
        sparse_path.write_bytes(canonical_reacc_v2_bytes(sparse))
        receipt = {
            "schema": REACC_CONVERSION_RECEIPT_SCHEMA,
            "source_revision": REACC_SOURCE_REVISION,
            "converter_version": REACC_OFFICIAL_CONVERTER_VERSION,
            "input_pack": {"path": pack_path.relative_to(ROOT).as_posix(), "sha256": pack_sha},
            "raw_results": {
                "dense": {"path": dense_raw_path.relative_to(ROOT).as_posix(), "sha256": dense_raw_sha},
                "sparse": {"path": sparse_raw_path.relative_to(ROOT).as_posix(), "sha256": sparse_raw_sha},
            },
            "v2_artifacts": {
                "dense": {
                    "path": dense_path.relative_to(ROOT).as_posix(),
                    "sha256": hashlib.sha256(dense_path.read_bytes()).hexdigest(),
                },
                "sparse": {
                    "path": sparse_path.relative_to(ROOT).as_posix(),
                    "sha256": hashlib.sha256(sparse_path.read_bytes()).hexdigest(),
                },
            },
            "identities": {
                "dense": {
                    "backend_id": REACC_DENSE_BACKEND_ID,
                    "backend_version": DENSE_BACKEND_VERSION,
                    "model_id": REACC_DENSE_MODEL_ID,
                    "model_revision": DENSE_MODEL_REVISION,
                    "model_checksum_sha256": DENSE_MODEL_SHA,
                },
                "sparse": {
                    "backend_id": REACC_SPARSE_BACKEND_ID,
                    "backend_version": SPARSE_BACKEND_VERSION,
                    "backend_config_sha256": SPARSE_CONFIG_SHA,
                },
            },
        }
        receipt_path = root / "receipt.json"
        receipt_raw = canonical_reacc_conversion_receipt_bytes(receipt)
        validate_reacc_conversion_receipt(receipt)
        receipt_path.write_bytes(receipt_raw)
        loaded = load_reacc_conversion_receipt(
            receipt_path,
            project_root=ROOT,
            expected_sha256=hashlib.sha256(receipt_raw).hexdigest(),
        )
        assert loaded.payload == receipt

        unknown = root / "unknown.json"
        unknown_payload = {**receipt, "unknown": True}
        unknown.write_text(json.dumps(unknown_payload), encoding="utf-8")
        with pytest.raises(ReACCOfficialResultError, match="missing or unknown"):
            load_reacc_conversion_receipt(unknown, project_root=ROOT)

        duplicate = root / "duplicate-receipt.json"
        duplicate.write_text('{"schema":"x","schema":"y"}', encoding="utf-8")
        with pytest.raises(ReACCOfficialResultError, match="duplicate"):
            load_reacc_conversion_receipt(duplicate, project_root=ROOT)

        nonfinite = root / "nonfinite-receipt.json"
        nonfinite.write_text('{"schema":NaN}', encoding="utf-8")
        with pytest.raises(ReACCOfficialResultError, match="non-finite"):
            load_reacc_conversion_receipt(nonfinite, project_root=ROOT)

        unsafe = root / "unsafe.json"
        unsafe_payload = json.loads(json.dumps(receipt))
        unsafe_payload["input_pack"]["path"] = "../pack.json"
        unsafe.write_text(json.dumps(unsafe_payload), encoding="utf-8")
        with pytest.raises(ReACCOfficialResultError, match="normalized and project-relative"):
            load_reacc_conversion_receipt(unsafe, project_root=ROOT)

        linked = root / "linked-receipt.json"
        linked.symlink_to(receipt_path)
        with pytest.raises(ReACCOfficialResultError, match="symbolic"):
            load_reacc_conversion_receipt(linked, project_root=ROOT)


def test_conversion_bundle_publication_rolls_back_on_link_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = importlib.util.spec_from_file_location("archgen_reacc_converter_cli", CLI)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    staged = []
    for ordinal in range(3):
        temporary = tmp_path / f"temporary-{ordinal}.json"
        destination = tmp_path / f"destination-{ordinal}.json"
        temporary.write_text("{}\n", encoding="utf-8")
        staged.append((temporary, destination))
    original_link = module.os.link
    calls = 0

    def fail_second_link(source: Path, destination: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected publication failure")
        original_link(source, destination)

    monkeypatch.setattr(module.os, "link", fail_second_link)
    with pytest.raises(OSError, match="injected"):
        module._publish_bundle(
            tuple(staged),
            receipt_sha256=hashlib.sha256(staged[-1][0].read_bytes()).hexdigest(),
        )
    assert not any(destination.exists() for _, destination in staged)
    assert not any(temporary.exists() for temporary, _ in staged)

    tamper_staged = []
    for ordinal in range(3):
        temporary = tmp_path / f"tamper-temporary-{ordinal}.json"
        destination = tmp_path / f"tamper-destination-{ordinal}.json"
        temporary.write_text("{}\n", encoding="utf-8")
        tamper_staged.append((temporary, destination))
    calls = 0

    def tamper_before_marker(source: Path, destination: Path) -> None:
        nonlocal calls
        calls += 1
        original_link(source, destination)
        if calls == 2:
            first_destination = tamper_staged[0][1]
            first_destination.unlink()
            first_destination.write_text('{"drift":true}\n', encoding="utf-8")

    monkeypatch.setattr(module.os, "link", tamper_before_marker)
    with pytest.raises(ReACCOfficialResultError, match="exact repair bytes"):
        module._publish_bundle(
            tuple(tamper_staged),
            receipt_sha256=hashlib.sha256(tamper_staged[-1][0].read_bytes()).hexdigest(),
        )
    assert not any(destination.exists() for _, destination in tamper_staged)
    assert not any(temporary.exists() for temporary, _ in tamper_staged)

    monkeypatch.setattr(module.os, "link", original_link)
    invalid_staged = []
    for ordinal in range(3):
        temporary = tmp_path / f"invalid-temporary-{ordinal}.json"
        destination = tmp_path / f"invalid-destination-{ordinal}.json"
        temporary.write_text("{}\n", encoding="utf-8")
        invalid_staged.append((temporary, destination))
    receipt_sha = hashlib.sha256(invalid_staged[-1][0].read_bytes()).hexdigest()
    with pytest.raises(ReACCOfficialResultError):
        module._publish_bundle(tuple(invalid_staged), receipt_sha256=receipt_sha)
    assert not any(destination.exists() for _, destination in invalid_staged)
    assert not any(temporary.exists() for temporary, _ in invalid_staged)
