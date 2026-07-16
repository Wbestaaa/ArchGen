#!/usr/bin/env python3
"""Stage exact ArchGen CandidateScopes for upstream retrieval artifacts.

The command is deliberately separate from the formal experiment.  It builds
the shared leakage-safe architecture, performs the real intent calls, seals
their request/timing receipts, and publishes one immutable scope replay.  A
later formal run must use ``live_verify`` and reproduce every sealed scope
before any task's final generation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archgen.artifacts import (  # noqa: E402
    ArtifactStore,
    RequestLedger,
    create_run_root,
    environment_manifest,
    is_regular_tree,
    sha256_file,
    sha256_resolved_tree,
    sha256_tree,
)
from archgen.config import load_config  # noqa: E402
from archgen.datasets import benchmark_targets, dataset_manifest, load_crosscodeeval  # noqa: E402
from archgen.leakage import LeakageGuard  # noqa: E402
from archgen.models import DeepSeekGenerator, DeterministicEmbedder, UniXcoderEmbedder  # noqa: E402
from archgen.reacc_input_pack import (  # noqa: E402
    REACC_CANDIDATE_SCOPE_MANIFEST_SCHEMA,
    load_reacc_candidate_scope_manifest,
    reacc_scope_protocol_fingerprint,
)
from archgen.runner import ExperimentRunner, RunOptions  # noqa: E402
from archgen.task_view import TaskVisibleRepository  # noqa: E402
from archgen.timing import SpanRecorder  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-cost", required=True, type=float)
    parser.add_argument("--no-api", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    return parser


def _project_path(path: Path, *, suffix: str | None = None) -> Path:
    candidate = path if path.is_absolute() else ROOT / path
    absolute = Path(os.path.abspath(candidate))
    if absolute == ROOT or ROOT not in absolute.parents:
        raise ValueError("staging paths must remain under the project root")
    current = ROOT
    for part in absolute.relative_to(ROOT).parts:
        current /= part
        if current.is_symlink():
            raise ValueError("staging paths cannot contain symbolic links")
    if any(part.lower() == ".env" or part.lower().startswith(".env.") for part in absolute.parts):
        raise ValueError("staging paths cannot be environment files")
    if suffix is not None and absolute.suffix != suffix:
        raise ValueError(f"staging output must use {suffix}")
    return absolute


def _publish_exclusive(path: Path, raw: bytes) -> None:
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == raw:
            return
        raise FileExistsError("refusing to overwrite a different scope replay")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    except FileExistsError as error:
        raise FileExistsError("refusing a concurrent scope replay overwrite") from error
    finally:
        temporary.unlink(missing_ok=True)


_REQUIRED_ENVIRONMENT_FIELDS = frozenset(
    {
        "created_at",
        "git_commit",
        "git_branch",
        "git_dirty",
        "git_status_short",
        "python",
        "java",
        "platform",
        "hardware",
        "dependencies",
    }
)


def _load_or_write_stage_manifest(
    store: ArtifactStore,
    immutable_fields: Mapping[str, Any],
) -> dict[str, Any]:
    """Publish once, or validate and reuse the first staging manifest.

    ``environment_manifest`` contains a collection timestamp.  Recomputing it
    during recovery would make an otherwise identical write non-idempotent and
    would also replace the authoritative first-run environment receipt.
    """

    relative_path = "stage_manifest.json"
    path = store.root / relative_path
    expected_keys = set(immutable_fields) | {"environment"}
    if path.exists() or path.is_symlink():
        store.validate_existing(relative_path)
        try:
            restored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("resumed scope-stage manifest is not valid JSON") from error
        if not isinstance(restored, dict) or set(restored) != expected_keys:
            raise ValueError("resumed scope-stage manifest has an invalid shape")
        if any(restored.get(key) != value for key, value in immutable_fields.items()):
            raise ValueError("resumed scope-stage manifest does not match reconstructed inputs")
        environment = restored.get("environment")
        if (
            not isinstance(environment, dict)
            or not _REQUIRED_ENVIRONMENT_FIELDS.issubset(environment)
            or not isinstance(environment.get("created_at"), str)
            or not environment["created_at"]
        ):
            raise ValueError("resumed scope-stage manifest has an invalid environment receipt")
        return restored

    payload = {**dict(immutable_fields), "environment": environment_manifest(ROOT)}
    store.write_json(relative_path, payload)
    return payload


def _preflight(runner: ExperimentRunner, *, no_api: bool) -> None:
    config = runner.config
    if config.dataset.language != "python":
        raise ValueError("official ReACC scope staging is Python-only")
    if not any(method.name == "reacc_archgen" and method.fidelity == "upstream" for method in config.methods):
        raise ValueError("scope staging requires an upstream ReACC+ArchGen method")
    weight = ROOT / config.embedding.checkpoint / "pytorch_model.bin"
    if (
        config.embedding.checkpoint_sha256 is None
        or config.embedding.checkpoint_tree_sha256 is None
        or not weight.is_file()
        or not is_regular_tree(weight.parent)
        or sha256_file(weight) != config.embedding.checkpoint_sha256
        or sha256_tree(weight.parent) != config.embedding.checkpoint_tree_sha256
    ):
        raise ValueError("the reviewed UniXcoder weight checksum is unavailable or mismatched")
    if config.static_analysis.run_enre and (
        config.static_analysis.python_source_tree_sha256 is None
        or not is_regular_tree(ROOT / "utils/ENRE-py")
        or sha256_tree(ROOT / "utils/ENRE-py") != config.static_analysis.python_source_tree_sha256
    ):
        raise ValueError("the reviewed Python ENRE source checksum is unavailable or mismatched")
    runner.counter.count("scope staging tokenizer preflight")
    if runner.counter.approximate:
        raise ValueError("the pinned DeepSeek tokenizer is unavailable locally")
    tokenizer_snapshot = runner.counter.local_snapshot_path()
    if (
        config.tokenizer.snapshot_sha256 is None
        or tokenizer_snapshot is None
        or sha256_resolved_tree(
            tokenizer_snapshot,
            containment_root=tokenizer_snapshot.parent.parent,
        )
        != config.tokenizer.snapshot_sha256
    ):
        raise ValueError("the reviewed DeepSeek tokenizer snapshot checksum is unavailable or mismatched")
    if not no_api:
        if not os.getenv(config.llm.api_key_env):
            raise ValueError("the configured DeepSeek credential environment is absent")
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if dirty:
            raise ValueError("formal scope staging requires a clean committed worktree")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.max_cost < 0 or (not args.no_api and args.max_cost <= 0):
            raise ValueError("API scope staging requires a positive hard cost limit")
        if not args.no_api and os.getenv("CONFIRM_ARCHGEN_SCOPE_STAGE") != "YES":
            raise ValueError("API staging requires CONFIRM_ARCHGEN_SCOPE_STAGE=YES")
        config_path = _project_path(args.config)
        output = _project_path(args.output, suffix=".json")
        if output.exists() or output.is_symlink():
            if not args.resume or output.is_symlink() or not output.is_file():
                raise FileExistsError("an existing scope replay is accepted only by --resume")
        config = load_config(config_path)
        runner = ExperimentRunner(
            config,
            project_root=ROOT,
            options=RunOptions(no_api=args.no_api, max_cost_usd=args.max_cost, workers=1),
        )
        _preflight(runner, no_api=args.no_api)
        all_records = load_crosscodeeval(runner.task_file, language="python")
        if len(all_records) != config.dataset.expected_tasks:
            raise ValueError("scope staging requires the complete configured dataset")
        targets = benchmark_targets(all_records)
        for record in all_records:
            root = runner.repositories_root / record.task.repository
            if not root.is_dir() or not (root / record.task.file_path).is_file():
                raise ValueError("scope staging requires every repository and target path")

        run_root = create_run_root(
            ROOT / "runs" / "archgen-scope-staging",
            run_id=args.run_id,
            resume=args.resume,
        )
        if (run_root / "stage_complete.json").exists():
            raise ValueError("this scope staging run is already finalized")
        if args.resume:
            historical_cost = sum(
                RequestLedger(path).committed_cost_usd()
                for path in sorted(run_root.rglob("*.jsonl"))
                if "request" in path.name
            )
            runner.cost_guard.restore(historical_cost)
        store = ArtifactStore(
            run_root,
            provenance={
                "config_fingerprint": config.fingerprint(),
                "run_id": run_root.name,
                "schema_version": "archgen.scope-stage.v1",
            },
        )
        offline = SpanRecorder(strict_names=True)
        bundles = runner._prepare_architectures(  # noqa: SLF001 - dedicated staging boundary
            all_records,
            all_records,
            targets,
            run_root,
            store,
            offline,
            method="ArchGen-Scope-Stage",
        )
        ledger = RequestLedger(run_root / "scope_requests.jsonl")
        generator = DeepSeekGenerator(
            config.llm,
            runner.counter,
            ledger=ledger,
            cost_guard=runner.cost_guard,
            no_api=args.no_api,
        )
        embedding_config = config.embedding.model_copy(
            update={"checkpoint": str(ROOT / config.embedding.checkpoint)}
        )
        embedder: Any = DeterministicEmbedder() if args.no_api else UniXcoderEmbedder(embedding_config)
        entries: list[dict[str, Any]] = []
        task_timings: list[dict[str, Any]] = []
        for record in all_records:
            base = runner._base_repository(record.task.repository, targets)  # noqa: SLF001
            view = TaskVisibleRepository(base, record.task)
            guard = LeakageGuard.for_task(record.task, record.label)
            recorder = SpanRecorder(strict_names=True)
            scope = runner._scope(  # noqa: SLF001
                record.task,
                bundles[record.task.repository],
                generator,
                embedder,
                recorder,
                warmup=False,
                repetition=0,
                guard=guard,
            )
            guard.audit_object(
                {"intent": scope.intent, "allowed_files": list(scope.allowed_files)},
                location="staged_archgen_scope",
            )
            entries.append(
                {
                    "repository": record.task.repository,
                    "task_id": record.task.task_id,
                    "repository_revision": view.revision().revision,
                    "view_hash": view.view_hash(),
                    "mode": scope.mode.value,
                    "current_module_id": scope.current_module_id,
                    "intent": scope.intent,
                    "external_budget": scope.external_budget,
                    "allowed_files": list(scope.allowed_files),
                }
            )
            task_timings.append(
                {
                    "repository": record.task.repository,
                    "task_id": record.task.task_id,
                    "events": [event.as_dict() for event in recorder.events],
                }
            )
        entries.sort(key=lambda row: (row["repository"], row["task_id"]))
        task_timings.sort(key=lambda row: (row["repository"], row["task_id"]))
        dataset_sha256 = sha256_file(runner.task_file)
        replay = {
            "schema": REACC_CANDIDATE_SCOPE_MANIFEST_SCHEMA,
            "scope_protocol_fingerprint": reacc_scope_protocol_fingerprint(config),
            "producer_config_fingerprint": config.fingerprint(),
            "dataset_sha256": dataset_sha256,
            "entries": entries,
        }
        raw = (
            json.dumps(replay, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode("utf-8")
        replay_sha256 = hashlib.sha256(raw).hexdigest()
        validation_copy = run_root / f".candidate_scope_validation.{uuid.uuid4().hex}.json"
        try:
            with validation_copy.open("xb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            load_reacc_candidate_scope_manifest(
                validation_copy,
                expected_sha256=replay_sha256,
                expected_scope_protocol_fingerprint=reacc_scope_protocol_fingerprint(config),
                expected_dataset_sha256=dataset_sha256,
            )
        finally:
            validation_copy.unlink(missing_ok=True)
        if not ledger.path.exists():
            ledger.path.touch()
        store.seal_existing("scope_requests.jsonl", extra_provenance={"kind": "scope_request_ledger"})
        details_path = run_root / "scope_stage_details.json"
        if details_path.is_file():
            store.validate_existing("scope_stage_details.json")
            prior_details = json.loads(details_path.read_text(encoding="utf-8"))
            if (
                prior_details.get("schema_version") != "archgen.scope-stage-details.v1"
                or prior_details.get("candidate_scope_sha256") != replay_sha256
                or prior_details.get("request_ledger_sha256") != sha256_file(ledger.path)
            ):
                raise ValueError("resumed scope-stage details do not match the reconstructed replay")
        else:
            store.write_json(
                "scope_stage_details.json",
                {
                    "schema_version": "archgen.scope-stage-details.v1",
                    "candidate_scope_sha256": replay_sha256,
                    "offline_events": [event.as_dict() for event in offline.events],
                    "task_timings": task_timings,
                    "request_ledger_sha256": sha256_file(ledger.path),
                },
            )
        _load_or_write_stage_manifest(
            store,
            {
                "schema_version": "archgen.scope-stage.v1",
                "status": "ready_to_publish",
                "config_fingerprint": config.fingerprint(),
                "scope_protocol_fingerprint": reacc_scope_protocol_fingerprint(config),
                "dataset": asdict(dataset_manifest(runner.task_file, "python", all_records)),
                "output": output.relative_to(ROOT).as_posix(),
                "output_sha256": replay_sha256,
                "no_api": bool(args.no_api),
                "provider": "deterministic-smoke" if args.no_api else config.llm.model_id,
                "committed_cost_usd": runner.cost_guard.committed_usd,
            },
        )
        _publish_exclusive(output, raw)
        load_reacc_candidate_scope_manifest(
            output,
            expected_sha256=replay_sha256,
            expected_scope_protocol_fingerprint=reacc_scope_protocol_fingerprint(config),
            expected_dataset_sha256=dataset_sha256,
        )
        store.write_json(
            "stage_complete.json",
            {
                "schema_version": "archgen.scope-stage-complete.v1",
                "status": "complete",
                "output": output.relative_to(ROOT).as_posix(),
                "output_sha256": replay_sha256,
            },
        )
    except Exception as error:
        print(json.dumps({"error_type": type(error).__name__, "status": "invalid"}), file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "artifact": output.relative_to(ROOT).as_posix(),
                "artifact_sha256": replay_sha256,
                "no_api": bool(args.no_api),
                "status": "complete",
                "tasks": len(entries),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
