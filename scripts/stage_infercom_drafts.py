#!/usr/bin/env python3
"""Stage DeepSeek InferCom drafts, seal provenance, and emit replay JSON.

No call is made unless a positive hard cost limit and the explicit
``CONFIRM_INFERCOM_DRAFT_STAGE=YES`` environment acknowledgement are both
present.  ``--no-api`` is cache-only and is safe for validating an already
populated append-only request ledger.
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
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    fingerprint,
    sha256_file,
    sha256_resolved_tree,
)
from archgen.config import ExperimentConfig, MethodSpec, load_config  # noqa: E402
from archgen.datasets import benchmark_targets, dataset_manifest, load_crosscodeeval  # noqa: E402
from archgen.infercom_drafts import (  # noqa: E402
    INFERCOM_DRAFT_REPLAY_SCHEMA,
    INFERCOM_SOURCE_REVISION,
    load_infercom_draft_replay_artifact,
)
from archgen.leakage import LeakageGuard  # noqa: E402
from archgen.models import CostGuard, DeepSeekGenerator, DeepSeekTokenCounter  # noqa: E402
from archgen.prompts import build_draft_prompt, postprocess_code_only  # noqa: E402
from archgen.runner import (  # noqa: E402
    _artifact_template_path,
    _infercom_draft_generation_parameters,
    _infercom_task_hash,
)
from archgen.task_view import SharedSafeRepository, TaskVisibleRepository  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--max-cost", required=True, type=float, help="Hard USD ceiling; must be positive for API mode.")
    parser.add_argument("--no-api", action="store_true", help="Require every draft to exist in the request ledger.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    return parser


def _infercom_spec(config: ExperimentConfig) -> MethodSpec:
    matches = [method for method in config.methods if method.name == "infercom"]
    if len(matches) != 1 or matches[0].fidelity != "upstream":
        raise ValueError("draft staging requires exactly one upstream InferCom baseline")
    return matches[0]


def _request_fingerprint(
    config: ExperimentConfig,
    prompt: str,
    metadata: Mapping[str, Any],
) -> str:
    return fingerprint(
        config.llm.model_id,
        prompt,
        metadata,
        {
            "temperature": config.llm.temperature,
            "top_p": config.llm.top_p,
            "max_tokens": config.llm.max_output_tokens,
            "thinking": config.llm.thinking,
        },
    )


def _publish_exclusive(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
        raise ValueError("draft replay output cannot use symbolic links")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    except FileExistsError as error:
        if path.is_file() and not path.is_symlink() and path.read_bytes() == raw:
            return
        raise FileExistsError("refusing to overwrite a different draft replay artifact") from error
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
    """Publish once, or validate and reuse the first staging manifest."""

    relative_path = "stage_manifest.json"
    path = store.root / relative_path
    expected_keys = set(immutable_fields) | {"environment"}
    if path.exists() or path.is_symlink():
        store.validate_existing(relative_path)
        try:
            restored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("resumed InferCom stage manifest is not valid JSON") from error
        if not isinstance(restored, dict) or set(restored) != expected_keys:
            raise ValueError("resumed InferCom stage manifest has an invalid shape")
        if any(restored.get(key) != value for key, value in immutable_fields.items()):
            raise ValueError("resumed InferCom stage manifest does not match reconstructed inputs")
        environment = restored.get("environment")
        if (
            not isinstance(environment, dict)
            or not _REQUIRED_ENVIRONMENT_FIELDS.issubset(environment)
            or not isinstance(environment.get("created_at"), str)
            or not environment["created_at"]
        ):
            raise ValueError("resumed InferCom stage manifest has an invalid environment receipt")
        return restored

    payload = {**dict(immutable_fields), "environment": environment_manifest(ROOT)}
    store.write_json(relative_path, payload)
    return payload


def _ledger_success_rows(
    path: Path,
) -> tuple[dict[str, Any], dict[str, tuple[int, str]], dict[str, float]]:
    rows: dict[str, Any] = {}
    locations: dict[str, tuple[int, str]] = {}
    network_seconds: dict[str, float] = {}
    active_network_seconds: dict[str, float] = {}
    for index, line in enumerate(path.read_bytes().splitlines()):
        if not line.strip():
            continue
        value = json.loads(line.decode("utf-8"))
        if isinstance(value, dict):
            request_fingerprint = str(value.get("request_fingerprint", ""))
            if (
                request_fingerprint
                and value.get("status") == "started"
                and int(value.get("attempt", 0) or 0) == 1
            ):
                active_network_seconds[request_fingerprint] = 0.0
            if request_fingerprint and value.get("status") in {"success", "failure"}:
                active_network_seconds[request_fingerprint] = active_network_seconds.get(
                    request_fingerprint, 0.0
                ) + float(
                    value.get("network_seconds", 0.0) or 0.0
                )
                if value.get("status") == "success":
                    network_seconds[request_fingerprint] = active_network_seconds[request_fingerprint]
        if isinstance(value, dict) and value.get("status") == "success":
            request_fingerprint = str(value.get("request_fingerprint", ""))
            rows[request_fingerprint] = value
            locations[request_fingerprint] = (index, hashlib.sha256(line).hexdigest())
    return rows, locations, network_seconds


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    if not args.no_api and (args.max_cost <= 0 or os.getenv("CONFIRM_INFERCOM_DRAFT_STAGE") != "YES"):
        raise SystemExit("API staging requires --max-cost > 0 and CONFIRM_INFERCOM_DRAFT_STAGE=YES")

    config = load_config(args.config)
    if config.dataset.language != "python":
        raise SystemExit("upstream InferCom draft staging is Python-only")
    spec = _infercom_spec(config)
    counter = DeepSeekTokenCounter(config.tokenizer)
    counter.count("InferCom draft staging tokenizer preflight")
    tokenizer_snapshot = counter.local_snapshot_path()
    if (
        counter.approximate
        or config.tokenizer.snapshot_sha256 is None
        or tokenizer_snapshot is None
        or sha256_resolved_tree(
            tokenizer_snapshot,
            containment_root=tokenizer_snapshot.parent.parent,
        )
        != config.tokenizer.snapshot_sha256
    ):
        raise SystemExit("the reviewed DeepSeek tokenizer snapshot is unavailable or mismatched")
    if not args.no_api:
        if not os.getenv(config.llm.api_key_env):
            raise SystemExit("the configured DeepSeek credential environment is absent")
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if dirty:
            raise SystemExit("formal draft staging requires a clean committed worktree")
    all_records = load_crosscodeeval(ROOT / config.dataset.task_file, language="python")
    if len(all_records) != config.dataset.expected_tasks:
        raise SystemExit(
            "draft sealing requires the complete configured dataset; refusing to publish a partial collection"
        )
    records = all_records
    targets = benchmark_targets(all_records)

    run_root = create_run_root(
        ROOT / "runs" / "infercom-draft-staging",
        run_id=args.run_id,
        resume=args.resume,
    )
    if (run_root / "stage_complete.json").exists():
        raise SystemExit("this staging run is already sealed; use its immutable draft artifact")
    ledger_path = run_root / "request_ledger.jsonl"
    ledger = RequestLedger(ledger_path)
    cost_guard = CostGuard(args.max_cost)
    cost_guard.restore(ledger.committed_cost_usd())
    generator = DeepSeekGenerator(
        config.llm,
        counter,
        ledger=ledger,
        cost_guard=cost_guard,
        no_api=args.no_api,
    )

    staged: dict[str, dict[str, Any]] = {}

    def stage(record: Any) -> tuple[str, dict[str, Any]]:
        repository_root = (ROOT / config.dataset.repositories_root / record.task.repository).resolve()
        base = SharedSafeRepository(
            repository_root,
            repository=record.task.repository,
            language="python",
            opaque_paths=targets.get(record.task.repository, ()),
        )
        view = TaskVisibleRepository(base, record.task)
        repository_revision = view.revision().revision
        view_hash = view.view_hash()
        task_hash = _infercom_task_hash(record.task)
        prompt = build_draft_prompt(record.task)
        guard = LeakageGuard.for_task(record.task, record.label)
        guard.audit_text(prompt, location="infercom_draft_stage_prompt")
        metadata = {
            "task_id": record.task.task_id,
            "method": "InferCom",
            "stage": "draft",
            "repository": record.task.repository,
            "repository_revision": repository_revision,
            "task_hash": task_hash,
            "view_hash": view_hash,
        }
        request_fp = _request_fingerprint(config, prompt, metadata)
        raw_response = generator.generate(prompt, request_metadata=metadata)
        guard.audit_text(raw_response, location="infercom_draft_stage_raw_response")
        postprocessed = postprocess_code_only(raw_response)
        guard.audit_text(postprocessed, location="infercom_staged_draft")
        return record.task.task_id, {
            "draft_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "postprocessed_draft": postprocessed,
            "postprocessed_draft_sha256": hashlib.sha256(postprocessed.encode("utf-8")).hexdigest(),
            "provider_id": str(spec.options["draft_provider_id"]),
            "model_id": config.llm.model_id,
            "generation_parameters": _infercom_draft_generation_parameters(config),
            "repository": record.task.repository,
            "repository_revision": repository_revision,
            "request_fingerprint": request_fp,
            "response_sha256": hashlib.sha256(raw_response.encode("utf-8")).hexdigest(),
            "task_hash": task_hash,
            "task_id": record.task.task_id,
            "view_hash": view_hash,
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(stage, record): record.task.task_id for record in records}
        for future in as_completed(futures):
            task_id, value = future.result()
            staged[task_id] = value

    success_rows, record_locations, network_totals = _ledger_success_rows(ledger_path)
    missing = sorted(
        value["request_fingerprint"] for value in staged.values() if value["request_fingerprint"] not in success_rows
    )
    if missing:
        raise RuntimeError("one or more staged drafts have no sealed successful request record")

    store = ArtifactStore(
        run_root,
        provenance={
            "config_fingerprint": config.fingerprint(),
            "run_id": run_root.name,
            "schema_version": "archgen.infercom-draft-stage.v1",
        },
    )
    if not ledger_path.exists():
        ledger_path.touch()
    store.seal_existing("request_ledger.jsonl", extra_provenance={"kind": "request_ledger"})
    dataset_value = asdict(dataset_manifest(ROOT / config.dataset.task_file, "python", all_records))
    stage_manifest_fields = {
        "schema_version": "archgen.infercom-draft-stage.v1",
        "run_id": run_root.name,
        "status": "requests_complete",
        "config_fingerprint": config.fingerprint(),
        "dataset": dataset_value,
        "selected_task_ids": sorted(staged),
        "request_ledger_sha256": sha256_file(ledger_path),
        "no_api": bool(args.no_api),
        "committed_cost_usd": cost_guard.committed_usd,
    }
    _load_or_write_stage_manifest(store, stage_manifest_fields)
    manifest_path = run_root / "stage_manifest.json"
    manifest_sha256 = sha256_file(manifest_path)
    ledger_sha256 = sha256_file(ledger_path)
    source_manifest_path = manifest_path.relative_to(ROOT).as_posix()
    source_ledger_path = ledger_path.relative_to(ROOT).as_posix()

    entries: list[dict[str, Any]] = []
    for value in staged.values():
        request_fp = str(value["request_fingerprint"])
        success = success_rows[request_fp]
        record_index, record_sha256 = record_locations[request_fp]
        timing = {
            "wall_seconds": float(success.get("wall_seconds", 0.0) or 0.0),
            "network_seconds": network_totals.get(request_fp, 0.0),
            "retry_count": max(0, int(success.get("attempts", 1) or 1) - 1),
            "cache_hit": False,
            "network": True,
        }
        entries.append(
            {
                **value,
                "timing": timing,
                "source": {
                    "run_id": run_root.name,
                    "run_manifest_path": source_manifest_path,
                    "run_manifest_sha256": manifest_sha256,
                    "request_ledger_path": source_ledger_path,
                    "request_ledger_sha256": ledger_sha256,
                    "request_ledger_record_index": record_index,
                    "request_ledger_record_sha256": record_sha256,
                },
            }
        )
    entries.sort(
        key=lambda entry: (
            entry["repository"],
            entry["task_id"],
            entry["repository_revision"],
            entry["task_hash"],
            entry["view_hash"],
            entry["draft_prompt_sha256"],
        )
    )
    artifact_payload = {
        "schema": INFERCOM_DRAFT_REPLAY_SCHEMA,
        "source_revision": INFERCOM_SOURCE_REVISION,
        "entries": entries,
    }
    raw = (json.dumps(artifact_payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    output = _artifact_template_path(
        ROOT,
        str(spec.options["draft_artifact"]),
        repository="",
        task_id="",
    )
    _publish_exclusive(output, raw)
    digest = hashlib.sha256(raw).hexdigest()
    load_infercom_draft_replay_artifact(output, expected_artifact_sha256=digest)
    store.write_json(
        "stage_complete.json",
        {
            "schema_version": "archgen.infercom-draft-stage-complete.v1",
            "status": "complete",
            "draft_artifact": output.relative_to(ROOT).as_posix(),
            "draft_artifact_sha256": digest,
            "entries": len(entries),
        },
    )
    print(
        json.dumps(
            {
                "draft_artifact_sha256": digest,
                "entries": len(entries),
                "status": "complete",
            },
            sort_keys=True,
        )
    )
    return 0


def _entrypoint() -> int:
    try:
        return main()
    except SystemExit:
        raise
    except Exception as error:
        # Provider exception messages may contain request details.  Emit only
        # the exception class so staging failures cannot disclose credentials
        # or source/prompt content through a traceback.
        print(
            json.dumps(
                {"error_type": type(error).__name__, "status": "failure"},
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(_entrypoint())
