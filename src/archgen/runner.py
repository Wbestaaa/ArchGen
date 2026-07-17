"""Unified, resumable runner for the ArchGen experiment matrix."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from .artifacts import (
    ArtifactStore,
    RequestLedger,
    create_run_root,
    environment_manifest,
    fingerprint,
    is_regular_tree,
    sha256_file,
    sha256_resolved_tree,
    sha256_tree,
    utc_now,
)
from .baseline_artifacts import (
    INFERCOM_SUMMARY_LOCK_KIND,
    REACC_DENSE_BACKEND_ID,
    REACC_DENSE_LOCK_KIND,
    REACC_DENSE_MODEL_ID,
    REACC_SPARSE_BACKEND_ID,
    REACC_SPARSE_LOCK_KIND,
    BaselineArtifactError,
    BaselineArtifactLockManifest,
    ReACCDenseScoreArtifact,
    ReACCSparseScoreArtifact,
    load_baseline_artifact_lock_manifest,
    load_infercom_summary_artifact,
    load_reacc_dense_score_artifact,
    load_reacc_sparse_score_artifact,
)
from .baselines import METHOD_SLUG_TO_NAME, get_method
from .coarse import CoarseConfig
from .config import ExperimentConfig, MethodSpec
from .dataset_lock import (
    DATASET_LOCK_SCHEMA,
    DATASET_SOURCE_REVISION_PREFIX,
    DEFAULT_DATASET_LOCK_PATH,
    DatasetLockError,
    verify_dataset_source,
)
from .datasets import (
    DatasetRecord,
    benchmark_targets,
    dataset_manifest,
    load_crosscodeeval,
)
from .dependency_lock import DependencyLockError, load_dependency_lock_manifest, verify_dependency_lock
from .evaluation import OfficialEvaluatorUnavailable, evaluate_batch, evaluate_completion, verify_vendored_evaluator
from .fine_retrieval import _infercom_queries
from .git_provenance import execution_affecting_ignored_paths
from .infercom_drafts import (
    InferComDraftReplayArtifact,
    InferComDraftReplayError,
    InferComDraftReplayGenerator,
    draft_prompt_sha256,
    load_infercom_draft_replay_artifact,
)
from .infercom_summary_pipeline import (
    InferComSummaryPipelineError,
    canonical_json_bytes,
    convert_infercom_summary_results,
    load_strict_json_object,
    validate_infercom_summary_conversion_manifest,
    validate_infercom_summary_input_pack,
    validate_infercom_summary_raw_results,
)
from .leakage import LeakageDetected, LeakageGuard
from .methods import InferComSummaryAdapter
from .models import (
    AmbiguousRequestError,
    CachingTextEmbedder,
    CostGuard,
    CostLimitExceeded,
    DeepSeekGenerator,
    DeepSeekTokenCounter,
    DeterministicEmbedder,
    InferComUniXcoderEmbedder,
    LocalTransformerCLSEmbedder,
    MockCodeGenerator,
    OpenAITextEmbedder,
    UniXcoderEmbedder,
    estimate_deepseek_cost,
)
from .pipeline import (
    ArchitectureBundle,
    build_architecture_bundle,
    bundle_as_dict,
    bundle_from_dict,
    coarse_scope,
    select_related_modules,
)
from .pipeline_prompts import (
    deterministic_file_responsibility,
    deterministic_intent,
    file_responsibility_prompt,
    intent_prompt,
    module_responsibility_prompt,
)
from .prompts import build_draft_prompt, postprocess_code_only
from .protocol import method_safety_deviations, safety_protocol_manifest
from .reacc_input_pack import (
    ReACCCandidateScopeManifest,
    ReACCInputPackError,
    load_reacc_candidate_scope_manifest,
    reacc_scope_protocol_fingerprint,
)
from .reacc_official_results import (
    ReACCOfficialResultError,
    load_reacc_conversion_receipt,
    load_reacc_input_pack_file,
)
from .recovery import FusionConfig
from .stages.step4_fine_retrieval import run_fine_retrieval
from .stages.step5_code_generation import construct_prompt, run_code_generation
from .static_analysis import (
    lexical_relations,
    parse_safe_enre,
    run_enre,
    safe_source_skeleton,
)
from .task_view import SharedSafeRepository, TaskVisibleRepository
from .timing import (
    COARSE_OFFLINE,
    COARSE_RETRIEVAL,
    FINAL_GENERATION,
    FINE_OFFLINE,
    FINE_RETRIEVAL,
    INTENT_API,
    INTENT_EMBEDDING,
    MODULE_RANKING,
    TASK_VIEW,
    TOTAL_OFFLINE,
    TOTAL_ONLINE,
    SpanRecorder,
    summarize_samples,
)
from .types import CandidateScope, CompletionTask, EvidenceFragment
from .upstream_producer import UpstreamProducerError, validate_upstream_producer_receipt

UPSTREAM_PRODUCER_RECEIPT_LOCK_SCHEMA = "archgen.upstream-producer-receipt-lock/v1"


# ---------------------------------------------------------------------------
# Application contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RunOptions:
    task_ids: tuple[str, ...] = ()
    limit: int | None = None
    resume: bool = False
    run_id: str | None = None
    output_dir: str | None = None
    no_api: bool | None = None
    dry_run: bool | None = None
    seed: int | None = None
    workers: int | None = None
    max_cost_usd: float | None = None
    validation_only: bool = False


@dataclass(frozen=True, slots=True)
class ResolvedRuntime:
    no_api: bool
    dry_run: bool
    seed: int
    workers: int
    max_cost_usd: float
    output_dir: Path
    warmup_runs: int
    repetitions: int
    fail_fast: bool


@dataclass(frozen=True, slots=True)
class PreparedMethod:
    """Method resources built inside the run-level measured offline span."""

    display_name: str
    config_tag: str
    relative_dir: Path
    method_dir: Path
    state_path: Path
    request_ledger: RequestLedger | None
    generator: Any | None
    architecture_embedder: Any | None
    fine_embedder: Any | None
    shard_caches: Mapping[str, dict[tuple[str, int], Any]]
    function_shard_caches: Mapping[str, dict[tuple[str, str], Any]]
    finalized_record: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class TaskBaselineAdapters:
    """Immutable, task-view-specific upstream baseline artifacts."""

    reacc_dense: ReACCDenseScoreArtifact | None = None
    reacc_sparse: ReACCSparseScoreArtifact | None = None
    infercom_summary: InferComSummaryAdapter | None = None
    infercom_draft: Any | None = None


# ---------------------------------------------------------------------------
# Provider and baseline safety adapters
# ---------------------------------------------------------------------------


class _AuditedInferComSummaryAdapter:
    """Evaluator-owned guard around every derived InferCom summary string."""

    def __init__(self, delegate: Any, guard: LeakageGuard) -> None:
        self._delegate = delegate
        self._guard = guard
        self.model_id = delegate.model_id
        self.source_revision = delegate.source_revision
        self.artifact_sha256 = delegate.artifact_sha256

    def function_summary(self, record: Any) -> str:
        summary = self._delegate.function_summary(record)
        self._guard.audit_text(summary, location="infercom_function_summary_artifact")
        return summary

    def summarize_query(self, task_id: str, code: str) -> str:
        summary = self._delegate.summarize_query(task_id, code)
        self._guard.audit_text(summary, location="infercom_query_summary_artifact")
        return summary


def _audited_baseline_adapters(
    adapters: TaskBaselineAdapters,
    guard: LeakageGuard,
) -> TaskBaselineAdapters:
    summary = adapters.infercom_summary
    result = adapters
    if summary is not None:
        result = replace(result, infercom_summary=_AuditedInferComSummaryAdapter(summary, guard))
    if result.infercom_draft is not None:
        result = replace(result, infercom_draft=_AuditedDraftGenerator(result.infercom_draft, guard))
    return result


class _AuditedDraftGenerator:
    """Leakage-audit a sealed or live InferCom draft before retrieval uses it."""

    def __init__(self, delegate: Any, guard: LeakageGuard) -> None:
        self._delegate = delegate
        self._guard = guard
        self.model_id = delegate.model_id

    def generate(self, prompt: str, *, request_metadata: Mapping[str, Any] | None = None) -> str:
        result = self._delegate.generate(prompt, request_metadata=request_metadata)
        self._guard.audit_text(result, location="infercom_draft")
        return result

    def consume_diagnostics(self) -> dict[str, Any]:
        if hasattr(self._delegate, "consume_diagnostics"):
            return dict(self._delegate.consume_diagnostics())
        return {}


class _LiveVerifiedDraftGenerator:
    """Measure a real draft call while binding its result to a sealed replay.

    The sealed generator is invoked first, so a changed prompt/task contract
    fails before a provider request can be made.  The real provider response is
    normalized with the same code-only post-processor used by InferCom and must
    match the sealed draft byte-for-byte.  This preserves the paper method's
    online draft latency without allowing the dynamically generated draft to
    change the precomputed FSR-summary retrieval contract.
    """

    def __init__(self, live: Any, sealed: Any) -> None:
        self._live = live
        self._sealed = sealed
        self.model_id = live.model_id
        self.artifact_sha256 = getattr(sealed, "artifact_sha256", None)
        self._diagnostics: dict[str, Any] | None = None

    def generate(self, prompt: str, *, request_metadata: Mapping[str, Any] | None = None) -> str:
        sealed = self._sealed.generate(prompt, request_metadata=request_metadata)
        raw = self._live.generate(prompt, request_metadata=request_metadata)
        actual = postprocess_code_only(raw)
        if actual != sealed:
            raise InferComDraftReplayError(
                "live InferCom draft differs from its sealed retrieval contract"
            )
        live_diagnostics = (
            dict(self._live.consume_diagnostics())
            if hasattr(self._live, "consume_diagnostics")
            else {}
        )
        sealed_diagnostics = (
            dict(self._sealed.consume_diagnostics())
            if hasattr(self._sealed, "consume_diagnostics")
            else {}
        )
        self._diagnostics = {
            **live_diagnostics,
            "live_verified": True,
            "sealed_artifact_sha256": self.artifact_sha256,
            "sealed_replay": sealed_diagnostics,
        }
        return actual

    def consume_diagnostics(self) -> dict[str, Any]:
        result = dict(self._diagnostics or {})
        self._diagnostics = None
        return result


def _apply_provider_diagnostics(
    span: Any,
    observations: Mapping[str, Mapping[str, Any]],
) -> None:
    """Attach aggregate cache/network/retry facts to one measured span."""

    materialized = {name: dict(value) for name, value in observations.items() if value}
    if not materialized:
        return
    span.mark_cache_hit(
        all(
            bool(value.get("cache_hit", False)) and not bool(value.get("network", False))
            for value in materialized.values()
        )
    )
    span.network = any(bool(value.get("network", False)) for value in materialized.values())
    span.add_retry(sum(int(value.get("retry_count", 0)) for value in materialized.values()))
    span.annotate(provider_diagnostics=materialized)


class HCPDependencyProvenanceError(RuntimeError):
    """Formal Java HCP dependency evidence is absent or unverifiable."""


# ---------------------------------------------------------------------------
# Project paths and immutable baseline artifacts
# ---------------------------------------------------------------------------


def _resolve(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _component(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._+-]+", "-", value).strip("-")
    return normalized or "unnamed"


def _artifact_template_path(
    project_root: Path,
    template: str,
    *,
    repository: str,
    task_id: str,
) -> Path:
    """Resolve a validated artifact template without permitting path escape."""

    root = project_root.resolve()
    relative = template.replace("{repository}", _component(repository)).replace("{task_id}", _component(task_id))
    path = Path(os.path.abspath(root / relative))
    try:
        components = path.relative_to(root).parts
    except ValueError as error:
        raise BaselineArtifactError("baseline artifact template escapes the project root") from error
    if not components:
        raise BaselineArtifactError("baseline artifact template escapes the project root")
    current = root
    for part in components:
        current = current / part
        if current.is_symlink():
            raise BaselineArtifactError("baseline artifact template cannot use symbolic links")
    resolved = path.resolve(strict=False)
    if resolved == root or root not in resolved.parents:
        raise BaselineArtifactError("baseline artifact template escapes the project root")
    return path


def _verify_expected_artifact_sha256(artifact: Any, expected: Any, label: str) -> None:
    if expected is not None and artifact.artifact_sha256 != str(expected):
        raise BaselineArtifactError(f"{label} file checksum does not match the configured SHA-256")


def _load_method_artifact_lock(
    spec: MethodSpec,
    project_root: Path,
) -> BaselineArtifactLockManifest:
    try:
        relative = str(spec.options["artifact_lock_manifest"])
    except KeyError as error:
        raise BaselineArtifactError("formal baseline is missing its artifact lock manifest") from error
    path = _artifact_template_path(project_root, relative, repository="", task_id="")
    expected = spec.options.get("artifact_lock_manifest_sha256")
    return load_baseline_artifact_lock_manifest(
        path,
        project_root=project_root,
        expected_sha256=None if expected is None else str(expected),
    )


def _load_infercom_draft_artifact(
    spec: MethodSpec,
    project_root: Path,
) -> InferComDraftReplayArtifact:
    try:
        relative = str(spec.options["draft_artifact"])
        expected = str(spec.options["draft_artifact_sha256"])
    except KeyError as error:
        raise BaselineArtifactError("formal InferCom is missing its sealed draft artifact") from error
    path = _artifact_template_path(project_root, relative, repository="", task_id="")
    try:
        return load_infercom_draft_replay_artifact(path, expected_artifact_sha256=expected)
    except InferComDraftReplayError as error:
        raise BaselineArtifactError("sealed InferCom draft artifact failed validation") from error


def _locked_artifact_sha256(
    lock: BaselineArtifactLockManifest,
    *,
    kind: str,
    project_root: Path,
    repository: str,
    task_id: str,
    repository_revision: str,
    path: Path,
) -> str:
    try:
        relative = path.resolve(strict=False).relative_to(project_root.resolve()).as_posix()
    except ValueError as error:
        raise BaselineArtifactError("baseline artifact path is outside the project root") from error
    return lock.entry(
        kind=kind,
        repository=repository,
        task_id=task_id,
        repository_revision=repository_revision,
        path=relative,
    ).artifact_sha256


def _infercom_task_hash(task: CompletionTask) -> str:
    """Hash only the method-visible task capability used to stage a draft."""

    return fingerprint(
        {
            "task_id": task.task_id,
            "repository": task.repository,
            "language": task.language,
            "file_path": task.file_path,
            "prefix": task.prefix,
            "cursor_prefix": task.cursor_prefix,
            "cursor_line": task.cursor_line,
            "metadata": dict(task.metadata),
        }
    )


def _infercom_draft_generation_parameters(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "temperature": config.llm.temperature,
        "top_p": config.llm.top_p,
        "n": config.llm.candidates,
        "max_tokens": config.llm.max_output_tokens,
        "thinking": {"type": config.llm.thinking},
    }


def _java_tree_sitter_dependencies(
    visible_prefix: str,
    available_paths: Sequence[str],
    *,
    target_path: str,
) -> tuple[str, ...]:
    """Resolve Java imports from a prefix-only overlay with tree-sitter.

    Only path names and ``visible_prefix`` are consumed.  In particular, the
    target file on disk is never opened.  Fully qualified imports are matched
    against repository-relative paths (including conventional source-root
    prefixes such as ``src/main/java``).  Ambiguous in-repository matches fail
    closed instead of silently selecting one source set.
    """

    try:
        import tree_sitter_java
        from tree_sitter import Language, Parser
    except (ImportError, OSError) as error:
        raise RuntimeError("Java HCP faithful_port requires the tree-sitter-java parser") from error

    language = Language(tree_sitter_java.language())
    try:
        parser = Parser(language)
    except TypeError:  # tree-sitter < 0.25 compatibility
        parser = Parser()
        parser.language = language

    source = visible_prefix.encode("utf-8")
    # A Node does not own the native TSTree in every supported py-tree-sitter
    # release.  Keep the Tree alive for the complete traversal; extracting a
    # root from a temporary Tree can become a use-after-free in named_children.
    tree = parser.parse(source)
    root = tree.root_node
    import_nodes: list[Any] = []
    pending = [root]
    while pending:
        node = pending.pop()
        if node.type == "import_declaration":
            import_nodes.append(node)
            continue
        pending.extend(reversed(node.named_children))

    paths = tuple(sorted({path for path in available_paths if path != target_path}))

    def matching_paths(candidate: str) -> tuple[str, ...]:
        return tuple(path for path in paths if path == candidate or path.endswith(f"/{candidate}"))

    def resolve_type(parts: Sequence[str], *, statement: str) -> str | None:
        # Dropping trailing components supports nested types and static-member
        # imports (for example ``pkg.Outer.Inner`` or ``pkg.API.call``).
        for end in range(len(parts), 0, -1):
            candidate = f"{'/'.join(parts[:end])}.java"
            matches = matching_paths(candidate)
            if len(matches) > 1:
                raise RuntimeError(f"ambiguous in-repository Java import in safe prefix: {statement!r}")
            if matches:
                return matches[0]
        return None

    dependencies: set[str] = set()
    for node in sorted(import_nodes, key=lambda item: item.start_byte):
        statement = source[node.start_byte : node.end_byte].decode("utf-8", errors="strict").strip()
        match = re.fullmatch(
            r"import\s+(?:(static)\s+)?([A-Za-z_$][\w.$]*?)(\.\*)?\s*;",
            statement,
        )
        if match is None:
            raise RuntimeError(f"tree-sitter produced an unrecognized Java import declaration: {statement!r}")
        is_static = match.group(1) is not None
        qualified = match.group(2)
        is_wildcard = match.group(3) is not None
        parts = tuple(part for part in qualified.split(".") if part)
        if not parts:
            continue
        if is_wildcard and not is_static:
            package = "/".join(parts)
            dependencies.update(
                path
                for path in paths
                if path.endswith(".java")
                and (path.rpartition("/")[0] == package or path.rpartition("/")[0].endswith(f"/{package}"))
            )
            continue
        dependency = resolve_type(parts, statement=statement)
        if dependency is not None:
            dependencies.add(dependency)
    return tuple(sorted(dependencies))


def _runtime(config: ExperimentConfig, options: RunOptions) -> ResolvedRuntime:
    runtime = config.runtime
    workers = options.workers if options.workers is not None else runtime.workers
    max_cost = options.max_cost_usd if options.max_cost_usd is not None else runtime.max_cost_usd
    if workers < 1:
        raise ValueError("workers must be at least one")
    if not math.isfinite(max_cost) or max_cost < 0:
        raise ValueError("max cost must be finite and non-negative")
    return ResolvedRuntime(
        no_api=options.no_api if options.no_api is not None else runtime.no_api,
        dry_run=options.dry_run if options.dry_run is not None else runtime.dry_run,
        seed=options.seed if options.seed is not None else runtime.seed,
        workers=workers,
        max_cost_usd=max_cost,
        output_dir=Path(options.output_dir or runtime.output_dir),
        warmup_runs=runtime.warmup_runs,
        repetitions=runtime.repetitions,
        fail_fast=runtime.fail_fast,
    )


def _execution_mode(config: ExperimentConfig, runtime: ResolvedRuntime) -> str:
    if runtime.no_api:
        return "no_api_smoke"
    if any(method.fidelity in {"upstream", "faithful_port"} for method in config.methods):
        return "formal_api"
    return "api_pilot"


def _selected_records(records: Sequence[DatasetRecord], options: RunOptions) -> list[DatasetRecord]:
    selected_ids = frozenset(options.task_ids)
    if selected_ids:
        known = {record.task.task_id for record in records}
        missing = sorted(selected_ids - known)
        if missing:
            raise ValueError(f"unknown task IDs: {missing}")
    selected = [record for record in records if not selected_ids or record.task.task_id in selected_ids]
    if options.limit is not None:
        if options.limit < 0:
            raise ValueError("task limit cannot be negative")
        selected = selected[: options.limit]
    return selected


def _dataset_manifest_payload(
    project_root: Path,
    config: ExperimentConfig,
    task_file: Path,
    records: Sequence[DatasetRecord],
    *,
    source_records: Sequence[DatasetRecord] | None = None,
) -> dict[str, Any]:
    """Bind the ordinary task manifest to freshly re-verified source bytes.

    ``records`` may be a selected smoke subset, while the content-addressed
    source lock always covers the complete configured task file.  Callers can
    therefore pass the already loaded complete records as ``source_records``
    without changing the ordinary selected-task manifest.
    """

    payload = asdict(dataset_manifest(task_file, config.dataset.language, records))
    project_root_resolved = project_root.resolve()
    task_file_resolved = task_file.resolve()
    configured_task_file = _resolve(project_root, config.dataset.task_file).resolve()
    if configured_task_file != task_file_resolved:
        raise ValueError("dataset task file does not match the configured project path")
    try:
        portable_task_file = task_file_resolved.relative_to(project_root_resolved)
    except ValueError as exc:
        raise ValueError("dataset task file must be contained by the project root") from exc
    payload["path"] = portable_task_file.as_posix()
    payload["source_revision"] = config.dataset.source_revision
    if config.dataset.source_revision.startswith(DATASET_SOURCE_REVISION_PREFIX):
        verified = verify_dataset_source(
            project_root=project_root,
            language=config.dataset.language,
            task_file=config.dataset.task_file,
            repositories_root=config.dataset.repositories_root,
            expected_tasks=config.dataset.expected_tasks,
            expected_source_revision=config.dataset.source_revision,
            records=source_records,
        )
        payload["source_lock"] = {
            "path": verified.lock_path,
            "sha256": verified.lock_sha256,
            "schema_version": DATASET_LOCK_SCHEMA,
            "snapshot": dict(verified.entry),
        }
    return payload


def _requires_verified_java_hcp(config: ExperimentConfig) -> bool:
    return config.dataset.language == "java" and any(
        method.name.startswith("hcp") and method.fidelity == "faithful_port" for method in config.methods
    )


def _method_requires_architecture(config: ExperimentConfig, method: MethodSpec) -> bool:
    return method.name.endswith("_archgen") or (
        config.dataset.language == "java"
        and method.name.startswith("hcp")
        and method.fidelity == "faithful_port"
    )


def _required_locked_sources(config: ExperimentConfig) -> frozenset[str]:
    required = {"CrossCodeEval-evaluator"}
    if any(method.name.startswith("reacc") for method in config.methods):
        required.add("ReACC")
    if any(method.name.startswith("infercom") for method in config.methods):
        required.add("InferCom")
    if any(method.name.startswith("hcp") for method in config.methods):
        required.add("HCP-Coder")
    return frozenset(required)


_FORMAL_IGNORED_RESOURCE_ROOTS = frozenset(
    {
        ".agents",
        ".codex",
        ".idea",
        ".venv",
        ".vscode",
        "artifacts",
        "data",
        "htmlcov",
        "reports",
        "results",
        "runs",
        "utils",
    }
)
_FORMAL_SOURCE_ROOTS = frozenset({"baseline", "configs", "scripts", "src", "vendor"})


def _decode_nul_git_paths(raw: bytes) -> tuple[str, ...]:
    try:
        return tuple(part.decode("utf-8") for part in raw.split(b"\0") if part)
    except UnicodeDecodeError as error:
        raise ValueError("Git returned a non-UTF-8 path") from error


def _verify_formal_git_state(project_root: Path) -> list[str]:
    """Require one exact committed implementation with no hidden code.

    Ordinary ``git status`` intentionally omits ignored files, so the second
    query rejects ignored source/native/script pollution while allowing the
    separately locked datasets, checkpoints, generated artifacts, caches and
    virtual environment.
    """

    try:
        head = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD^{commit}"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ["formal execution requires a valid 40-character Git HEAD commit"]
    if re.fullmatch(r"[0-9a-f]{40}", head) is None:
        return ["formal execution requires a valid 40-character Git HEAD commit"]

    try:
        top_level = Path(
            subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=project_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        ).resolve(strict=True)
        if top_level != project_root.resolve(strict=True):
            return ["formal execution project root must be the committed Git top-level"]
        status = subprocess.run(
            [
                "git",
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
                "--ignore-submodules=none",
            ],
            cwd=project_root,
            check=True,
            capture_output=True,
        ).stdout
        ignored_raw = subprocess.run(
            ["git", "ls-files", "--others", "--ignored", "--exclude-standard", "-z"],
            cwd=project_root,
            check=True,
            capture_output=True,
        ).stdout
        ignored_execution = execution_affecting_ignored_paths(
            project_root,
            _decode_nul_git_paths(ignored_raw),
            excluded_top_levels=_FORMAL_IGNORED_RESOURCE_ROOTS,
            source_top_levels=_FORMAL_SOURCE_ROOTS,
        )
    except (OSError, subprocess.CalledProcessError, UnicodeError, ValueError):
        return ["formal execution could not verify the Git revision/worktree state"]

    errors: list[str] = []
    if status:
        errors.append("formal execution requires a clean, committed Git worktree")
    if ignored_execution:
        examples = ", ".join(repr(path) for path in ignored_execution[:3])
        suffix = "" if len(ignored_execution) <= 3 else f" (+{len(ignored_execution) - 3} more)"
        errors.append(
            "formal execution rejects ignored files that can affect execution: "
            + examples
            + suffix
        )
    return errors


def _verify_third_party_sources(config: ExperimentConfig, project_root: Path) -> list[str]:
    lock_path = project_root / "third_party.lock.json"
    if not lock_path.is_file():
        return ["third_party.lock.json is missing"]
    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ["third_party.lock.json is unreadable or invalid"]
    raw_sources = lock.get("sources", [])
    if not isinstance(raw_sources, list) or any(not isinstance(source, dict) for source in raw_sources):
        return ["third_party.lock.json sources must be a list of mappings"]
    sources = {str(source.get("name")): source for source in raw_sources}
    errors: list[str] = []
    for name in sorted(_required_locked_sources(config)):
        source = sources.get(name)
        if source is None:
            errors.append(f"third-party source is not locked: {name}")
            continue
        checksum = source.get("checksum")
        commit = str(source.get("commit", ""))
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            errors.append(f"third-party commit is invalid: {name}")
            continue
        if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            errors.append(f"third-party archive checksum is unverified: {name}")
            continue
        local_path = source.get("local_path")
        if not local_path:
            continue
        checkout = project_root / str(local_path)
        if not (checkout / ".git").exists():
            errors.append(f"locked source is not an independent checkout: {name}")
            continue
        try:
            head = subprocess.run(
                ["git", "-C", str(checkout), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            archive = subprocess.run(
                ["git", "-C", str(checkout), "archive", "--format=tar", commit],
                check=True,
                capture_output=True,
            ).stdout
            status = subprocess.run(
                [
                    "git",
                    "-C",
                    str(checkout),
                    "status",
                    "--porcelain=v1",
                    "--untracked-files=all",
                    "--ignore-submodules=none",
                ],
                check=True,
                capture_output=True,
            ).stdout
            ignored_raw = subprocess.run(
                [
                    "git",
                    "-C",
                    str(checkout),
                    "ls-files",
                    "--others",
                    "--ignored",
                    "--exclude-standard",
                    "-z",
                ],
                check=True,
                capture_output=True,
            ).stdout
            ignored_execution = execution_affecting_ignored_paths(
                checkout,
                _decode_nul_git_paths(ignored_raw),
            )
        except (OSError, subprocess.CalledProcessError, UnicodeError, ValueError):
            errors.append(f"cannot verify locked source checkout: {name}")
            continue
        if head != commit:
            errors.append(f"locked source checkout revision mismatch: {name}")
        if hashlib.sha256(archive).hexdigest() != checksum:
            errors.append(f"locked source archive checksum mismatch: {name}")
        if status:
            errors.append(f"locked source checkout is dirty: {name}")
        if ignored_execution:
            errors.append(f"locked source checkout has ignored executable pollution: {name}")
    if "CrossCodeEval-evaluator" in _required_locked_sources(config):
        try:
            verify_vendored_evaluator()
        except OfficialEvaluatorUnavailable as error:
            errors.append(f"vendored CrossCodeEval evaluator verification failed: {type(error).__name__}")
    return errors


def _third_party_source_identity(project_root: Path, family: str) -> tuple[str, str]:
    """Read the reviewed source commit/archive pair used by a producer receipt."""

    source_name = "ReACC" if family == "reacc" else "InferCom"
    path = project_root / "third_party.lock.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        sources = payload["sources"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise BaselineArtifactError("third-party source lock is unavailable for producer evidence") from error
    matches = [source for source in sources if isinstance(source, Mapping) and source.get("name") == source_name]
    if len(matches) != 1:
        raise BaselineArtifactError("producer source lock is absent or ambiguous")
    commit = matches[0].get("commit")
    archive = matches[0].get("checksum")
    if (
        not isinstance(commit, str)
        or re.fullmatch(r"[0-9a-f]{40}", commit) is None
        or not isinstance(archive, str)
        or re.fullmatch(r"[0-9a-f]{64}", archive) is None
    ):
        raise BaselineArtifactError("producer source commit/archive lock is malformed")
    return commit, archive


def _implementation_snapshot(project_root: Path) -> dict[str, Any]:
    """Stable code/dependency identity used to reject unsafe resume drift."""

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=project_root,
            check=True,
            capture_output=True,
        ).stdout
        tracked_diff = subprocess.run(
            ["git", "diff", "--binary", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        del error
        commit = "unknown"
        status = b"git-unavailable"
        tracked_diff = b""
    if commit != "unknown" and re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        commit = "unknown"
        status = b"git-invalid"
        tracked_diff = b""
    manifest_path = project_root / "dependency-lock.json"
    requirements_path = project_root / "requirements.lock"
    third_party_path = project_root / "third_party.lock.json"
    dataset_lock_path = project_root / DEFAULT_DATASET_LOCK_PATH
    archgen_source_sha = sha256_tree(project_root / "src/archgen")
    evaluator_source_sha = sha256_tree(project_root / "vendor/cceval")
    try:
        dependency = load_dependency_lock_manifest(project_root)
        requirements_path = dependency.lock_path
        expected_requirements_sha = dependency.lock_sha256
    except (DependencyLockError, OSError):
        expected_requirements_sha = None
    return {
        "git_commit": commit,
        "git_dirty": bool(status),
        "worktree_state_sha256": hashlib.sha256(status + b"\0" + tracked_diff).hexdigest(),
        "archgen_source_tree_sha256": archgen_source_sha,
        "cceval_source_tree_sha256": evaluator_source_sha,
        "dependency_lock_manifest_path": "dependency-lock.json",
        "dependency_lock_manifest_sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
        "resolved_requirements_path": requirements_path.relative_to(project_root).as_posix(),
        "resolved_requirements_sha256": sha256_file(requirements_path) if requirements_path.is_file() else None,
        "expected_resolved_requirements_sha256": expected_requirements_sha,
        "dependency_profiles": ["models", "runtime"],
        "third_party_lock_path": "third_party.lock.json",
        "third_party_lock_sha256": sha256_file(third_party_path) if third_party_path.is_file() else None,
        "dataset_lock_path": DEFAULT_DATASET_LOCK_PATH,
        "dataset_lock_sha256": sha256_file(dataset_lock_path) if dataset_lock_path.is_file() else None,
    }


# ---------------------------------------------------------------------------
# Formal upstream producer receipt chain
# ---------------------------------------------------------------------------


def _safe_receipt_member(project_root: Path, raw_path: Any, expected_sha256: Any, *, label: str) -> Path:
    """Resolve and checksum a file named inside an external execution receipt."""

    if not isinstance(raw_path, str) or not raw_path or not Path(raw_path).is_absolute():
        raise BaselineArtifactError(f"{label} must be an absolute path recorded by the producer")
    if not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise BaselineArtifactError(f"{label} has no valid checksum")
    root = project_root.resolve()
    lexical = Path(os.path.abspath(raw_path))
    try:
        relative = lexical.relative_to(root)
    except ValueError as error:
        raise BaselineArtifactError(f"{label} is outside the project root") from error
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise BaselineArtifactError(f"{label} cannot use symbolic links")
    if not lexical.is_file() or sha256_file(lexical) != expected_sha256:
        raise BaselineArtifactError(f"{label} is absent or checksum-mismatched")
    return lexical


def _load_verified_producer_receipt(
    *,
    config: ExperimentConfig,
    project_root: Path,
    family: str,
    relative_path: str,
    expected_sha256: str,
) -> tuple[dict[str, Any], Path]:
    """Load one successful receipt and bind every external file/identity."""

    family_config = getattr(config.upstream_producer_receipts, family)
    if family_config is None:
        raise BaselineArtifactError(f"formal {family} execution has no producer receipt configuration")
    path = _artifact_template_path(project_root, relative_path, repository="", task_id="")
    try:
        payload, observed = load_strict_json_object(path, expected_sha256=expected_sha256)
        validate_upstream_producer_receipt(payload)
    except (InferComSummaryPipelineError, UpstreamProducerError) as error:
        raise BaselineArtifactError(f"formal {family} producer receipt failed strict validation") from error
    if observed != expected_sha256 or payload.get("status") != "success" or payload.get("producer_kind") != family:
        raise BaselineArtifactError(f"formal {family} producer receipt is not a successful family match")

    source_revision, source_archive = _third_party_source_identity(project_root, family)
    checkout = payload["checkout"]
    if (
        checkout["expected_revision"] != source_revision
        or checkout["observed_revision"] != source_revision
        or checkout["expected_archive_sha256"] != source_archive
        or checkout["observed_archive_sha256"] != source_archive
    ):
        raise BaselineArtifactError(f"formal {family} producer receipt source lock does not match")
    dependencies = payload["dependencies"]
    if (
        dependencies["dependency_id"] != family_config.dependency_id
        or dependencies["expected_lock_sha256"] != family_config.dependency_lock_sha256
        or dependencies["observed_lock_sha256"] != family_config.dependency_lock_sha256
    ):
        raise BaselineArtifactError(f"formal {family} producer dependency identity does not match")
    _safe_receipt_member(
        project_root,
        dependencies["lock_path"],
        family_config.dependency_lock_sha256,
        label=f"formal {family} producer dependency lock",
    )
    input_pack = payload["input_pack"]
    _safe_receipt_member(
        project_root,
        input_pack["path"],
        input_pack["expected_sha256"],
        label=f"formal {family} producer input pack",
    )
    for output in payload["outputs"]:
        _safe_receipt_member(
            project_root,
            output["path"],
            output["sha256"],
            label=f"formal {family} producer {output['role']} output",
        )
    return payload, path


def _producer_identity_matches_method(family: str, payload: Mapping[str, Any], spec: MethodSpec) -> None:
    identity = payload["identity"]
    model = identity["model"]
    backends = {str(row["role"]): row for row in identity["backends"]}
    options = spec.options
    if family == "reacc":
        dense = backends.get("dense")
        sparse = backends.get("sparse")
        if (
            model.get("model_id") != REACC_DENSE_MODEL_ID
            or model.get("model_revision") != options.get("dense_model_revision")
            or model.get("model_checksum_sha256") != options.get("dense_model_checksum_sha256")
            or not isinstance(dense, Mapping)
            or dense.get("backend_id") != REACC_DENSE_BACKEND_ID
            or dense.get("backend_version") != options.get("dense_backend_version")
            or dense.get("backend_config_sha256") is not None
            or not isinstance(sparse, Mapping)
            or sparse.get("backend_id") != REACC_SPARSE_BACKEND_ID
            or sparse.get("backend_version") != options.get("sparse_backend_version")
            or sparse.get("backend_config_sha256") != options.get("sparse_backend_config_sha256")
        ):
            raise BaselineArtifactError("formal ReACC producer model/backend identity does not match")
    else:
        summary = backends.get("summary")
        if isinstance(summary, Mapping) and summary.get("backend_id") == (
            "archgen.infercom.adapted-transformers-local"
        ):
            raise BaselineArtifactError(
                "formal InferCom upstream fidelity cannot consume the adapted local Transformers backend"
            )
        if (
            model.get("model_id") != options.get("summary_model_id")
            or model.get("model_revision") != options.get("summary_model_revision")
            or model.get("model_checksum_sha256") != options.get("summary_model_checksum_sha256")
            or not isinstance(summary, Mapping)
            or summary.get("backend_id") != options.get("summary_backend_id")
            or summary.get("backend_version") != options.get("summary_backend_version")
            or summary.get("backend_config_sha256") != options.get("summary_backend_config_sha256")
        ):
            raise BaselineArtifactError("formal InferCom producer model/backend identity does not match")


def _upstream_family_spec(config: ExperimentConfig, family: str) -> MethodSpec:
    matches = [
        spec
        for spec in config.methods
        if spec.fidelity == "upstream" and spec.name.startswith(family)
    ]
    if not matches:
        raise BaselineArtifactError(f"formal {family} producer evidence has no upstream method")
    first = matches[0]
    if any(spec.options != first.options for spec in matches[1:]):
        raise BaselineArtifactError(f"formal {family} methods do not share one producer identity")
    return first


def _receipt_timing_snapshot(receipts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = sum(float(receipt["timing"]["total_wall_seconds"]) for receipt in receipts)
    producer = sum(float(receipt["timing"]["producer_wall_seconds"]) for receipt in receipts)
    return {
        "classification": "fine_offline_external_preparation",
        "aggregation": "sum_of_independent_receipt_wall_spans",
        "receipt_count": len(receipts),
        "total_wall_seconds": total,
        "producer_wall_seconds": producer,
        "included_in_method_fine_retrieval": False,
    }


def _load_reacc_receipt_lock(
    config: ExperimentConfig,
    project_root: Path,
    selected: Sequence[DatasetRecord],
) -> tuple[dict[str, Any], str]:
    family_config = config.upstream_producer_receipts.reacc
    if family_config is None:
        raise BaselineArtifactError("formal ReACC requires checksum-pinned producer evidence")
    if family_config.receipt_lock_manifest_sha256 is None:
        raise BaselineArtifactError("formal ReACC receipt lock manifest has no configured SHA-256")
    path = _artifact_template_path(
        project_root,
        family_config.receipt_lock_manifest,
        repository="",
        task_id="",
    )
    try:
        payload, digest = load_strict_json_object(
            path,
            expected_sha256=family_config.receipt_lock_manifest_sha256,
            max_bytes=64 * 1024 * 1024,
        )
    except InferComSummaryPipelineError as error:
        raise BaselineArtifactError("formal ReACC receipt lock manifest is unavailable") from error
    if set(payload) != {"schema", "producer_kind", "entries"}:
        raise BaselineArtifactError("formal ReACC receipt lock manifest fields are malformed")
    if payload["schema"] != UPSTREAM_PRODUCER_RECEIPT_LOCK_SCHEMA or payload["producer_kind"] != "reacc":
        raise BaselineArtifactError("formal ReACC receipt lock manifest schema/family does not match")
    entries = payload["entries"]
    if not isinstance(entries, list):
        raise BaselineArtifactError("formal ReACC receipt lock entries must be an array")
    selected_keys = {(record.task.repository, record.task.task_id) for record in selected}
    seen: set[tuple[str, str]] = set()
    order: list[tuple[str, str]] = []
    expected_fields = {
        "repository",
        "task_id",
        "producer_receipt_path",
        "producer_receipt_sha256",
        "conversion_receipt_path",
        "conversion_receipt_sha256",
    }
    for raw in entries:
        if not isinstance(raw, Mapping) or set(raw) != expected_fields:
            raise BaselineArtifactError("formal ReACC receipt lock entry fields are malformed")
        repository = raw["repository"]
        task_id = raw["task_id"]
        if not isinstance(repository, str) or not repository or not isinstance(task_id, str) or not task_id:
            raise BaselineArtifactError("formal ReACC receipt lock task identity is malformed")
        key = (repository, task_id)
        if key in seen:
            raise BaselineArtifactError("formal ReACC receipt lock contains duplicate tasks")
        expected_producer = (
            _artifact_template_path(
                project_root,
                family_config.producer_receipt,
                repository=repository,
                task_id=task_id,
            )
            .relative_to(project_root.resolve())
            .as_posix()
        )
        expected_conversion = (
            _artifact_template_path(
                project_root,
                family_config.conversion_receipt,
                repository=repository,
                task_id=task_id,
            )
            .relative_to(project_root.resolve())
            .as_posix()
        )
        if raw["producer_receipt_path"] != expected_producer or raw["conversion_receipt_path"] != expected_conversion:
            raise BaselineArtifactError("formal ReACC receipt lock path differs from its configured template")
        for field in ("producer_receipt_sha256", "conversion_receipt_sha256"):
            if not isinstance(raw[field], str) or re.fullmatch(r"[0-9a-f]{64}", raw[field]) is None:
                raise BaselineArtifactError("formal ReACC receipt lock checksum is malformed")
        seen.add(key)
        order.append(key)
    if order != sorted(order) or seen != selected_keys:
        raise BaselineArtifactError("formal ReACC receipt lock must exactly cover selected tasks in stable order")
    return payload, digest


def _reacc_producer_snapshot(
    config: ExperimentConfig,
    project_root: Path,
    selected: Sequence[DatasetRecord],
) -> dict[str, Any]:
    family_config = config.upstream_producer_receipts.reacc
    if family_config is None:
        raise BaselineArtifactError("formal ReACC requires checksum-pinned producer evidence")
    spec = _upstream_family_spec(config, "reacc")
    receipt_lock, receipt_lock_sha = _load_reacc_receipt_lock(config, project_root, selected)
    runtime_lock = _load_method_artifact_lock(spec, project_root)
    dataset_sha = sha256_file(_resolve(project_root, config.dataset.task_file))
    producer_snapshots: list[dict[str, Any]] = []
    conversion_snapshots: list[dict[str, Any]] = []
    runtime_artifacts: list[dict[str, Any]] = []
    covered: list[dict[str, str]] = []
    receipt_payloads: list[Mapping[str, Any]] = []
    for entry in receipt_lock["entries"]:
        repository = str(entry["repository"])
        task_id = str(entry["task_id"])
        producer, _producer_path = _load_verified_producer_receipt(
            config=config,
            project_root=project_root,
            family="reacc",
            relative_path=str(entry["producer_receipt_path"]),
            expected_sha256=str(entry["producer_receipt_sha256"]),
        )
        _producer_identity_matches_method("reacc", producer, spec)
        try:
            loaded_conversion = load_reacc_conversion_receipt(
                str(entry["conversion_receipt_path"]),
                project_root=project_root,
                expected_sha256=str(entry["conversion_receipt_sha256"]),
            )
        except ReACCOfficialResultError as error:
            raise BaselineArtifactError("formal ReACC conversion receipt failed its exact raw-to-v2 replay") from error
        conversion = loaded_conversion.payload
        if loaded_conversion.artifact_sha256 != entry["conversion_receipt_sha256"]:
            raise BaselineArtifactError("formal ReACC conversion receipt checksum differs from its lock")

        producer_input = producer["input_pack"]
        producer_outputs = {str(row["role"]): row for row in producer["outputs"]}
        conversion_input = conversion["input_pack"]
        conversion_raw = conversion["raw_results"]
        input_path = _safe_receipt_member(
            project_root,
            producer_input["path"],
            producer_input["expected_sha256"],
            label="formal ReACC input pack",
        )
        input_relative = input_path.relative_to(project_root.resolve()).as_posix()
        if (
            input_relative != conversion_input["path"]
            or producer_input["expected_sha256"] != conversion_input["sha256"]
            or set(producer_outputs) != {"dense", "sparse"}
        ):
            raise BaselineArtifactError("formal ReACC producer input/output shape differs from conversion evidence")
        for role in ("dense", "sparse"):
            output_path = _safe_receipt_member(
                project_root,
                producer_outputs[role]["path"],
                producer_outputs[role]["sha256"],
                label=f"formal ReACC {role} raw result",
            )
            if (
                output_path.relative_to(project_root.resolve()).as_posix() != conversion_raw[role]["path"]
                or producer_outputs[role]["sha256"] != conversion_raw[role]["sha256"]
            ):
                raise BaselineArtifactError("formal ReACC producer raw output differs from conversion evidence")
        try:
            pack = load_reacc_input_pack_file(
                input_path,
                expected_sha256=str(conversion_input["sha256"]),
            )
        except ReACCOfficialResultError as error:
            raise BaselineArtifactError("formal ReACC receipt input pack is invalid") from error
        task = pack.payload["task"]
        if (
            task["repository"] != repository
            or task["task_id"] != task_id
            or task["repository_dirty"] is not False
            or pack.payload["dataset"]["sha256"] != dataset_sha
            or pack.payload["dataset"]["source_revision"] != config.dataset.source_revision
        ):
            raise BaselineArtifactError("formal ReACC input pack task/dataset identity does not match")
        dense_identity = conversion["identities"]["dense"]
        sparse_identity = conversion["identities"]["sparse"]
        producer_model = producer["identity"]["model"]
        producer_backends = {str(row["role"]): row for row in producer["identity"]["backends"]}
        if (
            dense_identity["model_id"] != producer_model["model_id"]
            or dense_identity["model_revision"] != producer_model["model_revision"]
            or dense_identity["model_checksum_sha256"] != producer_model["model_checksum_sha256"]
            or dense_identity["backend_id"] != producer_backends["dense"]["backend_id"]
            or dense_identity["backend_version"] != producer_backends["dense"]["backend_version"]
            or sparse_identity["backend_id"] != producer_backends["sparse"]["backend_id"]
            or sparse_identity["backend_version"] != producer_backends["sparse"]["backend_version"]
            or sparse_identity["backend_config_sha256"]
            != producer_backends["sparse"]["backend_config_sha256"]
        ):
            raise BaselineArtifactError("formal ReACC producer and conversion model/backend identities differ")

        revision = str(task["repository_revision"])
        for role, kind, option in (
            ("dense", REACC_DENSE_LOCK_KIND, "dense_artifact"),
            ("sparse", REACC_SPARSE_LOCK_KIND, "sparse_artifact"),
        ):
            expected_path = _artifact_template_path(
                project_root,
                str(spec.options[option]),
                repository=repository,
                task_id=task_id,
            )
            conversion_row = conversion["v2_artifacts"][role]
            relative = expected_path.relative_to(project_root.resolve()).as_posix()
            locked = _locked_artifact_sha256(
                runtime_lock,
                kind=kind,
                project_root=project_root,
                repository=repository,
                task_id=task_id,
                repository_revision=revision,
                path=expected_path,
            )
            if (
                conversion_row["path"] != relative
                or conversion_row["sha256"] != locked
                or sha256_file(expected_path) != locked
            ):
                raise BaselineArtifactError("formal ReACC conversion does not match a runtime v2 artifact")
            runtime_artifacts.append(
                {
                    "kind": kind,
                    "repository": repository,
                    "task_id": task_id,
                    "repository_revision": revision,
                    "path": relative,
                    "sha256": locked,
                }
            )
        producer_snapshots.append(
            {
                "path": entry["producer_receipt_path"],
                "sha256": entry["producer_receipt_sha256"],
                "payload": producer,
            }
        )
        conversion_snapshots.append(
            {
                "path": entry["conversion_receipt_path"],
                "sha256": entry["conversion_receipt_sha256"],
                "payload": conversion,
            }
        )
        covered.append({"repository": repository, "task_id": task_id})
        receipt_payloads.append(producer)
    return {
        "dependency_id": family_config.dependency_id,
        "dependency_lock_sha256": family_config.dependency_lock_sha256,
        "receipt_lock_manifest": {
            "path": family_config.receipt_lock_manifest,
            "sha256": receipt_lock_sha,
            "payload": receipt_lock,
        },
        "producer_receipts": producer_snapshots,
        "conversion_evidence": conversion_snapshots,
        "covered_tasks": covered,
        "runtime_artifacts": runtime_artifacts,
        "external_fine_offline_timing": _receipt_timing_snapshot(receipt_payloads),
    }


def _infercom_producer_snapshot(
    config: ExperimentConfig,
    project_root: Path,
    selected: Sequence[DatasetRecord],
) -> dict[str, Any]:
    family_config = config.upstream_producer_receipts.infercom
    if family_config is None:
        raise BaselineArtifactError("formal InferCom requires checksum-pinned producer evidence")
    spec = _upstream_family_spec(config, "infercom")
    receipt, _receipt_path = _load_verified_producer_receipt(
        config=config,
        project_root=project_root,
        family="infercom",
        relative_path=family_config.producer_receipt,
        expected_sha256=family_config.producer_receipt_sha256,
    )
    _producer_identity_matches_method("infercom", receipt, spec)
    if len(receipt["outputs"]) != 1 or receipt["outputs"][0]["role"] != "raw":
        raise BaselineArtifactError("formal InferCom producer receipt has no exact raw output")

    input_identity = receipt["input_pack"]
    input_path = _safe_receipt_member(
        project_root,
        input_identity["path"],
        input_identity["expected_sha256"],
        label="formal InferCom summary input pack",
    )
    raw_identity = receipt["outputs"][0]
    raw_path = _safe_receipt_member(
        project_root,
        raw_identity["path"],
        raw_identity["sha256"],
        label="formal InferCom raw summary results",
    )
    try:
        input_pack, input_sha = load_strict_json_object(
            input_path,
            expected_sha256=input_identity["expected_sha256"],
        )
        validate_infercom_summary_input_pack(input_pack)
        raw_results, raw_sha = load_strict_json_object(raw_path, expected_sha256=raw_identity["sha256"])
        validate_infercom_summary_raw_results(
            raw_results,
            input_pack,
            input_pack_sha256=input_sha,
        )
        conversion_path = _artifact_template_path(
            project_root,
            family_config.conversion_manifest,
            repository="",
            task_id="",
        )
        conversion, conversion_sha = load_strict_json_object(
            conversion_path,
            expected_sha256=family_config.conversion_manifest_sha256,
        )
        validate_infercom_summary_conversion_manifest(conversion)
        converted, regenerated_manifest = convert_infercom_summary_results(
            input_pack,
            raw_results,
            input_pack_sha256=input_sha,
            raw_results_sha256=raw_sha,
        )
    except InferComSummaryPipelineError as error:
        raise BaselineArtifactError("formal InferCom producer/conversion chain is invalid") from error
    if conversion_sha != family_config.conversion_manifest_sha256 or regenerated_manifest != conversion:
        raise BaselineArtifactError("formal InferCom conversion manifest is not an exact raw-result derivation")
    receipt_backend = dict(receipt["identity"]["backends"][0])
    receipt_backend.pop("role", None)
    if (
        conversion["input_pack_sha256"] != input_sha
        or conversion["raw_results_sha256"] != raw_sha
        or conversion["model"] != receipt["identity"]["model"]
        or conversion["backend"] != receipt_backend
    ):
        raise BaselineArtifactError("formal InferCom conversion identity does not match its producer receipt")
    dataset = input_pack["dataset"]
    if (
        input_pack["mode"] != "full_dataset"
        or dataset["sha256"] != sha256_file(_resolve(project_root, config.dataset.task_file))
        or dataset["source_revision"] != config.dataset.source_revision
    ):
        raise BaselineArtifactError("formal InferCom input pack does not bind the configured full dataset")

    selected_keys = {(record.task.repository, record.task.task_id) for record in selected}
    manifest_tasks = conversion["tasks"]
    manifest_keys = {(str(row["repository"]), str(row["task_id"])) for row in manifest_tasks}
    if len(manifest_keys) != len(manifest_tasks) or manifest_keys != selected_keys:
        raise BaselineArtifactError("formal InferCom producer receipt does not cover the selected tasks exactly")
    lock = _load_method_artifact_lock(spec, project_root)
    runtime_artifacts: list[dict[str, Any]] = []
    for row, artifact in zip(manifest_tasks, converted, strict=True):
        repository = str(row["repository"])
        task_id = str(row["task_id"])
        revision = str(row["repository_revision"])
        path = _artifact_template_path(
            project_root,
            str(spec.options["summary_artifact"]),
            repository=repository,
            task_id=task_id,
        )
        digest = hashlib.sha256(canonical_json_bytes(artifact)).hexdigest()
        locked = _locked_artifact_sha256(
            lock,
            kind=INFERCOM_SUMMARY_LOCK_KIND,
            project_root=project_root,
            repository=repository,
            task_id=task_id,
            repository_revision=revision,
            path=path,
        )
        if digest != row["artifact_sha256"] or digest != locked or sha256_file(path) != digest:
            raise BaselineArtifactError("formal InferCom conversion does not match a runtime summary artifact")
        runtime_artifacts.append(
            {
                "kind": INFERCOM_SUMMARY_LOCK_KIND,
                "repository": repository,
                "task_id": task_id,
                "repository_revision": revision,
                "path": path.relative_to(project_root.resolve()).as_posix(),
                "sha256": digest,
            }
        )
    return {
        "dependency_id": family_config.dependency_id,
        "dependency_lock_sha256": family_config.dependency_lock_sha256,
        "producer_receipts": [
            {
                "path": family_config.producer_receipt,
                "sha256": family_config.producer_receipt_sha256,
                "payload": receipt,
            }
        ],
        "conversion_evidence": {
            "path": family_config.conversion_manifest,
            "sha256": family_config.conversion_manifest_sha256,
            "payload": conversion,
        },
        "covered_tasks": [
            {"repository": repository, "task_id": task_id}
            for repository, task_id in sorted(selected_keys)
        ],
        "runtime_artifacts": runtime_artifacts,
        "external_fine_offline_timing": _receipt_timing_snapshot([receipt]),
    }


def _upstream_producer_snapshot(
    config: ExperimentConfig,
    project_root: Path,
    selected: Sequence[DatasetRecord],
) -> dict[str, Any]:
    required = {
        family
        for family in ("reacc", "infercom")
        if any(
            method.fidelity == "upstream" and method.name.startswith(family)
            for method in config.methods
        )
    }
    families: dict[str, Any] = {}
    if "reacc" in required:
        families["reacc"] = _reacc_producer_snapshot(config, project_root, selected)
    if "infercom" in required:
        families["infercom"] = _infercom_producer_snapshot(config, project_root, selected)
    return {
        "schema_version": "archgen.upstream-producer-evidence.v1",
        "families": families,
    }


def _validate_upstream_producer_evidence(
    config: ExperimentConfig,
    project_root: Path,
    selected: Sequence[DatasetRecord],
) -> list[str]:
    try:
        _upstream_producer_snapshot(config, project_root, selected)
    except (
        BaselineArtifactError,
        DependencyLockError,
        InferComSummaryPipelineError,
        OSError,
        ReACCOfficialResultError,
        UpstreamProducerError,
        ValueError,
    ) as error:
        return [f"formal upstream producer evidence failed closed ({type(error).__name__})"]
    return []


def _validate_baseline_artifacts(
    config: ExperimentConfig,
    project_root: Path,
    records: Sequence[DatasetRecord],
) -> list[str]:
    """Preflight every formal task artifact before any provider can run."""

    families: dict[str, MethodSpec] = {}
    for spec in config.methods:
        if spec.fidelity == "upstream" and spec.name.startswith("reacc"):
            families.setdefault("ReACC", spec)
        elif spec.fidelity == "upstream" and spec.name.startswith("infercom"):
            families.setdefault("InferCom", spec)
    if not families:
        return []
    locks: dict[str, BaselineArtifactLockManifest] = {}
    drafts: dict[str, InferComDraftReplayArtifact] = {}
    for family, spec in families.items():
        try:
            locks[family] = _load_method_artifact_lock(spec, project_root)
            if family == "InferCom":
                drafts[family] = _load_infercom_draft_artifact(spec, project_root)
        except (BaselineArtifactError, KeyError):
            return [f"{family} formal artifact lock manifest failed validation"]
    targets = benchmark_targets(records)
    revision_cache: dict[tuple[str, str], str] = {}
    failures: dict[tuple[str, str], list[str]] = {}
    for record in records:
        repository_root = _resolve(project_root, config.dataset.repositories_root) / record.task.repository
        if not repository_root.is_dir():
            continue
        base = SharedSafeRepository(
            repository_root,
            repository=record.task.repository,
            language=config.dataset.language,
            opaque_paths=targets.get(record.task.repository, ()),
        )
        task_view = TaskVisibleRepository(base, record.task)
        # Multiple completion sites may share one target path.  Their
        # path-only repository revisions can legitimately be equal, but keep
        # task-scoped cache entries so this preflight never conflates overlay
        # identity with repository identity.
        revision_key = (record.task.repository, record.task.task_id)
        revision = revision_cache.get(revision_key)
        if revision is None:
            revision = task_view.revision().revision
            revision_cache[revision_key] = revision
        for family, spec in families.items():
            try:
                if family == "ReACC":
                    dense_path = _artifact_template_path(
                        project_root,
                        str(spec.options["dense_artifact"]),
                        repository=record.task.repository,
                        task_id=record.task.task_id,
                    )
                    sparse_path = _artifact_template_path(
                        project_root,
                        str(spec.options["sparse_artifact"]),
                        repository=record.task.repository,
                        task_id=record.task.task_id,
                    )
                    dense = load_reacc_dense_score_artifact(
                        dense_path,
                        expected_repository_revision=revision,
                        expected_backend_version=spec.options.get("dense_backend_version"),
                        expected_model_revision=spec.options.get("dense_model_revision"),
                        expected_model_checksum_sha256=spec.options.get("dense_model_checksum_sha256"),
                    )
                    sparse = load_reacc_sparse_score_artifact(
                        sparse_path,
                        expected_repository_revision=revision,
                        expected_backend_version=spec.options.get("sparse_backend_version"),
                        expected_backend_config_sha256=spec.options.get("sparse_backend_config_sha256"),
                    )
                    _verify_expected_artifact_sha256(
                        dense,
                        _locked_artifact_sha256(
                            locks[family],
                            kind=REACC_DENSE_LOCK_KIND,
                            project_root=project_root,
                            repository=record.task.repository,
                            task_id=record.task.task_id,
                            repository_revision=revision,
                            path=dense_path,
                        ),
                        "ReACC dense",
                    )
                    _verify_expected_artifact_sha256(
                        sparse,
                        _locked_artifact_sha256(
                            locks[family],
                            kind=REACC_SPARSE_LOCK_KIND,
                            project_root=project_root,
                            repository=record.task.repository,
                            task_id=record.task.task_id,
                            repository_revision=revision,
                            path=sparse_path,
                        ),
                        "ReACC sparse",
                    )
                else:
                    summary_path = _artifact_template_path(
                        project_root,
                        str(spec.options["summary_artifact"]),
                        repository=record.task.repository,
                        task_id=record.task.task_id,
                    )
                    summary = load_infercom_summary_artifact(
                        summary_path,
                        expected_repository_revision=revision,
                        expected_model_id=spec.options.get("summary_model_id"),
                        expected_model_revision=spec.options.get("summary_model_revision"),
                        expected_model_checksum_sha256=spec.options.get("summary_model_checksum_sha256"),
                    )
                    draft_prompt = build_draft_prompt(record.task)
                    draft_entry = drafts[family].entry(
                        task_id=record.task.task_id,
                        repository=record.task.repository,
                        repository_revision=revision,
                        task_hash=_infercom_task_hash(record.task),
                        view_hash=task_view.view_hash(),
                        draft_prompt_sha256=draft_prompt_sha256(draft_prompt),
                        expected_provider_id=str(spec.options["draft_provider_id"]),
                        expected_model_id=config.llm.model_id,
                        expected_generation_parameters=_infercom_draft_generation_parameters(config),
                    )
                    guard = LeakageGuard.for_task(record.task, record.label)
                    guard.audit_text(draft_entry.postprocessed_draft, location="sealed_infercom_draft")
                    _uer_query, fsr_query = _infercom_queries(
                        record.task.prefix,
                        draft_entry.postprocessed_draft,
                    )
                    query_summary = summary.summarize_query(record.task.task_id, fsr_query)
                    guard.audit_text(query_summary, location="sealed_infercom_query_summary")
                    _verify_expected_artifact_sha256(
                        summary,
                        _locked_artifact_sha256(
                            locks[family],
                            kind=INFERCOM_SUMMARY_LOCK_KIND,
                            project_root=project_root,
                            repository=record.task.repository,
                            task_id=record.task.task_id,
                            repository_revision=revision,
                            path=summary_path,
                        ),
                        "InferCom summary",
                    )
            except (BaselineArtifactError, InferComDraftReplayError, KeyError, LeakageDetected) as error:
                key = (family, type(error).__name__)
                failures.setdefault(key, []).append(record.task.task_id)
    return [
        f"{family} formal artifacts failed preflight for {len(task_ids)} task(s) "
        f"(first task: {task_ids[0]}; {error_type})"
        for (family, error_type), task_ids in sorted(failures.items())
    ]


def _validate_baseline_lock_manifests(
    config: ExperimentConfig,
    project_root: Path,
) -> list[str]:
    """Require independently pinned lock tables before a formal provider run."""

    errors: list[str] = []
    checked: set[tuple[str, str | None]] = set()
    for spec in config.methods:
        if spec.fidelity != "upstream" or not spec.name.startswith(("reacc", "infercom")):
            continue
        path = str(spec.options.get("artifact_lock_manifest", ""))
        expected = spec.options.get("artifact_lock_manifest_sha256")
        identity = (path, None if expected is None else str(expected))
        if identity in checked:
            continue
        checked.add(identity)
        required_identity = (
            {
                "dense_backend_version",
                "dense_model_revision",
                "dense_model_checksum_sha256",
                "sparse_backend_version",
                "sparse_backend_config_sha256",
            }
            if spec.name.startswith("reacc")
            else {
                "draft_artifact_sha256",
                "draft_mode",
                "draft_provider_id",
                "summary_backend_id",
                "summary_backend_version",
                "summary_backend_config_sha256",
                "summary_model_id",
                "summary_model_revision",
                "summary_model_checksum_sha256",
            }
        )
        missing_identity = sorted(required_identity - spec.options.keys())
        if missing_identity:
            errors.append(
                f"{spec.name} formal artifact model/backend lock is incomplete: "
                + ", ".join(missing_identity)
            )
        if spec.name.startswith("infercom") and spec.options.get("draft_mode") != "live_verify":
            errors.append(
                f"{spec.name} formal timing requires draft_mode=live_verify; "
                "sealed_replay is diagnostic-only"
            )
        if expected is None:
            errors.append(f"{spec.name} formal artifact lock manifest requires a configured SHA-256")
            continue
        try:
            _load_method_artifact_lock(spec, project_root)
            if spec.name.startswith("infercom"):
                _load_infercom_draft_artifact(spec, project_root)
        except (BaselineArtifactError, KeyError) as error:
            errors.append(f"{spec.name} formal artifact lock manifest is invalid ({type(error).__name__})")
    return errors


# ---------------------------------------------------------------------------
# Read-only validation and dry-run estimation
# ---------------------------------------------------------------------------


def validate_experiment(
    config: ExperimentConfig,
    *,
    project_root: Path,
    options: RunOptions | None = None,
) -> dict[str, Any]:
    options = options or RunOptions()
    runtime = _runtime(config, options)
    task_file = _resolve(project_root, config.dataset.task_file)
    repositories_root = _resolve(project_root, config.dataset.repositories_root)
    errors: list[str] = []
    warnings: list[str] = []
    formal_config = any(method.fidelity in {"upstream", "faithful_port"} for method in config.methods)
    formal_readiness = formal_config and not runtime.no_api
    if not task_file.is_file():
        errors.append(f"dataset file does not exist: {task_file}")
    if not repositories_root.is_dir():
        errors.append(f"repository root does not exist: {repositories_root}")
    records: list[DatasetRecord] = []
    dataset_lock_evidence: dict[str, Any] | None = None
    if not errors:
        records = load_crosscodeeval(task_file, language=config.dataset.language)
        if len(records) != config.dataset.expected_tasks:
            message = f"dataset has {len(records)} tasks; protocol expects {config.dataset.expected_tasks}"
            (errors if formal_readiness else warnings).append(message)
        if config.dataset.source_revision.startswith(DATASET_SOURCE_REVISION_PREFIX):
            try:
                verified_source = verify_dataset_source(
                    project_root=project_root,
                    language=config.dataset.language,
                    task_file=config.dataset.task_file,
                    repositories_root=config.dataset.repositories_root,
                    expected_tasks=config.dataset.expected_tasks,
                    expected_source_revision=config.dataset.source_revision,
                    records=records,
                )
            except (DatasetLockError, OSError):
                errors.append("dataset snapshot does not match its content-addressed source lock")
            else:
                dataset_lock_evidence = {
                    "path": verified_source.lock_path,
                    "sha256": verified_source.lock_sha256,
                    "source_revision": verified_source.source_revision,
                    "task_sha256": verified_source.task_sha256,
                    "task_count": verified_source.task_count,
                    "repository_count": verified_source.repository_count,
                }
    if options.limit is not None and formal_config:
        errors.append("--limit is restricted to smoke/adapted configurations")
    if options.task_ids and formal_config:
        errors.append("--task-ids is restricted to smoke/adapted configurations")
    selected = _selected_records(records, options) if records else []
    missing_cursor_prefix = sum(record.task.cursor_prefix is None for record in selected)
    if any(method.name == "infile_only" for method in config.methods) and missing_cursor_prefix:
        errors.append(
            "InFile-Only requires a complete safe cursor prefix, but "
            f"{missing_cursor_prefix} selected task(s) provide only the original query prefix"
        )
    def target_is_available(record: DatasetRecord) -> bool:
        repository = repositories_root / record.task.repository
        candidate = repository / record.task.file_path
        try:
            resolved = candidate.resolve(strict=False)
        except OSError:
            return False
        current = repository
        if repository.is_symlink():
            return False
        for part in Path(record.task.file_path).parts:
            current = current / part
            if current.is_symlink():
                return False
        return (
            repository.is_dir()
            and repository.resolve() in resolved.parents
            and candidate.is_file()
        )

    available = sum(target_is_available(record) for record in selected)
    missing_repositories = sorted(
        {record.task.repository for record in selected if not (repositories_root / record.task.repository).is_dir()}
    )
    if missing_repositories:
        message = f"{len(missing_repositories)} selected repositories are unavailable"
        if formal_readiness:
            errors.append(message + "; a formal run requires the complete repository snapshot")
        else:
            warnings.append(message + "; their tasks would be failures in an execution run")
    missing_targets = [record.task.task_id for record in selected if not target_is_available(record)]
    if missing_targets:
        message = f"{len(missing_targets)} selected task target paths are unavailable or unsafe"
        if formal_readiness:
            errors.append(message + "; a formal run requires the complete task snapshot")
        else:
            warnings.append(message + "; their tasks would be failures in an execution run")
    if runtime.no_api and not runtime.dry_run and not options.validation_only:
        incompatible = [method.name for method in config.methods if method.fidelity not in {"native", "adapted"}]
        if incompatible:
            errors.append("--no-api execution cannot claim formal fidelity: " + ", ".join(incompatible))
    if not runtime.no_api:
        try:
            dependency_errors = verify_dependency_lock(
                project_root,
                profiles=("models", "runtime"),
            )
        except (DependencyLockError, OSError) as error:
            errors.append(
                "formal execution could not verify the dependency lock "
                f"({type(error).__name__})"
            )
        else:
            errors.extend(f"dependency lock: {error}" for error in dependency_errors)
        errors.extend(_validate_baseline_lock_manifests(config, project_root))
        if not config.dataset.source_revision.startswith(DATASET_SOURCE_REVISION_PREFIX):
            errors.append("formal execution requires a content-addressed dataset source revision")
        errors.extend(_verify_formal_git_state(project_root))
        if runtime.max_cost_usd <= 0:
            errors.append("real API mode requires a positive --max-cost hard limit")
        if not os.getenv(config.llm.api_key_env):
            errors.append(f"missing environment variable {config.llm.api_key_env}")
        checkpoint = _resolve(project_root, config.embedding.checkpoint)
        if not checkpoint.is_dir():
            errors.append(f"UniXcoder checkpoint does not exist: {checkpoint}")
        checkpoint_weight = checkpoint / "pytorch_model.bin"
        expected_embedding_digest = config.embedding.checkpoint_sha256
        if expected_embedding_digest is None:
            errors.append("formal execution requires embedding.checkpoint_sha256")
        elif not checkpoint_weight.is_file():
            errors.append(f"UniXcoder checkpoint weight is missing: {checkpoint_weight}")
        elif sha256_file(checkpoint_weight) != expected_embedding_digest:
            errors.append("UniXcoder checkpoint checksum does not match the reviewed configuration")
        expected_embedding_tree = config.embedding.checkpoint_tree_sha256
        if expected_embedding_tree is None:
            errors.append("formal execution requires embedding.checkpoint_tree_sha256")
        elif not is_regular_tree(checkpoint):
            errors.append("UniXcoder checkpoint tree contains a symbolic link or special entry")
        elif sha256_tree(checkpoint) != expected_embedding_tree:
            errors.append("UniXcoder checkpoint tree checksum does not match the reviewed configuration")
        if config.embedding.revision in {"", "local-checkpoint"}:
            errors.append("formal execution requires a reviewed non-placeholder UniXcoder revision")
        if config.static_analysis.run_enre and config.dataset.language == "python":
            expected_enre_digest = config.static_analysis.python_source_tree_sha256
            observed_enre_digest = sha256_tree(project_root / "utils/ENRE-py")
            if expected_enre_digest is None:
                errors.append("formal Python execution requires static_analysis.python_source_tree_sha256")
            elif not is_regular_tree(project_root / "utils/ENRE-py"):
                errors.append("Python ENRE source tree contains a symbolic link or special entry")
            elif observed_enre_digest != expected_enre_digest:
                errors.append("Python ENRE source checksum does not match the reviewed configuration")
        if config.static_analysis.run_enre and config.dataset.language == "java":
            expected_enre_digest = config.static_analysis.java_jar_sha256
            enre_jar = _resolve(project_root, config.static_analysis.java_jar)
            if expected_enre_digest is None:
                errors.append("formal Java execution requires static_analysis.java_jar_sha256")
            elif enre_jar.is_symlink() or not enre_jar.is_file() or sha256_file(enre_jar) != expected_enre_digest:
                errors.append("Java ENRE JAR checksum does not match the reviewed configuration")
        tokenizer = DeepSeekTokenCounter(config.tokenizer)
        tokenizer.count_chat_prompt("formal tokenizer preflight")
        if tokenizer.approximate:
            errors.append("pinned DeepSeek tokenizer revision is unavailable in the local model cache")
        tokenizer_snapshot = tokenizer.local_snapshot_path()
        expected_tokenizer_sha = config.tokenizer.snapshot_sha256
        observed_tokenizer_sha = (
            None
            if tokenizer_snapshot is None
            else sha256_resolved_tree(
                tokenizer_snapshot,
                containment_root=tokenizer_snapshot.parent.parent,
            )
        )
        if expected_tokenizer_sha is None:
            errors.append("formal execution requires tokenizer.snapshot_sha256")
        elif observed_tokenizer_sha != expected_tokenizer_sha:
            errors.append("DeepSeek tokenizer snapshot checksum does not match the reviewed configuration")
        if any(method.name.startswith("hcp") and method.profile == "upstream" for method in config.methods):
            try:
                import tiktoken

                tiktoken.encoding_for_model("text-embedding-ada-002")
            except Exception as error:
                errors.append(
                    "HCP upstream profile requires a locally available "
                    "tiktoken encoding for text-embedding-ada-002 "
                    f"({type(error).__name__})"
                )
        for method in config.methods:
            if method.name.startswith("hcp") and method.profile == "upstream":
                credential_env = str(method.options.get("embedding_api_key_env", "HCP_EMBEDDING_API_KEY"))
                if not os.getenv(credential_env):
                    errors.append(f"HCP upstream profile requires {credential_env}")
                if method.options.get("cost_per_million_tokens") is None:
                    errors.append("HCP upstream embedding price is unconfirmed in method options")
                else:
                    price = float(method.options["cost_per_million_tokens"])
                    if not math.isfinite(price) or price <= 0:
                        errors.append("HCP upstream embedding price must be finite and positive")
        if any(
            method.name.startswith("reacc") and method.fidelity == "faithful_port"
            for method in config.methods
        ):
            retriever_root = _resolve(project_root, config.reacc_retriever.checkpoint)
            retriever = retriever_root / "pytorch_model.bin"
            if not retriever.is_file():
                errors.append(f"pinned ReACC retriever checkpoint is missing: {retriever}")
            elif config.reacc_retriever.weight_sha256 is None:
                errors.append("formal ReACC faithful port requires reacc_retriever.weight_sha256")
            elif sha256_file(retriever) != config.reacc_retriever.weight_sha256:
                errors.append("ReACC retriever weight checksum does not match the reviewed configuration")
            if config.reacc_retriever.checkpoint_tree_sha256 is None:
                errors.append("formal ReACC faithful port requires reacc_retriever.checkpoint_tree_sha256")
            elif not is_regular_tree(retriever_root):
                errors.append("ReACC retriever tree contains a symbolic link or special entry")
            elif sha256_tree(retriever_root) != config.reacc_retriever.checkpoint_tree_sha256:
                errors.append("ReACC retriever tree checksum does not match the reviewed configuration")
        needs_scope_replay = any(
            method.name == "reacc_archgen" and method.fidelity == "upstream"
            for method in config.methods
        )
        if needs_scope_replay:
            replay = config.archgen_scope_replay
            if replay.mode != "live_verify" or replay.artifact is None or replay.artifact_sha256 is None:
                errors.append(
                    "formal ReACC+ArchGen requires archgen_scope_replay mode=live_verify "
                    "with an immutable artifact checksum"
                )
            elif task_file.is_file():
                try:
                    replay_path = _artifact_template_path(
                        project_root,
                        replay.artifact,
                        repository="",
                        task_id="",
                    )
                    scope_manifest = load_reacc_candidate_scope_manifest(
                        replay_path,
                        expected_sha256=replay.artifact_sha256,
                        expected_scope_protocol_fingerprint=reacc_scope_protocol_fingerprint(config),
                        expected_dataset_sha256=sha256_file(task_file),
                    )
                    targets = benchmark_targets(records)
                    for record in selected:
                        base = SharedSafeRepository(
                            repositories_root / record.task.repository,
                            repository=record.task.repository,
                            language=config.dataset.language,
                            opaque_paths=targets.get(record.task.repository, ()),
                        )
                        view = TaskVisibleRepository(base, record.task)
                        scope_manifest.entry(
                            repository=record.task.repository,
                            task_id=record.task.task_id,
                            repository_revision=view.revision().revision,
                            view_hash=view.view_hash(),
                            mode=config.archgen_mode,
                        )
                except (OSError, ReACCInputPackError, ValueError):
                    errors.append("formal ArchGen scope replay failed exact full-dataset preflight")
        if not runtime.dry_run:
            errors.extend(_validate_baseline_artifacts(config, project_root, selected))
            errors.extend(_validate_upstream_producer_evidence(config, project_root, selected))
        errors.extend(_verify_third_party_sources(config, project_root))
    if config.static_analysis.run_enre:
        if config.dataset.language == "python" and not (project_root / "utils/ENRE-py/enre").is_dir():
            errors.append("Python ENRE frontend is missing")
        if config.dataset.language == "java" and not _resolve(project_root, config.static_analysis.java_jar).is_file():
            errors.append("Java ENRE JAR is missing")
    elif _requires_verified_java_hcp(config):
        errors.append("Java HCP faithful_port requires ENRE architecture recovery")
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "dataset_tasks": len(records),
        "selected_tasks": len(selected),
        "cursor_prefix_available_tasks": len(selected) - missing_cursor_prefix,
        "cursor_prefix_missing_tasks": missing_cursor_prefix,
        "available_selected_tasks": available,
        "missing_repositories": missing_repositories,
        "missing_task_targets": missing_targets,
        "dataset_lock": dataset_lock_evidence,
        "api_key_present": bool(os.getenv(config.llm.api_key_env)),
        "no_api": runtime.no_api,
        "max_cost_usd": runtime.max_cost_usd,
    }


def estimate_experiment(
    config: ExperimentConfig,
    *,
    project_root: Path,
    options: RunOptions | None = None,
) -> dict[str, Any]:
    """Estimate calls, tokens, wall time, and API spend without API calls.

    Repository source is deliberately treated as metadata here: regular,
    non-symlink source files are counted with ``scandir``/``stat`` and are
    never opened.  This keeps dry-run suitable for an incomplete dataset and
    prevents the estimator from becoming a second, unmasked indexing path.
    """

    options = options or RunOptions()

    if options.limit is not None and any(
        method.fidelity in {"upstream", "faithful_port"} for method in config.methods
    ):
        raise ValueError("--limit is restricted to smoke/adapted configurations")

    task_file = _resolve(project_root, config.dataset.task_file)
    repository_root = _resolve(project_root, config.dataset.repositories_root)
    all_records = load_crosscodeeval(task_file, language=config.dataset.language)
    selected = _selected_records(all_records, options)
    targets = benchmark_targets(all_records)
    repositories = sorted({record.task.repository for record in selected})
    source_suffix = ".py" if config.dataset.language == "python" else ".java"
    total_files = 0
    ordinary_files = 0
    ordinary_file_tokens = 0
    hcp_documents_by_repository: dict[str, int] = {}
    module_estimate = 0
    available_repositories = 0
    missing_repositories: list[str] = []

    # This is the batch size used by CachingTextEmbedder.  Query requests are
    # intentionally not co-batched across tasks because they occur online in
    # distinct task/method/trial executions.
    hcp_embedding_batch_size = 64
    hcp_chars_per_token = 4
    excluded_source_directories = {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "vendor",
        "dist",
        "build",
        "target",
    }

    def source_stats(root: Path) -> tuple[tuple[str, int], ...]:
        if root.is_symlink() or not root.is_dir():
            return ()
        pending = [root]
        rows: list[tuple[str, int]] = []
        while pending:
            directory = pending.pop()
            try:
                with os.scandir(directory) as iterator:
                    entries = sorted(iterator, key=lambda entry: entry.name)
            except (FileNotFoundError, NotADirectoryError, PermissionError):
                continue
            child_directories: list[Path] = []
            for entry in entries:
                try:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name not in excluded_source_directories:
                            child_directories.append(Path(entry.path))
                        continue
                    if not entry.name.endswith(source_suffix) or not entry.is_file(follow_symlinks=False):
                        continue
                    size = entry.stat(follow_symlinks=False).st_size
                except (FileNotFoundError, OSError):
                    continue
                relative = Path(entry.path).relative_to(root).as_posix()
                rows.append((relative, max(0, size)))
            # Reverse push preserves ascending traversal when popping.
            pending.extend(reversed(child_directories))
        return tuple(sorted(rows))

    def proxy_embedding_tokens(characters: int) -> int:
        return math.ceil(characters / hcp_chars_per_token) if characters > 0 else 0

    for repository in repositories:
        root = repository_root / repository
        if root.is_symlink() or not root.is_dir():
            missing_repositories.append(repository)
            continue
        available_repositories += 1
        files = source_stats(root)
        ordinary = tuple(row for row in files if row[0] not in targets.get(repository, ()))
        total_files += len(files)
        ordinary_files += len(ordinary)
        hcp_documents_by_repository[repository] = sum(max(1, math.ceil(size / 1800)) for _, size in ordinary)
        # UTF-8 byte size is used as an intentionally high proxy for decoded
        # character count; no source text is decoded or otherwise inspected.
        ordinary_file_tokens += sum(proxy_embedding_tokens(size) for _, size in ordinary)
        module_estimate += max(1, math.ceil(math.sqrt(len(files)))) if files else 0
    enhanced_methods = sum(spec.name.endswith("_archgen") for spec in config.methods)
    enhanced = enhanced_methods > 0
    trials = config.runtime.warmup_runs + config.runtime.repetitions
    file_summary_calls = ordinary_files if enhanced else 0
    module_summary_calls = module_estimate if enhanced else 0
    intent_calls = len(selected) * enhanced_methods * trials
    final_calls = len(selected) * len(config.methods) * trials
    upstream_draft_specs = tuple(
        spec
        for spec in config.methods
        if spec.name in {"infercom", "infercom_archgen"}
        and config.dataset.language == "python"
        and spec.fidelity == "upstream"
    )
    live_draft_methods = sum(
        spec.name in {"infercom", "infercom_archgen"}
        and (
            not (config.dataset.language == "python" and spec.fidelity == "upstream")
            or spec.options.get("draft_mode") == "live_verify"
        )
        for spec in config.methods
    )
    sealed_draft_methods = len(upstream_draft_specs)
    staged_draft_families = int(bool(upstream_draft_specs))
    draft_calls = len(selected) * live_draft_methods * trials
    draft_replays = len(selected) * sealed_draft_methods * trials
    # A single sealed collection is shared by InferCom and InferCom+ArchGen;
    # staging is a one-time preparation operation rather than an experiment
    # trial or method call.
    draft_staging_calls = len(selected) * staged_draft_families
    total_calls = file_summary_calls + module_summary_calls + intent_calls + final_calls + draft_calls

    # Every provider-visible DeepSeek call is budgeted at the complete locked
    # 8K input allowance.  This is deliberately more conservative than trying
    # to infer final evidence/prompt length from incomplete repositories.
    deepseek_calls_by_stage = {
        "file_summaries": file_summary_calls,
        "module_summaries": module_summary_calls,
        "task_intents": intent_calls,
        "infercom_drafts": draft_calls,
        "final_generations": final_calls,
    }
    deepseek_input_by_stage = {
        stage: calls * config.llm.max_input_tokens for stage, calls in deepseek_calls_by_stage.items()
    }
    counter = DeepSeekTokenCounter(config.tokenizer)
    prefix_tokens = sum(counter.count(record.task.prefix) for record in selected)
    input_tokens = sum(deepseek_input_by_stage.values())
    output_tokens = total_calls * config.llm.max_output_tokens
    estimated_cost = estimate_deepseek_cost(
        config.llm,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_hit=False,
    )
    draft_staging_cost = estimate_deepseek_cost(
        config.llm,
        input_tokens=draft_staging_calls * config.llm.max_input_tokens,
        output_tokens=draft_staging_calls * config.llm.max_output_tokens,
        cache_hit=False,
    )
    scope_staging_required = int(
        any(
            spec.name == "reacc_archgen"
            and spec.fidelity == "upstream"
            and config.dataset.language == "python"
            for spec in config.methods
        )
    )
    scope_staging_calls = scope_staging_required * (
        file_summary_calls + module_summary_calls + len(selected)
    )
    scope_staging_cost = estimate_deepseek_cost(
        config.llm,
        input_tokens=scope_staging_calls * config.llm.max_input_tokens,
        output_tokens=scope_staging_calls * config.llm.max_output_tokens,
        cache_hit=False,
    )

    hcp_specs = tuple(
        spec
        for spec in config.methods
        if config.dataset.language == "python" and spec.name in {"hcp", "hcp_archgen"} and spec.profile == "upstream"
    )
    per_trial_document_calls = sum(
        math.ceil(document_count / hcp_embedding_batch_size)
        for document_count in hcp_documents_by_repository.values()
        if document_count
    )
    hcp_document_inputs_per_trial = sum(hcp_documents_by_repository.values())
    base_query_tokens = sum(proxy_embedding_tokens(len(record.task.prefix)) for record in selected)
    hcp_method_estimates: list[dict[str, Any]] = []
    hcp_document_calls = 0
    hcp_query_calls = 0
    hcp_document_tokens = 0
    hcp_query_tokens = 0
    hcp_priced_cost = 0.0
    hcp_unpriced_methods: list[str] = []
    for spec in hcp_specs:
        document_calls = per_trial_document_calls
        query_calls = len(selected) * trials
        document_tokens = ordinary_file_tokens
        # Retrieval uses the safe prefix.  Intent-visible ArchGen modes receive
        # a 300-character allowance per query; scope_only adds no intent text.
        intent_allowance = (
            300 * len(selected)
            if spec.name.endswith("_archgen") and config.archgen_mode.value != "scope_only"
            else 0
        )
        query_tokens = (base_query_tokens + proxy_embedding_tokens(intent_allowance)) * trials
        estimated_tokens = document_tokens + query_tokens
        raw_price = spec.options.get("cost_per_million_tokens")
        price = None if raw_price is None else float(raw_price)
        method_cost = None if price is None else estimated_tokens * price / 1_000_000
        if method_cost is None:
            hcp_unpriced_methods.append(spec.name)
        else:
            hcp_priced_cost += method_cost
        hcp_document_calls += document_calls
        hcp_query_calls += query_calls
        hcp_document_tokens += document_tokens
        hcp_query_tokens += query_tokens
        hcp_method_estimates.append(
            {
                "method": spec.name,
                "model_id": "text-embedding-ada-002",
                "trials": trials,
                "document_inputs": hcp_document_inputs_per_trial,
                "query_inputs": len(selected) * trials,
                "document_calls": document_calls,
                "query_calls": query_calls,
                "total_calls": document_calls + query_calls,
                "estimated_tokens": estimated_tokens,
                "cost_per_million_tokens": price,
                "estimated_cost_usd": None if method_cost is None else round(method_cost, 6),
            }
        )

    hcp_total_calls = hcp_document_calls + hcp_query_calls
    hcp_total_tokens = hcp_document_tokens + hcp_query_tokens
    hcp_cost_complete = not hcp_unpriced_methods
    hcp_total_cost: float | None = hcp_priced_cost if hcp_cost_complete else None
    total_api_calls = total_calls + hcp_total_calls
    priced_api_cost = estimated_cost + hcp_priced_cost
    complete_api_cost: float | None = priced_api_cost if hcp_cost_complete else None
    runtime = _runtime(config, options)
    unpriced_components = [
        *(f"HCP text-embedding-ada-002 ({method})" for method in hcp_unpriced_methods),
        "local ENRE/UniXcoder/ReACC compute",
    ]
    return {
        "schema_version": "archgen.dry_run.v1",
        "dataset_tasks": len(all_records),
        "selected_tasks": len(selected),
        "repositories": len(repositories),
        "available_repositories": available_repositories,
        "missing_repository_count": len(missing_repositories),
        "missing_repositories_sample": missing_repositories[:20],
        "complete_repository_snapshot": not missing_repositories,
        "source_files": total_files,
        "opaque_benchmark_targets": sum(len(targets.get(repository, ())) for repository in repositories),
        "estimated_modules": module_estimate,
        "calls": {
            "file_summaries": file_summary_calls,
            "module_summaries": module_summary_calls,
            "task_intents": intent_calls,
            "infercom_drafts": draft_calls,
            "infercom_draft_replays": draft_replays,
            "infercom_draft_staging_if_missing": draft_staging_calls,
            "final_generations": final_calls,
            "total_deepseek": total_calls,
            "hcp_embedding_documents": hcp_document_calls,
            "hcp_embedding_queries": hcp_query_calls,
            "total_hcp_embeddings": hcp_total_calls,
            "total_api": total_api_calls,
        },
        "tokens": {
            "estimated_input": input_tokens,
            "maximum_output": output_tokens,
            "tokenizer_approximate": counter.approximate,
            "observed_selected_prefix": prefix_tokens,
            "deepseek_input_by_stage": deepseek_input_by_stage,
            "hcp_embedding_estimated": hcp_total_tokens,
        },
        "hcp_embedding": {
            "model_id": "text-embedding-ada-002",
            "enabled_methods": [spec.name for spec in hcp_specs],
            "batch_size": hcp_embedding_batch_size,
            "proxy_characters_per_token": hcp_chars_per_token,
            "document_inputs": hcp_document_inputs_per_trial * len(hcp_specs),
            "query_inputs": len(selected) * trials * len(hcp_specs),
            "document_calls": hcp_document_calls,
            "query_calls": hcp_query_calls,
            "total_calls": hcp_total_calls,
            "estimated_document_tokens": hcp_document_tokens,
            "estimated_query_tokens": hcp_query_tokens,
            "estimated_total_tokens": hcp_total_tokens,
            "methods": hcp_method_estimates,
            "priced_subtotal_usd": round(hcp_priced_cost, 6),
            "estimated_total_cost_usd": None if hcp_total_cost is None else round(hcp_total_cost, 6),
            "unpriced_methods": hcp_unpriced_methods,
        },
        "estimated_deepseek_cost_usd_cache_miss": round(estimated_cost, 6),
        "infercom_draft_preparation": {
            "required_entries": draft_staging_calls,
            "maximum_input_tokens": draft_staging_calls * config.llm.max_input_tokens,
            "maximum_output_tokens": draft_staging_calls * config.llm.max_output_tokens,
            "estimated_cost_usd_cache_miss_if_missing": round(draft_staging_cost, 6),
            "included_in_experiment_cost": False,
        },
        "archgen_scope_preparation": {
            "required": bool(scope_staging_required),
            "file_summary_calls": file_summary_calls * scope_staging_required,
            "module_summary_calls": module_summary_calls * scope_staging_required,
            "task_intent_calls": len(selected) * scope_staging_required,
            "total_deepseek_calls": scope_staging_calls,
            "maximum_input_tokens": scope_staging_calls * config.llm.max_input_tokens,
            "maximum_output_tokens": scope_staging_calls * config.llm.max_output_tokens,
            "estimated_cost_usd_cache_miss": round(scope_staging_cost, 6),
            "included_in_experiment_cost": False,
            "note": "one-time live scope staging is repeated and live-verified during the formal run",
        },
        "estimated_preparation_cost_usd_cache_miss": round(
            draft_staging_cost + scope_staging_cost,
            6,
        ),
        "estimated_priced_api_cost_usd_cache_miss": round(priced_api_cost, 6),
        "estimated_priced_end_to_end_cost_usd_cache_miss": round(
            priced_api_cost + draft_staging_cost + scope_staging_cost,
            6,
        ),
        "estimated_total_api_cost_usd_cache_miss": (
            None if complete_api_cost is None else round(complete_api_cost, 6)
        ),
        "priced_api_cost_is_complete": hcp_cost_complete,
        "priced_api_cost_note": (
            "all configured API profiles have a price; this remains a planning estimate, not a provider quote"
            if hcp_cost_complete
            else "priced components exclude the listed unpriced API profiles and are not a total or hard upper bound"
        ),
        "configured_hard_limit_usd": runtime.max_cost_usd,
        "estimated_wall_seconds": round(
            (total_calls * 1.5 + hcp_total_calls * 0.75) / max(1, runtime.workers),
            1,
        ),
        "estimated_provider_wall_by_stage_seconds": {
            "coarse_offline": round(
                (file_summary_calls + module_summary_calls) * 1.5 / max(1, runtime.workers),
                1,
            ),
            "fine_offline": round(hcp_document_calls * 0.75 / max(1, runtime.workers), 1),
            "total_online": round(
                ((intent_calls + draft_calls + final_calls) * 1.5 + hcp_query_calls * 0.75)
                / max(1, runtime.workers),
                1,
            ),
            "note": "provider-only heuristic; local ENRE/embedding/retrieval compute remains unpriced and unestimated",
        },
        "unpriced_components": unpriced_components,
        "unpriced_api_components": [f"HCP text-embedding-ada-002 ({method})" for method in hcp_unpriced_methods],
        "assumptions": [
            "module count is conservatively estimated as ceil(sqrt(file_count))",
            "repository source content is never opened; only regular non-symlink Python/Java file sizes are stat'ed",
            "every DeepSeek call is budgeted at the full 8192-token input limit and priced as a cache miss",
            "HCP embedding documents use at least one input per non-target file and one additional input per 1800 bytes, batched per repository in groups of 64",
            "HCP embedding query calls are not co-batched across tasks",
            "HCP tokens use UTF-8 file bytes as a character proxy and assume 4 proxy characters per token",
            "HCP baseline/+ArchGen build independent offline corpora once; every warm-up/repetition issues an online query",
            "ReACC/InferCom retrieval artifacts are offline inputs and add no API calls",
            "Python upstream InferCom drafts are sealed once in a separately approved staging run and replayed without network during the experiment",
            "1.5 seconds per DeepSeek request is a planning heuristic, not a measured result",
            "0.75 seconds per HCP embedding request is a planning heuristic, not a measured result",
            "no request was sent",
        ],
    }


# ---------------------------------------------------------------------------
# Five-stage transactional experiment orchestration
# ---------------------------------------------------------------------------


class ExperimentRunner:
    def __init__(
        self,
        config: ExperimentConfig,
        *,
        project_root: Path,
        options: RunOptions | None = None,
    ) -> None:
        options = options or RunOptions()
        self.config = config
        self.project_root = project_root.resolve()
        self.options = options
        self.runtime = _runtime(config, options)
        self.task_file = _resolve(self.project_root, config.dataset.task_file)
        self.repositories_root = _resolve(self.project_root, config.dataset.repositories_root)
        self.counter = DeepSeekTokenCounter(config.tokenizer)
        self.cost_guard = CostGuard(self.runtime.max_cost_usd)
        self._state_lock = threading.Lock()
        self._architecture_sources: dict[str, str] = {}
        self._baseline_adapter_cache: dict[tuple[str, ...], TaskBaselineAdapters] = {}
        self._baseline_lock_cache: dict[tuple[str, str | None], BaselineArtifactLockManifest] = {}
        self._infercom_draft_cache: dict[tuple[str, str], InferComDraftReplayArtifact] = {}
        self._scope_replay_cache: ReACCCandidateScopeManifest | None = None
        self._repository_revision_cache: dict[tuple[str, str], str] = {}

    def _verify_dataset_snapshot_unchanged(self, records: Sequence[DatasetRecord]) -> None:
        """Re-hash the complete external snapshot at a formal phase boundary."""

        if not self.config.dataset.source_revision.startswith(DATASET_SOURCE_REVISION_PREFIX):
            return
        try:
            verify_dataset_source(
                project_root=self.project_root,
                language=self.config.dataset.language,
                task_file=self.config.dataset.task_file,
                repositories_root=self.config.dataset.repositories_root,
                expected_tasks=self.config.dataset.expected_tasks,
                expected_source_revision=self.config.dataset.source_revision,
                records=records,
            )
        except (DatasetLockError, OSError) as error:
            raise DatasetLockError(
                "dataset snapshot changed after formal preflight; the run cannot continue"
            ) from error

    def run(self) -> Path:
        if self.options.validation_only:
            raise ValueError("validation-only mode cannot execute the experiment runner")
        validation = validate_experiment(self.config, project_root=self.project_root, options=self.options)
        if not validation["valid"]:
            raise ValueError("experiment validation failed: " + "; ".join(validation["errors"]))
        if self.runtime.dry_run:
            raise ValueError("dry-run mode uses estimate_experiment() and cannot execute the runner")
        if not self.runtime.no_api:
            self.counter.count("tokenizer validation")
            if self.counter.approximate:
                raise RuntimeError(
                    "the pinned DeepSeek tokenizer is unavailable locally; formal runs cannot use approximate budgeting"
                )

        all_records = load_crosscodeeval(self.task_file, language=self.config.dataset.language)
        selected = _selected_records(all_records, self.options)
        targets = benchmark_targets(all_records)
        output_base = _resolve(self.project_root, str(self.runtime.output_dir))
        run_root = create_run_root(
            output_base,
            run_id=self.options.run_id,
            resume=self.options.resume,
        )
        run_id = run_root.name.split("-", 1)[1]
        if (run_root / "run_manifest.json").exists():
            raise FileExistsError(f"run is already finalized: {run_root}")
        provenance = {
            "run_id": run_id,
            "config_hash": self.config.fingerprint(),
            "tool_version": self.config.tool_version,
        }
        store = ArtifactStore(run_root, provenance=provenance)
        execution_contract = self._execution_contract(selected, all_records, targets)
        if self.options.resume:
            resolved = json.loads((run_root / "resolved_config.json").read_text(encoding="utf-8"))
            if fingerprint(resolved) != fingerprint(self.config.model_dump(mode="json", by_alias=True)):
                raise ValueError("resume config does not match the existing run")
            contract_path = run_root / "resolved_execution.json"
            if not contract_path.is_file():
                raise ValueError("resume run predates the resolved execution contract")
            prior_contract = json.loads(contract_path.read_text(encoding="utf-8"))
            if fingerprint(prior_contract) != fingerprint(execution_contract):
                raise ValueError("resume execution options, dataset, or repositories changed")
            historical_cost = sum(
                RequestLedger(path).committed_cost_usd() for path in sorted(run_root.rglob("*requests.jsonl"))
            )
            self.cost_guard.restore(historical_cost)
            started_payload = json.loads((run_root / "run_started.json").read_text(encoding="utf-8"))
            started_at = str(started_payload.get("started_at", ""))
            if not started_at:
                raise ValueError("resume run has no explicit start timestamp")
        else:
            started_at = utc_now()
            store.write_json("resolved_config.json", self.config.model_dump(mode="json", by_alias=True))
            store.write_json("resolved_execution.json", execution_contract)
            store.write_json("environment.json", environment_manifest(self.project_root))
            store.write_json("models.json", self._model_manifest())
            store.write_json("validation.json", validation)
            store.write_json(
                "dataset_manifest.json",
                _dataset_manifest_payload(
                    self.project_root,
                    self.config,
                    self.task_file,
                    selected,
                    source_records=all_records,
                ),
            )
            store.write_json(
                "run_started.json",
                {
                    "run_id": run_id,
                    "status": "running",
                    "selected_tasks": len(selected),
                    "started_at": started_at,
                },
            )

        bundles: dict[str, ArchitectureBundle] = {}
        shared_architecture_timing: dict[str, Any] | None = None
        if any(_method_requires_architecture(self.config, method) for method in self.config.methods):
            shared_recorder = SpanRecorder(strict_names=True)
            repository_count = len({record.task.repository for record in selected})
            with shared_recorder.span(
                TOTAL_OFFLINE,
                metadata={
                    "language": self.config.dataset.language,
                    "experiment": self.config.experiment_name,
                    "method": "_shared_archgen",
                    "repositories": repository_count,
                    "shared_preprocessing": True,
                },
            ):
                bundles.update(
                    self._prepare_architectures(
                        selected,
                        all_records,
                        targets,
                        run_root,
                        store,
                        shared_recorder,
                        method="_shared_archgen",
                    )
                )
            shared_recorder.validate_measured_totals(require_online=False, require_offline=True)
            shared_timing_path = run_root / "shared_architecture_timings.json"
            if shared_timing_path.is_file():
                shared_sidecar = shared_timing_path.with_suffix(".json.provenance.json")
                if not shared_sidecar.is_file():
                    raise ValueError("shared architecture timing has no provenance")
                shared_provenance = json.loads(shared_sidecar.read_text(encoding="utf-8"))
                if shared_provenance.get("sha256") != sha256_file(shared_timing_path):
                    raise ValueError("shared architecture timing checksum mismatch")
                shared_architecture_timing = json.loads(shared_timing_path.read_text(encoding="utf-8"))
            else:
                shared_architecture_timing = shared_recorder.as_dict()
                store.write_json("shared_architecture_timings.json", shared_architecture_timing)
        prepared_methods: list[tuple[MethodSpec, PreparedMethod, SpanRecorder]] = []
        repository_count = len({record.task.repository for record in selected})
        for method_spec in self.config.methods:
            display_name = METHOD_SLUG_TO_NAME[method_spec.name]
            offline_recorder = SpanRecorder(strict_names=True)
            with offline_recorder.span(
                TOTAL_OFFLINE,
                metadata={
                    "language": self.config.dataset.language,
                    "experiment": self.config.experiment_name,
                    "method": display_name,
                    "repositories": repository_count,
                },
            ):
                if _method_requires_architecture(self.config, method_spec):
                    bundles.update(
                        self._prepare_architectures(
                            selected,
                            all_records,
                            targets,
                            run_root,
                            store,
                            offline_recorder,
                            method=display_name,
                        )
                    )
                else:
                    with offline_recorder.span(
                        COARSE_OFFLINE,
                        cache_hit=True,
                        metadata={"method": display_name, "applicable": False, "repositories": repository_count},
                    ):
                        pass
                prepared = self._prepare_method_offline(
                    method_spec,
                    selected,
                    targets,
                    run_root,
                    offline_recorder,
                    run_id,
                )
            offline_recorder.validate_measured_totals(require_online=False, require_offline=True)
            prepared_methods.append((method_spec, prepared, offline_recorder))
        if not self.runtime.no_api:
            # Offline preparation may be long-running.  Re-check every locked
            # dataset byte before any method-level online request is allowed.
            self._verify_dataset_snapshot_unchanged(all_records)
        records: list[dict[str, Any]] = []
        for method_spec, prepared, offline_recorder in prepared_methods:
            record = self._run_method(
                method_spec,
                selected,
                targets,
                bundles,
                run_root,
                store,
                offline_recorder,
                run_id,
                prepared,
            )
            records.append(record)

        if not self.runtime.no_api:
            # A run whose external source changed while it was executing must
            # never receive a final manifest or enter formal reporting.
            self._verify_dataset_snapshot_unchanged(all_records)

        total_failures = sum(int(record.get("failure_count", 0)) for record in records)
        manifest = {
            "schema_version": "archgen.run.v1",
            "run_id": run_id,
            "provenance": provenance,
            "status": "complete" if total_failures == 0 else "complete_with_failures",
            "failure_count": total_failures,
            "started_at": started_at,
            "finished_at": utc_now(),
            "execution_mode": _execution_mode(self.config, self.runtime),
            "language": self.config.dataset.language,
            "config": self.config.experiment_name,
            "records": records,
            "artifacts": {
                "resolved_config": "resolved_config.json",
                "resolved_execution": "resolved_execution.json",
                "dataset_manifest": "dataset_manifest.json",
                "environment": "environment.json",
                "models": "models.json",
                **(
                    {"shared_architecture_timings": "shared_architecture_timings.json"}
                    if shared_architecture_timing is not None
                    else {}
                ),
            },
            "cost": {
                "hard_limit_usd": self.runtime.max_cost_usd,
                "committed_usd": self.cost_guard.committed_usd,
            },
        }
        store.write_json("run_manifest.json", manifest)
        return run_root

    def _execution_contract(
        self,
        selected: Sequence[DatasetRecord],
        all_records: Sequence[DatasetRecord],
        targets: Mapping[str, frozenset[str]],
    ) -> dict[str, Any]:
        revisions: dict[str, Any] = {}
        task_views: dict[str, dict[str, str]] = {}
        for repository in sorted({record.task.repository for record in selected}):
            root = self.repositories_root / repository
            if not root.is_dir():
                continue
            revision = self._base_repository(repository, targets).revision()
            revisions[repository] = asdict(revision)
        for record in selected:
            root = self.repositories_root / record.task.repository
            if not root.is_dir():
                continue
            view = TaskVisibleRepository(
                self._base_repository(record.task.repository, targets),
                record.task,
            )
            task_views[record.task.task_id] = {
                "repository": record.task.repository,
                "file_path": record.task.file_path,
                "repository_revision": view.revision().revision,
                "view_hash": view.view_hash(),
            }
        baseline_artifacts: dict[str, str | None] = {}
        baseline_artifact_locks: dict[str, dict[str, Any]] = {}
        scope_replay_snapshot: dict[str, Any] | None = None
        scope_replay = self.config.archgen_scope_replay
        if scope_replay.mode != "disabled":
            if scope_replay.artifact is None or scope_replay.artifact_sha256 is None:
                raise ReACCInputPackError("enabled ArchGen scope replay has no immutable identity")
            scope_path = _artifact_template_path(
                self.project_root,
                scope_replay.artifact,
                repository="",
                task_id="",
            )
            relative_scope_path = scope_path.relative_to(self.project_root).as_posix()
            observed_scope_sha = sha256_file(scope_path) if scope_path.is_file() else None
            baseline_artifacts[relative_scope_path] = observed_scope_sha
            if observed_scope_sha is not None:
                manifest = self._scope_replay_manifest()
                scope_replay_snapshot = {
                    "path": relative_scope_path,
                    "sha256": manifest.artifact_sha256,
                    "mode": scope_replay.mode,
                    "provider_id": scope_replay.provider_id,
                    "scope_protocol_fingerprint": manifest.scope_protocol_fingerprint,
                    "producer_config_fingerprint": manifest.producer_config_fingerprint,
                    "dataset_sha256": manifest.dataset_sha256,
                    "entries": [
                        {
                            **asdict(entry),
                            "mode": entry.mode.value,
                            "allowed_files": list(entry.allowed_files),
                        }
                        for entry in manifest.entries
                    ],
                }
        for method in self.config.methods:
            for option, template in sorted(method.options.items()):
                if option in {"artifact_lock_manifest", "draft_artifact"}:
                    path = _artifact_template_path(
                        self.project_root,
                        str(template),
                        repository="",
                        task_id="",
                    )
                    relative = path.relative_to(self.project_root).as_posix()
                    baseline_artifacts[relative] = sha256_file(path) if path.is_file() else None
                    if option == "artifact_lock_manifest" and path.is_file():
                        lock = _load_method_artifact_lock(method, self.project_root)
                        snapshot = {
                            "sha256": lock.artifact_sha256,
                            "entries": [asdict(entry) for entry in lock.entries],
                        }
                        prior = baseline_artifact_locks.setdefault(relative, snapshot)
                        if prior != snapshot:
                            raise BaselineArtifactError(
                                "one artifact lock path resolved to inconsistent immutable snapshots"
                            )
                    continue
                if option not in {"dense_artifact", "sparse_artifact", "summary_artifact"}:
                    continue
                for record in selected:
                    path = _artifact_template_path(
                        self.project_root,
                        str(template),
                        repository=record.task.repository,
                        task_id=record.task.task_id,
                    )
                    relative = path.relative_to(self.project_root).as_posix()
                    baseline_artifacts[relative] = sha256_file(path) if path.is_file() else None
        upstream_evidence = {
            "schema_version": "archgen.upstream-producer-evidence.v1",
            "families": {},
        }
        if not self.runtime.no_api and any(
            method.fidelity == "upstream" and method.name.startswith(("reacc", "infercom"))
            for method in self.config.methods
        ):
            upstream_evidence = _upstream_producer_snapshot(
                self.config,
                self.project_root,
                selected,
            )
        return {
            "schema_version": "archgen.resolved-execution.v1",
            "config_fingerprint": self.config.fingerprint(),
            "implementation": _implementation_snapshot(self.project_root),
            "runtime": {
                "no_api": self.runtime.no_api,
                "dry_run": self.runtime.dry_run,
                "seed": self.runtime.seed,
                "workers": self.runtime.workers,
                "max_cost_usd": self.runtime.max_cost_usd,
                "warmup_runs": self.runtime.warmup_runs,
                "repetitions": self.runtime.repetitions,
                "fail_fast": self.runtime.fail_fast,
            },
            "selection": {
                "task_ids": [record.task.task_id for record in selected],
                "requested_task_ids": list(self.options.task_ids),
                "limit": self.options.limit,
            },
            "dataset": _dataset_manifest_payload(
                self.project_root,
                self.config,
                self.task_file,
                all_records,
                source_records=all_records,
            ),
            "benchmark_targets_fingerprint": fingerprint(
                {repository: sorted(paths) for repository, paths in sorted(targets.items())}
            ),
            "repository_revisions": revisions,
            "task_views": task_views,
            "safety_protocol": safety_protocol_manifest(
                self.config.methods,
                language=self.config.dataset.language,
            ),
            "baseline_artifacts": baseline_artifacts,
            "baseline_artifact_locks": baseline_artifact_locks,
            "archgen_scope_replay": scope_replay_snapshot,
            "upstream_producer_evidence": upstream_evidence,
        }

    def _model_manifest(self) -> dict[str, Any]:
        unixcoder_weight = _resolve(self.project_root, self.config.embedding.checkpoint) / "pytorch_model.bin"
        reacc_root = _resolve(self.project_root, self.config.reacc_retriever.checkpoint)
        reacc_weight = reacc_root / "pytorch_model.bin"
        enre_java = _resolve(self.project_root, self.config.static_analysis.java_jar)
        enre_python = self.project_root / "utils/ENRE-py"
        tokenizer_snapshot = self.counter.local_snapshot_path()
        tokenizer_snapshot_sha256 = (
            None
            if tokenizer_snapshot is None
            else sha256_resolved_tree(
                tokenizer_snapshot,
                containment_root=tokenizer_snapshot.parent.parent,
            )
        )
        return {
            "llm": {
                "provider": self.config.llm.provider,
                "base_url": self.config.llm.base_url,
                "model_id": self.config.llm.model_id,
                "thinking": self.config.llm.thinking,
                "temperature": self.config.llm.temperature,
                "top_p": self.config.llm.top_p,
                "candidates": self.config.llm.candidates,
                "max_input_tokens": self.config.llm.max_input_tokens,
                "max_output_tokens": self.config.llm.max_output_tokens,
            },
            "tokenizer": {
                **self.config.tokenizer.model_dump(mode="json"),
                "observed_snapshot_sha256": tokenizer_snapshot_sha256,
                "observed_snapshot_revision": (
                    None if tokenizer_snapshot is None else tokenizer_snapshot.name
                ),
            },
            "embedding": {
                **self.config.embedding.model_dump(mode="json"),
                "weight_sha256": sha256_file(unixcoder_weight) if unixcoder_weight.is_file() else None,
                "observed_checkpoint_tree_sha256": sha256_tree(unixcoder_weight.parent),
                "observed_checkpoint_tree_regular": is_regular_tree(unixcoder_weight.parent),
            },
            "reacc": {
                **self.config.reacc_retriever.model_dump(mode="json"),
                "observed_weight_sha256": sha256_file(reacc_weight) if reacc_weight.is_file() else None,
                "observed_checkpoint_tree_sha256": sha256_tree(reacc_root),
                "observed_checkpoint_tree_regular": is_regular_tree(reacc_root),
            },
            "baseline_artifacts": [
                {
                    "method": method.name,
                    "fidelity": method.fidelity,
                    "artifacts": {
                        key: value
                        for key, value in sorted(method.options.items())
                        if "artifact" in key
                    },
                    "identity_locks": {
                        key: value
                        for key, value in sorted(method.options.items())
                        if "backend" in key or "model" in key
                    },
                }
                for method in self.config.methods
                if any("artifact" in key for key in method.options)
            ],
            "static_analysis": {
                "frontend": "ENRE",
                "java_jar_sha256": sha256_file(enre_java) if enre_java.is_file() else None,
                "java_jar_regular": enre_java.is_file() and not enre_java.is_symlink(),
                "python_source_tree_sha256": sha256_tree(enre_python),
                "python_source_tree_regular": is_regular_tree(enre_python),
            },
        }

    def _base_repository(
        self,
        repository: str,
        targets: Mapping[str, frozenset[str]],
    ) -> SharedSafeRepository:
        return SharedSafeRepository(
            self.repositories_root / repository,
            repository=repository,
            language=self.config.dataset.language,
            opaque_paths=targets.get(repository, ()),
        )

    def _prepare_architectures(
        self,
        selected: Sequence[DatasetRecord],
        all_records: Sequence[DatasetRecord],
        targets: Mapping[str, frozenset[str]],
        run_root: Path,
        store: ArtifactStore,
        recorder: SpanRecorder,
        *,
        method: str,
    ) -> dict[str, ArchitectureBundle]:
        """Run Stage 1 and Stage 2 once per repository and seal the bundle."""

        repositories = sorted({record.task.repository for record in selected})
        labels_by_repository: dict[str, list[DatasetRecord]] = {}
        for record in all_records:
            labels_by_repository.setdefault(record.task.repository, []).append(record)
        shared = run_root / self.config.dataset.language / "_shared" / _component(self.config.experiment_name)
        shared.mkdir(parents=True, exist_ok=True)
        ledger = RequestLedger(shared / "offline_requests.jsonl")
        offline_generator = DeepSeekGenerator(
            self.config.llm,
            self.counter,
            ledger=ledger,
            cost_guard=self.cost_guard,
            no_api=self.runtime.no_api,
        )
        if self.runtime.no_api:
            embedder: Any = DeterministicEmbedder()
        else:
            embedding_config = self.config.embedding.model_copy(
                update={"checkpoint": str(_resolve(self.project_root, self.config.embedding.checkpoint))}
            )
            embedder = UniXcoderEmbedder(embedding_config)

        bundles: dict[str, ArchitectureBundle] = {}
        for repository in repositories:
            root = self.repositories_root / repository
            if not root.is_dir():
                continue
            relative = (
                Path(self.config.dataset.language)
                / "_shared"
                / _component(self.config.experiment_name)
                / "architectures"
                / f"{_component(repository)}.json"
            )
            artifact = run_root / relative
            if artifact.is_file():
                sidecar = artifact.with_suffix(artifact.suffix + ".provenance.json")
                if not sidecar.is_file():
                    raise ValueError(f"cached architecture has no provenance: {artifact}")
                artifact_provenance = json.loads(sidecar.read_text(encoding="utf-8"))
                if artifact_provenance.get("sha256") != sha256_file(artifact):
                    raise ValueError(f"cached architecture checksum mismatch: {artifact}")
                expected_source = "enre" if self.config.static_analysis.run_enre else "lexical_smoke"
                if artifact_provenance.get("static_analysis_source") != expected_source:
                    raise ValueError(
                        "cached architecture static-analysis provenance does not match the resolved configuration"
                    )
                if expected_source == "enre":
                    raw_report = artifact_provenance.get("enre_report")
                    raw_digest = artifact_provenance.get("enre_report_sha256")
                    receipt = artifact_provenance.get("enre_execution_receipt")
                    if not isinstance(raw_report, str) or not isinstance(receipt, str):
                        raise ValueError("cached ENRE architecture has no raw-report provenance")
                    report_path = (run_root / raw_report).resolve()
                    receipt_path = (run_root / receipt).resolve()
                    if (
                        run_root.resolve() not in report_path.parents
                        or run_root.resolve() not in receipt_path.parents
                        or not report_path.is_file()
                        or not receipt_path.is_file()
                        or not isinstance(raw_digest, str)
                        or sha256_file(report_path) != raw_digest
                    ):
                        raise ValueError("cached ENRE evidence is missing or has changed")
                    for sealed in (report_path, receipt_path):
                        sealed_sidecar = sealed.with_suffix(sealed.suffix + ".provenance.json")
                        if not sealed_sidecar.is_file():
                            raise ValueError("cached ENRE evidence has no provenance sidecar")
                        sealed_provenance = json.loads(sealed_sidecar.read_text(encoding="utf-8"))
                        if sealed_provenance.get("sha256") != sha256_file(sealed):
                            raise ValueError("cached ENRE evidence checksum does not match its sidecar")
                self._architecture_sources[repository] = expected_source
                with recorder.span(
                    COARSE_OFFLINE,
                    cache_hit=True,
                    metadata={"repository": repository, "method": method, "applicable": True},
                ):
                    serialized = json.loads(artifact.read_text(encoding="utf-8"))
                    expected_opaque = frozenset(targets.get(repository, ()))
                    if frozenset(serialized.get("opaque_paths", ())) != expected_opaque:
                        raise ValueError("cached architecture target mask does not match the dataset")
                    for record in labels_by_repository.get(repository, []):
                        LeakageGuard.for_task(record.task, record.label).audit_object(
                            serialized,
                            location=f"cached_architecture:{repository}",
                        )
                    bundle = bundle_from_dict(serialized)
                bundles[repository] = bundle
                continue

            base = self._base_repository(repository, targets)
            with recorder.span(
                COARSE_OFFLINE,
                metadata={"repository": repository, "method": method, "applicable": True},
            ):
                enre_evidence: dict[str, Any] = {}
                if self.config.static_analysis.run_enre:
                    enre_root = shared / "enre"
                    enre_root.mkdir(exist_ok=True)
                    attempt = 1
                    while (enre_root / f"{_component(repository)}-{attempt}").exists():
                        attempt += 1
                    execution = run_enre(
                        base,
                        project_root=self.project_root,
                        output_dir=enre_root / f"{_component(repository)}-{attempt}",
                        python_command=self.config.static_analysis.python_command,
                        java_jar=self.config.static_analysis.java_jar,
                    )
                    relations, skeletons = parse_safe_enre(execution, base)
                    report_payload = json.loads(execution.report_path.read_text(encoding="utf-8"))
                    for record in labels_by_repository.get(repository, []):
                        LeakageGuard.for_task(record.task, record.label).audit_object(
                            report_payload,
                            location=f"raw_enre_report:{repository}",
                        )
                    report_relative = execution.report_path.relative_to(run_root)
                    report_sidecar = execution.report_path.with_suffix(
                        execution.report_path.suffix + ".provenance.json"
                    )
                    if not report_sidecar.exists():
                        store.seal_existing(
                            report_relative,
                            extra_provenance={"kind": "raw_enre_report", "repository": repository},
                        )
                    receipt_relative = report_relative.parent / "archgen_execution_receipt.json"
                    command = [
                        argument.replace(str(run_root), "{run_root}").replace(
                            str(self.project_root), "{project_root}"
                        )
                        for argument in execution.command
                    ]
                    store.write_json(
                        receipt_relative,
                        {
                            "schema_version": "archgen.enre-execution.v1",
                            "repository": repository,
                            "language": base.language,
                            "command": command,
                            "returncode": execution.returncode,
                            "report": report_relative.as_posix(),
                            "report_sha256": sha256_file(execution.report_path),
                            "stdout_tail_sha256": hashlib.sha256(
                                execution.stdout_tail.encode("utf-8")
                            ).hexdigest(),
                        },
                    )
                    enre_evidence = {
                        "enre_report": report_relative.as_posix(),
                        "enre_report_sha256": sha256_file(execution.report_path),
                        "enre_execution_receipt": receipt_relative.as_posix(),
                    }
                else:
                    relations = lexical_relations(base)
                    skeletons = {
                        path: (
                            base.path_only_description(path)
                            if base.is_opaque(path)
                            else safe_source_skeleton(base.language, path, base.read_text(path))
                        )
                        for path in base.paths()
                    }

                def summarize_file(path: str, skeleton: str, repo: str = repository) -> str:
                    if self.runtime.no_api:
                        return deterministic_file_responsibility(path, skeleton)
                    prompt = file_responsibility_prompt(path, skeleton)
                    return offline_generator.generate(
                        prompt,
                        request_metadata={"stage": "file_summary", "repository": repo, "path": path},
                    )

                def summarize_module(summary_input: str, repo: str = repository) -> str:
                    if self.runtime.no_api:
                        for line in summary_input.splitlines():
                            if line.startswith("Responsibility"):
                                return line.split(":", 1)[-1].strip()
                        return ""
                    return offline_generator.generate(
                        module_responsibility_prompt(summary_input),
                        request_metadata={"stage": "module_summary", "repository": repo},
                    )

                fusion = FusionConfig(
                    directory_weight=self.config.recovery.directory_weight,
                    relation_weight=self.config.recovery.relation_weight,
                    semantic_weight=self.config.recovery.semantic_weight,
                    relation_type_weights=self.config.static_analysis.relation_weights,
                    semantic_mode=self.config.recovery.semantic_mode,
                    semantic_k=self.config.recovery.semantic_k,
                    semantic_cosine_threshold=self.config.recovery.semantic_cosine_threshold,
                    resolution=self.config.recovery.resolution,
                )
                bundle = build_architecture_bundle(
                    base.paths(),
                    relations,
                    skeletons,
                    opaque_paths=base.opaque_paths,
                    fusion_config=fusion,
                    summarize_file=summarize_file,
                    summarize_module=summarize_module,
                    embed_one=lambda text: embedder.embed([text])[0],
                    summary_token_budget=self.config.recovery.summary_input_tokens,
                    token_counter=self.counter.count,
                    representative_limit=self.config.recovery.representative_paths,
                    neighbor_limit=self.config.recovery.dependency_neighbors,
                )
                serialized = bundle_as_dict(bundle)
                for record in labels_by_repository.get(repository, []):
                    LeakageGuard.for_task(record.task, record.label).audit_object(
                        serialized,
                        location=f"architecture:{repository}",
                    )
                static_analysis_source = "enre" if self.config.static_analysis.run_enre else "lexical_smoke"
                store.write_json(
                    relative,
                    serialized,
                    extra_provenance={
                        "repository": repository,
                        "static_analysis_source": static_analysis_source,
                        **enre_evidence,
                    },
                )
                self._architecture_sources[repository] = static_analysis_source
            bundles[repository] = bundle
        if not ledger.path.exists():
            ledger.path.touch()
        sidecar = ledger.path.with_suffix(ledger.path.suffix + ".provenance.json")
        if not sidecar.exists():
            store.seal_existing(ledger.path.relative_to(run_root), extra_provenance={"stage": "offline"})
        return bundles

    def _method_embedder(
        self,
        spec: MethodSpec,
        method_dir: Path,
        ledger: RequestLedger,
    ) -> Any | None:
        if spec.profile == "adapted" or self.runtime.no_api:
            return None
        profile = self._profile(spec)
        if spec.name.startswith("reacc") and profile == "upstream" and self.config.dataset.language == "python":
            # The formal Python profile consumes task-scoped official max-8
            # dense score artifacts; a CLS embedder would be a false upstream
            # claim and must never be substituted here.
            return None
        if spec.name.startswith("reacc"):
            return CachingTextEmbedder(
                LocalTransformerCLSEmbedder(
                    _resolve(self.project_root, self.config.reacc_retriever.checkpoint),
                    model_id=(
                        f"{self.config.reacc_retriever.model_id}"
                        f"@{self.config.reacc_retriever.revision}"
                    ),
                )
            )
        if spec.name.startswith("infercom"):
            embedding_config = self.config.embedding.model_copy(
                update={"checkpoint": str(_resolve(self.project_root, self.config.embedding.checkpoint))}
            )
            return CachingTextEmbedder(InferComUniXcoderEmbedder(embedding_config))
        if spec.name.startswith("hcp") and spec.profile == "upstream":
            model = str(spec.options.get("embedding_model", "text-embedding-ada-002"))
            return CachingTextEmbedder(
                OpenAITextEmbedder(
                    model_id=model,
                    api_key_env=str(spec.options.get("embedding_api_key_env", "HCP_EMBEDDING_API_KEY")),
                    ledger=ledger,
                    cost_guard=self.cost_guard,
                    token_counter=self.counter,
                    cost_per_million_tokens=(
                        None
                        if spec.options.get("cost_per_million_tokens") is None
                        else float(spec.options["cost_per_million_tokens"])
                    ),
                    no_api=self.runtime.no_api,
                    timeout_seconds=float(spec.options.get("embedding_timeout_seconds", 60.0)),
                    max_retries=int(spec.options.get("embedding_max_retries", 4)),
                    retry_min_seconds=float(spec.options.get("embedding_retry_min_seconds", 1.0)),
                    retry_max_seconds=float(spec.options.get("embedding_retry_max_seconds", 20.0)),
                )
            )
        embedding_config = self.config.embedding.model_copy(
            update={"checkpoint": str(_resolve(self.project_root, self.config.embedding.checkpoint))}
        )
        return CachingTextEmbedder(UniXcoderEmbedder(embedding_config))

    @staticmethod
    def _profile(spec: MethodSpec) -> str:
        if spec.fidelity == "adapted" or spec.profile == "adapted":
            return "adapted"
        if spec.fidelity == "faithful_port":
            return "faithful_port"
        return "upstream"

    def _task_baseline_adapters(
        self,
        spec: MethodSpec,
        task: CompletionTask,
        base: SharedSafeRepository,
    ) -> TaskBaselineAdapters:
        """Load and cache exact task-view artifacts before baseline retrieval."""

        if (
            self._profile(spec) != "upstream"
            or task.language != "python"
            or not spec.name.startswith(("reacc", "infercom"))
        ):
            return TaskBaselineAdapters()
        lock_key = (
            str(spec.options.get("artifact_lock_manifest", "")),
            None
            if spec.options.get("artifact_lock_manifest_sha256") is None
            else str(spec.options["artifact_lock_manifest_sha256"]),
        )
        with self._state_lock:
            artifact_lock = self._baseline_lock_cache.get(lock_key)
        if artifact_lock is None:
            loaded_lock = _load_method_artifact_lock(spec, self.project_root)
            with self._state_lock:
                artifact_lock = self._baseline_lock_cache.setdefault(lock_key, loaded_lock)
        with self._state_lock:
            # A repository may contain several cursor overlays for one path.
            # The repository revision excludes the current file's content;
            # task/view hashes bind the prefix separately.  Cache per task to
            # keep those identities visibly separate at this boundary.
            revision_key = (task.repository, task.task_id)
            repository_revision = self._repository_revision_cache.get(revision_key)
        task_view = TaskVisibleRepository(base, task)
        if repository_revision is None:
            repository_revision = task_view.revision().revision
            with self._state_lock:
                self._repository_revision_cache.setdefault(revision_key, repository_revision)
        task_view_key = fingerprint(
            repository_revision,
            task.task_id,
            task.file_path,
            task.prefix,
            task.cursor_prefix,
            spec.options,
            self.config.tool_version,
        )
        cache_key = (
            spec.name.removesuffix("_archgen"),
            task.repository,
            task.task_id,
            repository_revision,
            task_view_key,
        )
        with self._state_lock:
            cached = self._baseline_adapter_cache.get(cache_key)
        if cached is not None:
            return cached

        if spec.name.startswith("reacc"):
            dense_path = _artifact_template_path(
                self.project_root,
                str(spec.options["dense_artifact"]),
                repository=task.repository,
                task_id=task.task_id,
            )
            sparse_path = _artifact_template_path(
                self.project_root,
                str(spec.options["sparse_artifact"]),
                repository=task.repository,
                task_id=task.task_id,
            )
            dense = load_reacc_dense_score_artifact(
                dense_path,
                expected_repository_revision=repository_revision,
                expected_backend_version=spec.options.get("dense_backend_version"),
                expected_model_revision=spec.options.get("dense_model_revision"),
                expected_model_checksum_sha256=spec.options.get("dense_model_checksum_sha256"),
            )
            sparse = load_reacc_sparse_score_artifact(
                sparse_path,
                expected_repository_revision=repository_revision,
                expected_backend_version=spec.options.get("sparse_backend_version"),
                expected_backend_config_sha256=spec.options.get("sparse_backend_config_sha256"),
            )
            _verify_expected_artifact_sha256(
                dense,
                _locked_artifact_sha256(
                    artifact_lock,
                    kind=REACC_DENSE_LOCK_KIND,
                    project_root=self.project_root,
                    repository=task.repository,
                    task_id=task.task_id,
                    repository_revision=repository_revision,
                    path=dense_path,
                ),
                "ReACC dense",
            )
            _verify_expected_artifact_sha256(
                sparse,
                _locked_artifact_sha256(
                    artifact_lock,
                    kind=REACC_SPARSE_LOCK_KIND,
                    project_root=self.project_root,
                    repository=task.repository,
                    task_id=task.task_id,
                    repository_revision=repository_revision,
                    path=sparse_path,
                ),
                "ReACC sparse",
            )
            loaded = TaskBaselineAdapters(reacc_dense=dense, reacc_sparse=sparse)
        elif spec.name.startswith("infercom"):
            draft_path = _artifact_template_path(
                self.project_root,
                str(spec.options["draft_artifact"]),
                repository="",
                task_id="",
            )
            draft_digest = str(spec.options["draft_artifact_sha256"])
            draft_cache_key = (draft_path.as_posix(), draft_digest)
            with self._state_lock:
                draft_artifact = self._infercom_draft_cache.get(draft_cache_key)
            if draft_artifact is None:
                loaded_draft_artifact = _load_infercom_draft_artifact(spec, self.project_root)
                with self._state_lock:
                    draft_artifact = self._infercom_draft_cache.setdefault(
                        draft_cache_key,
                        loaded_draft_artifact,
                    )
            summary_path = _artifact_template_path(
                self.project_root,
                str(spec.options["summary_artifact"]),
                repository=task.repository,
                task_id=task.task_id,
            )
            summary = load_infercom_summary_artifact(
                summary_path,
                expected_repository_revision=repository_revision,
                expected_model_id=spec.options.get("summary_model_id"),
                expected_model_revision=spec.options.get("summary_model_revision"),
                expected_model_checksum_sha256=spec.options.get("summary_model_checksum_sha256"),
            )
            _verify_expected_artifact_sha256(
                summary,
                _locked_artifact_sha256(
                    artifact_lock,
                    kind=INFERCOM_SUMMARY_LOCK_KIND,
                    project_root=self.project_root,
                    repository=task.repository,
                    task_id=task.task_id,
                    repository_revision=repository_revision,
                    path=summary_path,
                ),
                "InferCom summary",
            )
            draft_prompt = build_draft_prompt(task)
            draft_generator = InferComDraftReplayGenerator(
                draft_artifact,
                task_id=task.task_id,
                repository=task.repository,
                repository_revision=repository_revision,
                task_hash=_infercom_task_hash(task),
                view_hash=task_view.view_hash(),
                draft_prompt_sha256=draft_prompt_sha256(draft_prompt),
                expected_provider_id=str(spec.options["draft_provider_id"]),
                expected_model_id=self.config.llm.model_id,
                expected_generation_parameters=_infercom_draft_generation_parameters(self.config),
            )
            loaded = TaskBaselineAdapters(infercom_summary=summary, infercom_draft=draft_generator)
        else:
            loaded = TaskBaselineAdapters()
        with self._state_lock:
            return self._baseline_adapter_cache.setdefault(cache_key, loaded)

    def _adapted_dependency_graph(
        self,
        task: CompletionTask,
        view: TaskVisibleRepository,
    ) -> Mapping[str, Sequence[str]]:
        """Safe path/stem fallback used only by explicitly adapted smoke profiles."""

        paths = view.paths()
        by_stem = {Path(path).stem: path for path in paths}
        names: list[str] = []
        if task.language == "python":
            names.extend(
                match.group(1).split(".")[-1]
                for match in re.finditer(r"^\s*(?:from|import)\s+([A-Za-z_][\w.]*)", task.prefix, re.MULTILINE)
            )
        else:
            names.extend(
                match.group(1).split(".")[-1]
                for match in re.finditer(r"^\s*import\s+([A-Za-z_$][\w.$]*)", task.prefix, re.MULTILINE)
            )
        return {task.file_path: tuple(sorted({by_stem[name] for name in names if name in by_stem}))}

    def _hcp_dependency_inputs(
        self,
        spec: MethodSpec,
        task: CompletionTask,
        view: TaskVisibleRepository,
        bundle: ArchitectureBundle | None,
    ) -> tuple[Mapping[str, Sequence[str]] | None, str | None]:
        """Return an HCP dependency graph plus an honest source label.

        Java faithful-port runs require the shared architecture to have been
        produced by ENRE.  Because benchmark targets are intentionally opaque
        in that artifact, their direct imports are resolved separately by
        parsing only the task-visible prefix.  Adapted smoke runs retain the
        historical safe fallback but never label it as verified provenance.
        """

        if not spec.name.startswith("hcp"):
            return None, None
        profile = self._profile(spec)
        if profile == "adapted":
            return self._adapted_dependency_graph(task, view), None
        if task.language != "java":
            # Python upstream HCP performs its own safe tree-sitter resolution
            # inside hcp_retrieve when no dependency graph is provided.
            return None, None
        if bundle is None:
            raise HCPDependencyProvenanceError("Java HCP faithful_port requires a verified ENRE architecture bundle")
        if self._architecture_sources.get(task.repository) != "enre":
            raise HCPDependencyProvenanceError("Java HCP faithful_port architecture bundle lacks ENRE provenance")
        if task.file_path not in bundle.opaque_paths or task.file_path not in bundle.architecture.fusion.graph:
            raise HCPDependencyProvenanceError(
                "Java HCP faithful_port ENRE bundle does not contain the target as an opaque path-only node"
            )
        visible_prefix = view.read_text(task.file_path)
        try:
            dependencies = _java_tree_sitter_dependencies(
                visible_prefix,
                view.paths(),
                target_path=task.file_path,
            )
        except RuntimeError as error:
            raise HCPDependencyProvenanceError(str(error)) from error
        return {task.file_path: dependencies}, "tree-sitter-java"

    def _coarse_config(self) -> CoarseConfig:
        budget = self.config.coarse.budget
        return CoarseConfig(
            lambda_weight=self.config.coarse.lambda_,
            alpha=self.config.coarse.alpha,
            b_min=self.config.coarse.b_min,
            b_max=self.config.coarse.b_max,
            rho=self.config.coarse.rho,
            budget_mode="auto" if budget == "auto" else "fixed",
            fixed_k=None if budget == "auto" else int(budget),
            archgen_mode=self.config.archgen_mode,
        )

    def _scope_replay_manifest(self) -> ReACCCandidateScopeManifest:
        cached = self._scope_replay_cache
        if cached is not None:
            return cached
        replay = self.config.archgen_scope_replay
        if replay.artifact is None or replay.artifact_sha256 is None:
            raise ReACCInputPackError("ArchGen scope replay is not configured")
        artifact = _artifact_template_path(
            self.project_root,
            replay.artifact,
            repository="",
            task_id="",
        )
        loaded = load_reacc_candidate_scope_manifest(
            artifact,
            expected_sha256=replay.artifact_sha256,
            expected_scope_protocol_fingerprint=reacc_scope_protocol_fingerprint(self.config),
            expected_dataset_sha256=sha256_file(self.task_file),
        )
        with self._state_lock:
            if self._scope_replay_cache is None:
                self._scope_replay_cache = loaded
            return self._scope_replay_cache

    def _verify_live_scope(
        self,
        task: CompletionTask,
        view: TaskVisibleRepository,
        scope: CandidateScope,
        guard: LeakageGuard,
    ) -> None:
        replay = self.config.archgen_scope_replay
        if replay.mode == "disabled":
            return
        expected = self._scope_replay_manifest().entry(
            repository=task.repository,
            task_id=task.task_id,
            repository_revision=view.revision().revision,
            view_hash=view.view_hash(),
            mode=self.config.archgen_mode,
        )
        replay_method_input = {
            "intent": expected.intent,
            "allowed_files": list(expected.allowed_files),
        }
        guard.audit_object(replay_method_input, location="archgen_scope_replay")
        if any(path not in view.paths() for path in expected.allowed_files):
            raise ReACCInputPackError("ArchGen scope replay contains an unavailable path")
        observed = (
            scope.task_id,
            scope.current_module_id,
            scope.intent,
            scope.external_budget,
            scope.allowed_files,
            scope.mode,
        )
        sealed = (
            expected.task_id,
            expected.current_module_id,
            expected.intent,
            expected.external_budget,
            expected.allowed_files,
            expected.mode,
        )
        if observed != sealed:
            raise ReACCInputPackError(
                "live ArchGen candidate scope differs from the sealed upstream-retrieval scope"
            )

    def _scope(
        self,
        task: CompletionTask,
        bundle: ArchitectureBundle,
        generator: Any,
        architecture_embedder: Any,
        recorder: SpanRecorder,
        *,
        warmup: bool,
        repetition: int,
        guard: LeakageGuard,
    ) -> CandidateScope:
        """Run Stage 3 intent inference, embedding, and module retrieval."""

        current_id = bundle.architecture.file_to_module.get(task.file_path)
        modules = {module.module_id: module for module in bundle.modules}
        current = modules.get(current_id) if current_id else None
        related = select_related_modules(bundle, current_id, limit=self.config.recovery.dependency_neighbors)
        prompt = intent_prompt(task, current, related)
        if self.counter.count(prompt) > self.config.llm.max_input_tokens:
            raise ValueError("task intent prompt exceeds the configured input budget")
        guard.audit_text(prompt, location="intent_prompt")
        with recorder.span(
            INTENT_API,
            warmup=warmup,
            network=False,
            metadata={"task_id": task.task_id, "repetition": repetition},
        ) as intent_span:
            if self.runtime.no_api:
                intent = deterministic_intent(task)
            else:
                intent = generator.generate(
                    prompt,
                    request_metadata={
                        "task_id": task.task_id,
                        "stage": "task_intent",
                        "warmup": warmup,
                        "repetition": repetition,
                    },
                )
                diagnostics = generator.consume_diagnostics()
                intent_span.mark_cache_hit(bool(diagnostics.get("cache_hit", False)))
                intent_span.network = bool(diagnostics.get("network", False))
                intent_span.add_retry(int(diagnostics.get("retry_count", 0)))
        with recorder.span(
            INTENT_EMBEDDING,
            warmup=warmup,
            metadata={"task_id": task.task_id, "repetition": repetition},
        ):
            intent_embedding = architecture_embedder.embed([intent])[0]
        with recorder.span(
            MODULE_RANKING,
            warmup=warmup,
            metadata={"task_id": task.task_id, "repetition": repetition},
        ):
            return coarse_scope(
                task,
                bundle,
                intent=intent,
                intent_embedding=intent_embedding,
                config=self._coarse_config(),
            )

    def _fit_evidence(
        self,
        task: CompletionTask,
        method: Any,
        evidence: Sequence[EvidenceFragment],
        scope: CandidateScope | None,
        context_budget: int,
    ) -> tuple[EvidenceFragment, ...]:
        base_prompt = method.construct_prompt(task, (), scope)
        remaining = min(
            context_budget,
            max(0, self.config.llm.max_input_tokens - self.counter.count(base_prompt) - 64),
        )
        selected: list[EvidenceFragment] = []
        for fragment in evidence:
            if remaining <= 0:
                break
            content = fragment.content
            if self.counter.count(content) > remaining:
                low, high, best = 0, len(content), ""
                while low <= high:
                    middle = (low + high) // 2
                    candidate = content[:middle]
                    if self.counter.count(candidate) <= remaining:
                        best = candidate
                        low = middle + 1
                    else:
                        high = middle - 1
                content = best.rstrip()
            if content:
                selected.append(replace(fragment, content=content))
                remaining -= self.counter.count(content)
        return tuple(selected)

    def _make_method(
        self,
        spec: MethodSpec,
        generator: Any,
        embedder: Any,
        dependency_graph: Mapping[str, Sequence[str]] | None = None,
        dependency_source: str | None = None,
        baseline_adapters: TaskBaselineAdapters | None = None,
        shared_shards: dict[tuple[str, int], Any] | None = None,
        shared_function_shards: dict[tuple[str, str], Any] | None = None,
        request_metadata: Mapping[str, Any] | None = None,
    ) -> Any:
        profile = self._profile(spec)
        adapters = baseline_adapters or TaskBaselineAdapters()
        draft_generator = adapters.infercom_draft or generator
        if (
            adapters.infercom_draft is not None
            and spec.name.startswith("infercom")
            and spec.options.get("draft_mode") == "live_verify"
        ):
            draft_generator = _LiveVerifiedDraftGenerator(generator, adapters.infercom_draft)
        return get_method(
            spec.name,
            generator=generator,
            embedder=embedder,
            draft_generator=draft_generator,
            seed=self.runtime.seed,
            chunk_size=spec.chunk_tokens,
            random_context_tokens=spec.context_tokens,
            token_counter=self.counter.count,
            infercom_per_channel=spec.retrieval_top_k,
            hcp_top_k=spec.retrieval_top_k,
            hcp_top_p=float(spec.options.get("top_p", 0.1)) if spec.name.startswith("hcp") else 0.1,
            reacc_profile=profile if spec.name.startswith("reacc") else "adapted",
            infercom_profile=profile if spec.name.startswith("infercom") else "adapted",
            hcp_profile=profile if spec.name.startswith("hcp") else "adapted",
            hcp_dependency_graph=dependency_graph,
            hcp_dependency_source=dependency_source,
            reacc_dense_adapter=adapters.reacc_dense,
            reacc_sparse_adapter=adapters.reacc_sparse,
            infercom_summary_adapter=adapters.infercom_summary,
            shared_shards=shared_shards,
            shared_function_shards=shared_function_shards,
            request_metadata=request_metadata,
        )

    def _run_task(
        self,
        record: DatasetRecord,
        spec: MethodSpec,
        base: SharedSafeRepository,
        bundle: ArchitectureBundle | None,
        generator: Any,
        fine_embedder: Any,
        architecture_embedder: Any,
        recorder: SpanRecorder,
        shared_shards: dict[tuple[str, int], Any],
        shared_function_shards: dict[tuple[str, str], Any],
    ) -> dict[str, Any]:
        """Orchestrate Stages 3–5, then evaluate outside the stage boundary."""

        guard = LeakageGuard.for_task(record.task, record.label)
        kept_prediction: Any | None = None
        total_trials = self.runtime.warmup_runs + self.runtime.repetitions
        try:
            for trial in range(total_trials):
                warmup = trial < self.runtime.warmup_runs
                repetition = trial - self.runtime.warmup_runs
                with recorder.span(
                    TASK_VIEW,
                    warmup=warmup,
                    metadata={
                        "task_id": record.task.task_id,
                        "repetition": repetition,
                    },
                ):
                    view = TaskVisibleRepository(base, record.task)
                with recorder.span(
                    TOTAL_ONLINE,
                    warmup=warmup,
                    metadata={
                        "task_id": record.task.task_id,
                        "method": METHOD_SLUG_TO_NAME[spec.name],
                        "repetition": repetition,
                        "excludes_task_view": True,
                    },
                ):
                    scope: CandidateScope | None = None
                    with recorder.span(
                        COARSE_RETRIEVAL,
                        cache_hit=not spec.name.endswith("_archgen"),
                        warmup=warmup,
                        metadata={
                            "task_id": record.task.task_id,
                            "repetition": repetition,
                            "applicable": spec.name.endswith("_archgen"),
                        },
                    ):
                        if spec.name.endswith("_archgen"):
                            if bundle is None:
                                raise RuntimeError("ArchGen architecture artifact is unavailable")
                            scope = self._scope(
                                record.task,
                                bundle,
                                generator,
                                architecture_embedder,
                                recorder,
                                warmup=warmup,
                                repetition=repetition,
                                guard=guard,
                            )
                            self._verify_live_scope(record.task, view, scope, guard)
                    with recorder.span(
                        FINE_RETRIEVAL,
                        warmup=warmup,
                        metadata={"task_id": record.task.task_id, "repetition": repetition},
                    ) as retrieval_span:
                        dependency_graph, dependency_source = self._hcp_dependency_inputs(
                            spec,
                            record.task,
                            view,
                            bundle,
                        )
                        baseline_adapters = _audited_baseline_adapters(
                            self._task_baseline_adapters(spec, record.task, base),
                            guard,
                        )
                        method = self._make_method(
                            spec,
                            generator,
                            fine_embedder,
                            dependency_graph=dependency_graph,
                            dependency_source=dependency_source,
                            baseline_adapters=baseline_adapters,
                            shared_shards=shared_shards,
                            shared_function_shards=shared_function_shards,
                            request_metadata={
                                "trial": trial,
                                "warmup": warmup,
                                "repetition": repetition,
                            },
                        )
                        try:
                            evidence = run_fine_retrieval(record.task, view, scope, method)
                        finally:
                            provider_diagnostics: dict[str, Mapping[str, Any]] = {}
                            if spec.name.startswith("infercom") and hasattr(
                                method.draft_generator, "consume_diagnostics"
                            ):
                                provider_diagnostics["infercom_draft"] = (
                                    method.draft_generator.consume_diagnostics()
                                )
                            if fine_embedder is not None and hasattr(
                                fine_embedder, "consume_diagnostics"
                            ):
                                provider_diagnostics["fine_embedding"] = (
                                    fine_embedder.consume_diagnostics()
                                )
                            _apply_provider_diagnostics(retrieval_span, provider_diagnostics)
                        guard.audit_object(
                            method.retrieval_metadata.get(record.task.task_id, {}),
                            location="retrieval_metadata",
                        )
                        guard.audit_object(
                            [{"path": fragment.path, "content": fragment.content} for fragment in evidence],
                            location="retrieved_evidence",
                        )
                        evidence = self._fit_evidence(
                            record.task,
                            method,
                            evidence,
                            scope,
                            spec.context_tokens,
                        )
                        prompt = construct_prompt(record.task, evidence, scope, method)
                        if self.counter.count(prompt) > self.config.llm.max_input_tokens:
                            raise ValueError("final prompt exceeds the configured input budget")
                        guard.audit_text(prompt, location="final_prompt")
                    with recorder.span(
                        FINAL_GENERATION,
                        warmup=warmup,
                        network=False,
                        metadata={"task_id": record.task.task_id, "repetition": repetition},
                    ) as generation_span:
                        prediction = run_code_generation(record.task, prompt, evidence, method)
                        if hasattr(generator, "consume_diagnostics"):
                            diagnostics = generator.consume_diagnostics()
                            generation_span.mark_cache_hit(bool(diagnostics.get("cache_hit", False)))
                            generation_span.network = bool(diagnostics.get("network", False))
                            generation_span.add_retry(int(diagnostics.get("retry_count", 0)))
                if not warmup and kept_prediction is None:
                    kept_prediction = prediction
            if kept_prediction is None:
                raise RuntimeError("timing configuration produced no measured prediction")
            metrics = evaluate_completion(
                kept_prediction.text,
                record.label.groundtruth,
                record.task.language,
                prefix=record.task.prefix,
            )
            return {
                "task_id": record.task.task_id,
                "status": "success",
                "prediction": kept_prediction.text,
                "prompt": kept_prediction.prompt,
                "evidence": [
                    {
                        "path": fragment.path,
                        "content": fragment.content,
                        "start_line": fragment.start_line,
                        "end_line": fragment.end_line,
                        "score": fragment.score,
                        "provider": fragment.provider,
                        "module_id": fragment.module_id,
                        "metadata": dict(fragment.metadata),
                    }
                    for fragment in kept_prediction.evidence
                ],
                "prediction_metadata": dict(kept_prediction.metadata),
                "metrics": metrics,
            }
        except (
            CostLimitExceeded,
            AmbiguousRequestError,
            LeakageDetected,
            HCPDependencyProvenanceError,
            InferComDraftReplayError,
            ReACCInputPackError,
        ):
            raise
        except Exception as exc:
            metrics = evaluate_completion(
                "",
                record.label.groundtruth,
                record.task.language,
                prefix=record.task.prefix,
            )
            return {
                "task_id": record.task.task_id,
                "status": "failure",
                "prediction": "",
                "prompt": "",
                "evidence": [],
                "prediction_metadata": {},
                "metrics": metrics,
                "failure": {"error_type": type(exc).__name__},
            }

    @staticmethod
    def _read_states(path: Path) -> dict[str, dict[str, Any]]:
        states: dict[str, dict[str, Any]] = {}
        if not path.exists():
            return states
        content = path.read_text(encoding="utf-8")
        lines = content.splitlines(keepends=True)
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                if index == len(lines) - 1 and not line.endswith(("\n", "\r")):
                    break
                raise
            states[str(raw["task_id"])] = raw
        return states

    def _task_execution_fingerprint(
        self,
        record: DatasetRecord,
        spec: MethodSpec,
        base: SharedSafeRepository | None,
    ) -> str:
        if base is None:
            repository_identity: Mapping[str, Any] = {"status": "unavailable"}
        else:
            view = TaskVisibleRepository(base, record.task)
            repository_identity = {
                "repository_revision": view.revision().revision,
                "view_hash": view.view_hash(),
            }
        task = record.task
        return fingerprint(
            "archgen.task-execution.v1",
            self.config.fingerprint(),
            sha256_file(self.task_file),
            spec.model_dump(mode="json"),
            {
                "seed": self.runtime.seed,
                "warmup_runs": self.runtime.warmup_runs,
                "repetitions": self.runtime.repetitions,
            },
            {
                "task_id": task.task_id,
                "repository": task.repository,
                "language": task.language,
                "file_path": task.file_path,
                "prefix": task.prefix,
                "cursor_prefix": task.cursor_prefix,
                "cursor_line": task.cursor_line,
                "metadata": dict(task.metadata),
            },
            repository_identity,
            self.config.tool_version,
        )

    def _validate_persisted_state(
        self,
        state: Mapping[str, Any],
        record: DatasetRecord,
        spec: MethodSpec,
        base: SharedSafeRepository | None,
    ) -> None:
        task_id = record.task.task_id
        required = {
            "task_id",
            "status",
            "prediction",
            "prompt",
            "evidence",
            "prediction_metadata",
            "metrics",
            "execution_fingerprint",
            "timing_attempts",
            "timing_events",
        }
        allowed = required | {"failure"}
        state_keys = set(state)
        if state_keys != required and state_keys != allowed:
            raise ValueError(f"task state has missing or unknown fields: {task_id}")
        status = state.get("status")
        if state.get("task_id") != task_id or status not in {"success", "failure"}:
            raise ValueError(f"task state identity/status is invalid: {task_id}")
        if (status == "failure") != ("failure" in state):
            raise ValueError(f"task state failure payload is inconsistent: {task_id}")
        if not isinstance(state.get("prediction"), str) or not isinstance(state.get("prompt"), str):
            raise ValueError(f"task state prediction/prompt is malformed: {task_id}")
        if not isinstance(state.get("evidence"), list) or not isinstance(
            state.get("prediction_metadata"), Mapping
        ):
            raise ValueError(f"task state evidence/metadata is malformed: {task_id}")
        expected_fingerprint = self._task_execution_fingerprint(record, spec, base)
        if state.get("execution_fingerprint") != expected_fingerprint:
            raise ValueError(f"task state execution fingerprint changed: {task_id}")
        expected_metrics = evaluate_completion(
            str(state["prediction"]),
            record.label.groundtruth,
            record.task.language,
            prefix=record.task.prefix,
        )
        if state.get("metrics") != expected_metrics:
            raise ValueError(f"task state evaluator result is inconsistent: {task_id}")
        guard = LeakageGuard.for_task(record.task, record.label)
        guard.audit_object(
            {
                "prompt": state["prompt"],
                "evidence": state["evidence"],
                "prediction_metadata": dict(state["prediction_metadata"]),
            },
            location="resumed_task_state",
        )
        self._persisted_timing_events(state)

    def _append_state(self, path: Path, value: Mapping[str, Any]) -> None:
        line = json.dumps(dict(value), ensure_ascii=False, sort_keys=True, default=str)
        with self._state_lock:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    def _finalized_method_record(
        self,
        spec: MethodSpec,
        *,
        run_id: str,
        display_name: str,
        config_tag: str,
        relative_dir: Path,
        method_dir: Path,
    ) -> dict[str, Any] | None:
        commit_path = method_dir / "method_manifest.json"
        if not commit_path.exists():
            return None
        required = {
            "metrics": method_dir / "metrics.json",
            "timings": method_dir / "timings.json",
            "predictions": method_dir / "predictions.json",
            "failures": method_dir / "failures.json",
            "task_state": method_dir / "task_records.jsonl",
            "request_ledger": method_dir / "requests.jsonl",
        }
        missing = [name for name, path in required.items() if not path.is_file()]
        if missing:
            raise ValueError(f"partially finalized method artifacts: {missing}")
        for path in required.values():
            sidecar = path.with_suffix(path.suffix + ".provenance.json")
            if not sidecar.is_file():
                raise ValueError(f"method artifact has no provenance: {path}")
            provenance = json.loads(sidecar.read_text(encoding="utf-8"))
            if provenance.get("sha256") != sha256_file(path):
                raise ValueError(f"method artifact checksum mismatch: {path}")
        commit_sidecar = commit_path.with_suffix(commit_path.suffix + ".provenance.json")
        if not commit_sidecar.is_file():
            raise ValueError(f"method commit manifest has no provenance: {commit_path}")
        commit_provenance = json.loads(commit_sidecar.read_text(encoding="utf-8"))
        if commit_provenance.get("sha256") != sha256_file(commit_path):
            raise ValueError(f"method commit manifest checksum mismatch: {commit_path}")
        commit = json.loads(commit_path.read_text(encoding="utf-8"))
        expected_files = {
            name: {
                "path": path.name,
                "sha256": sha256_file(path),
            }
            for name, path in required.items()
        }
        if (
            not isinstance(commit, Mapping)
            or commit.get("schema_version") != "archgen.method-commit.v1"
            or commit.get("status") != "complete"
            or commit.get("run_id") != run_id
            or commit.get("method") != display_name
            or commit.get("config") != config_tag
            or commit.get("fidelity") != spec.fidelity
            or commit.get("safety_deviations") != list(method_safety_deviations(spec.name))
            or commit.get("files") != expected_files
        ):
            raise ValueError(f"method commit manifest is inconsistent: {commit_path}")
        metrics = json.loads(required["metrics"].read_text(encoding="utf-8"))
        failure_count = metrics.get("failures_scored_as_empty", 0)
        if not isinstance(failure_count, int) or isinstance(failure_count, bool) or failure_count < 0:
            raise ValueError(f"invalid failure count in finalized metrics: {required['metrics']}")
        return {
            "run_id": run_id,
            "language": self.config.dataset.language,
            "method": display_name,
            "config": config_tag,
            "fidelity": spec.fidelity,
            "safety_deviations": list(method_safety_deviations(spec.name)),
            "failure_count": failure_count,
            "parameters": {"lambda": self.config.coarse.lambda_, "K": self.config.coarse.budget},
            "artifacts": {
                "resolved_config": "resolved_config.json",
                "metrics": (relative_dir / "metrics.json").as_posix(),
                "timings": (relative_dir / "timings.json").as_posix(),
                "predictions": (relative_dir / "predictions.json").as_posix(),
                "failures": (relative_dir / "failures.json").as_posix(),
                "method_manifest": (relative_dir / "method_manifest.json").as_posix(),
            },
        }

    def _prepare_method_offline(
        self,
        spec: MethodSpec,
        selected: Sequence[DatasetRecord],
        targets: Mapping[str, frozenset[str]],
        run_root: Path,
        recorder: SpanRecorder,
        run_id: str,
    ) -> PreparedMethod:
        """Build Stage 4 method indexes/vectors under ``total_offline``."""

        display_name = METHOD_SLUG_TO_NAME[spec.name]
        config_tag = f"{_component(self.config.experiment_name)}-{self.config.fingerprint()[:12]}"
        relative_dir = Path(self.config.dataset.language) / _component(display_name) / config_tag
        method_dir = run_root / relative_dir
        method_dir.mkdir(parents=True, exist_ok=True)
        state_path = method_dir / "task_records.jsonl"
        with recorder.span(
            FINE_OFFLINE,
            metadata={
                "method": display_name,
                "repositories": len({record.task.repository for record in selected}),
                "index": "shared_file_shards_and_vectors",
                "target_shard_policy": "exclude_current_before_load",
            },
        ) as fine_span:
            finalized = self._finalized_method_record(
                spec,
                run_id=run_id,
                display_name=display_name,
                config_tag=config_tag,
                relative_dir=relative_dir,
                method_dir=method_dir,
            )
            if finalized is not None:
                fine_span.mark_cache_hit()
                return PreparedMethod(
                    display_name=display_name,
                    config_tag=config_tag,
                    relative_dir=relative_dir,
                    method_dir=method_dir,
                    state_path=state_path,
                    request_ledger=None,
                    generator=None,
                    architecture_embedder=None,
                    fine_embedder=None,
                    shard_caches={},
                    function_shard_caches={},
                    finalized_record=finalized,
                )

            request_ledger = RequestLedger(method_dir / "requests.jsonl")
            if self.runtime.no_api:
                generator: Any = MockCodeGenerator(self.config.dataset.language)
                architecture_embedder: Any = DeterministicEmbedder()
            else:
                generator = DeepSeekGenerator(
                    self.config.llm,
                    self.counter,
                    ledger=request_ledger,
                    cost_guard=self.cost_guard,
                    no_api=False,
                )
                embedding_config = self.config.embedding.model_copy(
                    update={"checkpoint": str(_resolve(self.project_root, self.config.embedding.checkpoint))}
                )
                architecture_embedder = UniXcoderEmbedder(embedding_config)
            fine_embedder = self._method_embedder(spec, method_dir, request_ledger)

            by_repository: dict[str, list[DatasetRecord]] = {}
            for record in selected:
                by_repository.setdefault(record.task.repository, []).append(record)
            shard_caches: dict[str, dict[tuple[str, int], Any]] = {}
            function_shard_caches: dict[str, dict[tuple[str, str], Any]] = {}
            indexed_methods = {
                "random_all",
                "reacc",
                "infercom",
                "hcp",
                "reacc_archgen",
                "infercom_archgen",
                "hcp_archgen",
            }
            function_methods = {"infercom", "hcp", "infercom_archgen", "hcp_archgen"}
            for repository, repository_records in sorted(by_repository.items()):
                root = self.repositories_root / repository
                if not root.is_dir():
                    continue
                base = self._base_repository(repository, targets)
                shared_shards: dict[tuple[str, int], Any] = {}
                shared_function_shards: dict[tuple[str, str], Any] = {}
                shard_caches[repository] = shared_shards
                function_shard_caches[repository] = shared_function_shards
                # One view loads every non-current file. A different overlay
                # fills a target-path shard only when that path is non-current.
                if spec.name in indexed_methods:
                    representative = repository_records[0]
                    view = TaskVisibleRepository(base, representative.task)
                    method = self._make_method(
                        spec,
                        generator,
                        fine_embedder,
                        dependency_graph=None,
                        dependency_source=None,
                        shared_shards=shared_shards,
                        shared_function_shards=shared_function_shards,
                    )
                    method.prepare_repository(view)
                    index = method.build_index(view)
                    index.chunks_for(excluded_paths=(representative.task.file_path,))

                    target_paths = sorted({record.task.file_path for record in repository_records})
                    for target_path in target_paths:
                        if (target_path, spec.chunk_tokens) in shared_shards:
                            continue
                        alternate = next(
                            (record for record in repository_records if record.task.file_path != target_path),
                            None,
                        )
                        if alternate is None:
                            continue
                        alternate_view = TaskVisibleRepository(base, alternate.task)
                        alternate_method = self._make_method(
                            spec,
                            generator,
                            fine_embedder,
                            dependency_graph=None,
                            dependency_source=None,
                            shared_shards=shared_shards,
                            shared_function_shards=shared_function_shards,
                        )
                        alternate_index = alternate_method.build_index(alternate_view)
                        alternate_index.chunks_for(
                            allowed_paths=(target_path,),
                            excluded_paths=(alternate.task.file_path,),
                        )
                if fine_embedder is not None:
                    if spec.name.startswith("reacc"):
                        corpus = [
                            chunk.normalized_content
                            for key in sorted(shared_shards)
                            for chunk in shared_shards[key]
                        ]
                        fine_embedder.embed(corpus)
                if spec.name in function_methods:
                    for task_record in repository_records:
                        task_view = TaskVisibleRepository(base, task_record.task)
                        guard = LeakageGuard.for_task(task_record.task, task_record.label)
                        adapters = _audited_baseline_adapters(
                            self._task_baseline_adapters(spec, task_record.task, base),
                            guard,
                        )
                        task_method = self._make_method(
                            spec,
                            generator,
                            fine_embedder,
                            dependency_graph=None,
                            dependency_source=None,
                            baseline_adapters=adapters,
                            shared_shards=shared_shards,
                            shared_function_shards=shared_function_shards,
                        )
                        task_method.prewarm_functions(
                            task_view,
                            language=task_record.task.language,
                            target_path=task_record.task.file_path,
                        )
                        if fine_embedder is None:
                            continue
                        records = [
                            function
                            for (language, path), functions in sorted(shared_function_shards.items())
                            if language == task_record.task.language and path != task_record.task.file_path
                            for function in functions
                        ]
                        if spec.name.startswith("infercom"):
                            documents = [usage for function in records for usage in function.usage_examples]
                            if adapters.infercom_summary is None:
                                documents.extend(function.body for function in records)
                            else:
                                summaries = [adapters.infercom_summary.function_summary(function) for function in records]
                                documents.extend(summaries)
                            fine_embedder.embed(documents)
                        elif spec.name.startswith("hcp"):
                            fine_embedder.embed([function.body for function in records])

            if fine_embedder is not None and hasattr(fine_embedder, "consume_diagnostics"):
                _apply_provider_diagnostics(
                    fine_span,
                    {"fine_embedding": fine_embedder.consume_diagnostics()},
                )

        return PreparedMethod(
            display_name=display_name,
            config_tag=config_tag,
            relative_dir=relative_dir,
            method_dir=method_dir,
            state_path=state_path,
            request_ledger=request_ledger,
            generator=generator,
            architecture_embedder=architecture_embedder,
            fine_embedder=fine_embedder,
            shard_caches=shard_caches,
            function_shard_caches=function_shard_caches,
        )

    @staticmethod
    def _serialize_task_timing(
        task_id: str,
        attempt: int,
        attempt_status: str,
        recorder: SpanRecorder,
    ) -> list[dict[str, Any]]:
        """Return collision-free task events suitable for the resume ledger."""

        if attempt < 1:
            raise ValueError("timing attempt must be positive")
        if attempt_status not in {"success", "failure"}:
            raise ValueError("timing attempt status must be success or failure")
        recorder.validate_measured_totals(require_online=True, require_offline=False)
        prefix = f"task-{fingerprint(task_id)[:12]}-attempt-{attempt:04d}"
        events: list[dict[str, Any]] = []
        for event in recorder.events:
            raw = event.as_dict()
            raw["span_id"] = f"{prefix}:{raw['span_id']}"
            if raw["parent_id"]:
                raw["parent_id"] = f"{prefix}:{raw['parent_id']}"
            metadata = dict(raw["metadata"])
            metadata["timing_attempt"] = attempt
            metadata["task_attempt_status"] = attempt_status
            raw["metadata"] = metadata
            events.append(raw)
        return events

    @staticmethod
    def _persisted_timing_events(state: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Validate and copy raw task timings loaded from resumable state."""

        task_id = str(state.get("task_id", ""))
        raw_events = state.get("timing_events")
        attempts = state.get("timing_attempts")
        if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 1:
            raise ValueError(f"task state has no valid timing attempt count: {task_id}")
        if not isinstance(raw_events, list) or not raw_events:
            raise ValueError(f"task state has no persisted timing events: {task_id}")

        events: list[dict[str, Any]] = []
        span_ids: set[str] = set()
        for raw_event in raw_events:
            if not isinstance(raw_event, Mapping):
                raise ValueError(f"task state contains a malformed timing event: {task_id}")
            event = dict(raw_event)
            span_id = str(event.get("span_id", ""))
            if not span_id or span_id in span_ids:
                raise ValueError(f"task state contains duplicate or empty timing span IDs: {task_id}")
            metadata = event.get("metadata")
            if not isinstance(metadata, Mapping) or str(metadata.get("task_id", "")) != task_id:
                raise ValueError(f"task timing metadata does not match its task state: {task_id}")
            span_ids.add(span_id)
            event["metadata"] = dict(metadata)
            events.append(event)

        if not any(event.get("name") == TOTAL_ONLINE for event in events):
            raise ValueError(f"task state has no independently measured total_online span: {task_id}")
        for event in events:
            parent_id = event.get("parent_id")
            if parent_id is not None and str(parent_id) not in span_ids:
                raise ValueError(f"task timing event references an unknown parent span: {task_id}")
        summarize_samples(events)
        return events

    @staticmethod
    def _combined_timing(
        offline: SpanRecorder,
        online_events: Sequence[Mapping[str, Any]],
        *,
        method: str,
    ) -> dict[str, Any]:
        events: list[dict[str, Any]] = []

        def append_event(raw_event: Mapping[str, Any], source: str) -> None:
            raw = dict(raw_event)
            raw["source_recorder"] = source
            raw["source_sequence"] = raw["sequence"]
            raw["sequence"] = len(events) + 1
            raw["span_id"] = f"{source}:{raw['span_id']}"
            if raw["parent_id"]:
                raw["parent_id"] = f"{source}:{raw['parent_id']}"
            events.append(raw)

        for event in offline.events:
            if event.name == FINE_OFFLINE and event.metadata.get("method") != method:
                raise ValueError("method timing recorder contains another method's fine-offline span")
            append_event(event.as_dict(), "method_offline")
        for online_event in online_events:
            append_event(online_event, "method")
        summarized_events = [
            event for event in events if bool(event.get("include_in_summary", True))
        ]
        return {
            "schema_version": "archgen.timing.v1",
            "clock": "time.perf_counter_ns",
            "events": events,
            "summary": summarize_samples(summarized_events),
        }

    def _run_method(
        self,
        spec: MethodSpec,
        selected: Sequence[DatasetRecord],
        targets: Mapping[str, frozenset[str]],
        bundles: Mapping[str, ArchitectureBundle],
        run_root: Path,
        store: ArtifactStore,
        offline_recorder: SpanRecorder,
        run_id: str,
        prepared: PreparedMethod,
    ) -> dict[str, Any]:
        """Commit one method transaction around the public five-stage services."""

        if prepared.finalized_record is not None:
            return dict(prepared.finalized_record)
        if prepared.request_ledger is None or prepared.generator is None or prepared.architecture_embedder is None:
            raise RuntimeError("method offline preparation did not produce online resources")

        display_name = prepared.display_name
        config_tag = prepared.config_tag
        relative_dir = prepared.relative_dir
        method_dir = prepared.method_dir
        state_path = prepared.state_path
        request_ledger = prepared.request_ledger
        generator = prepared.generator
        architecture_embedder = prepared.architecture_embedder
        fine_embedder = prepared.fine_embedder
        shard_caches = prepared.shard_caches
        function_shard_caches = prepared.function_shard_caches
        states = self._read_states(state_path)
        records_by_id = {record.task.task_id: record for record in selected}
        unknown_states = sorted(set(states) - records_by_id.keys())
        if unknown_states:
            raise ValueError("task state contains tasks outside the resolved selection")
        for task_id, state in states.items():
            record = records_by_id[task_id]
            root = self.repositories_root / record.task.repository
            base = self._base_repository(record.task.repository, targets) if root.is_dir() else None
            self._validate_persisted_state(state, record, spec, base)
        prior_states = dict(states)
        state_sidecar = state_path.with_suffix(state_path.suffix + ".provenance.json")
        state_is_sealed = state_sidecar.is_file()
        if state_is_sealed:
            state_provenance = json.loads(state_sidecar.read_text(encoding="utf-8"))
            if state_provenance.get("sha256") != sha256_file(state_path):
                raise ValueError("sealed task state checksum does not match")
            if set(states) != records_by_id.keys():
                raise ValueError("sealed task state does not cover the resolved selection")
            pending: list[DatasetRecord] = []
        else:
            pending = [
                record
                for record in selected
                if states.get(record.task.task_id, {}).get("status") != "success"
            ]

        def execute(record: DatasetRecord) -> dict[str, Any]:
            prior_state = prior_states.get(record.task.task_id)
            prior_events = self._persisted_timing_events(prior_state) if prior_state is not None else []
            prior_attempts = int(prior_state["timing_attempts"]) if prior_state is not None else 0
            timing_attempt = prior_attempts + 1
            recorder = SpanRecorder(strict_names=True)
            root = self.repositories_root / record.task.repository
            if not root.is_dir():
                base = None
                with recorder.span(
                    TOTAL_ONLINE,
                    metadata={
                        "task_id": record.task.task_id,
                        "method": display_name,
                        "repetition": 0,
                        "failure_type": "RepositoryUnavailable",
                    },
                ):
                    metrics = evaluate_completion(
                        "", record.label.groundtruth, record.task.language, prefix=record.task.prefix
                    )
                state: dict[str, Any] = {
                    "task_id": record.task.task_id,
                    "status": "failure",
                    "prediction": "",
                    "prompt": "",
                    "evidence": [],
                    "prediction_metadata": {},
                    "metrics": metrics,
                    "failure": {"error_type": "RepositoryUnavailable"},
                }
            else:
                base = self._base_repository(record.task.repository, targets)
                state = self._run_task(
                    record,
                    spec,
                    base,
                    bundles.get(record.task.repository),
                    generator,
                    fine_embedder,
                    architecture_embedder,
                    recorder,
                    shard_caches[record.task.repository],
                    function_shard_caches[record.task.repository],
                )
            state["execution_fingerprint"] = self._task_execution_fingerprint(record, spec, base)
            state["timing_attempts"] = timing_attempt
            state["timing_events"] = [
                *prior_events,
                *self._serialize_task_timing(
                    record.task.task_id,
                    timing_attempt,
                    str(state["status"]),
                    recorder,
                ),
            ]
            self._persisted_timing_events(state)
            return state

        if self.runtime.workers == 1:
            for record in pending:
                state = execute(record)
                self._append_state(state_path, state)
                states[state["task_id"]] = state
                if self.runtime.fail_fast and state["status"] == "failure":
                    raise RuntimeError(f"task failed: {state['task_id']}")
        else:
            with ThreadPoolExecutor(max_workers=self.runtime.workers) as executor:
                futures = {executor.submit(execute, record): record.task.task_id for record in pending}
                for future in as_completed(futures):
                    state = future.result()
                    self._append_state(state_path, state)
                    states[state["task_id"]] = state
                    if self.runtime.fail_fast and state["status"] == "failure":
                        raise RuntimeError(f"task failed: {state['task_id']}")

        ordered_states = [states[record.task.task_id] for record in selected]
        online_events: list[dict[str, Any]] = []
        for state in ordered_states:
            final_attempt = int(state["timing_attempts"])
            for persisted in self._persisted_timing_events(state):
                event = dict(persisted)
                metadata = event.get("metadata", {})
                attempt = int(metadata.get("timing_attempt", 0)) if isinstance(metadata, Mapping) else 0
                attempt_status = (
                    str(metadata.get("task_attempt_status", ""))
                    if isinstance(metadata, Mapping)
                    else ""
                )
                event["include_in_summary"] = (
                    attempt_status == "success"
                    or not attempt_status
                    and attempt == final_attempt
                    or state["status"] == "failure"
                    and attempt == final_attempt
                )
                online_events.append(event)
        references = {record.task.task_id: record for record in selected}
        aggregate = evaluate_batch(
            [
                {
                    "task_id": state["task_id"],
                    "prediction": state["prediction"],
                    "reference": references[state["task_id"]].label.groundtruth,
                    "prefix": references[state["task_id"]].task.prefix,
                    "language": self.config.dataset.language,
                }
                for state in ordered_states
            ]
        )
        timing = self._combined_timing(offline_recorder, online_events, method=display_name)
        predictions = [
            {
                "task_id": state["task_id"],
                "prediction": state["prediction"],
                "status": state["status"],
                "prompt": state["prompt"],
                "evidence": state["evidence"],
                "metadata": state["prediction_metadata"],
            }
            for state in ordered_states
        ]
        failures = [
            {"task_id": state["task_id"], **state.get("failure", {})}
            for state in ordered_states
            if state["status"] == "failure"
        ]
        metrics_payload = {
            **aggregate,
            "method": display_name,
            "fidelity": spec.fidelity,
            "failure_count": len(failures),
            "failures_scored_as_empty": len(failures),
            "per_task": [{"task_id": state["task_id"], **state["metrics"]} for state in ordered_states],
        }
        store.write_json(relative_dir / "predictions.json", predictions)
        store.write_json(relative_dir / "metrics.json", metrics_payload)
        store.write_json(relative_dir / "failures.json", failures)
        if not state_path.exists():
            state_path.touch()
        if not request_ledger.path.exists():
            request_ledger.path.touch()
        for path, kind in ((state_path, "task_state"), (request_ledger.path, "request_ledger")):
            store.seal_existing(path.relative_to(run_root), extra_provenance={"kind": kind})
        timing_relative = relative_dir / "timings.json"
        if (run_root / timing_relative).is_file():
            # Raw wall-clock spans cannot be reproduced byte-for-byte after a
            # crash.  Because task/request ledgers are sealed first, a prior
            # timing file is an authoritative final observation.
            timing_sidecar = (run_root / timing_relative).with_suffix(".json.provenance.json")
            if timing_sidecar.is_file():
                store.validate_existing(timing_relative)
            else:
                store.seal_existing(timing_relative)
        else:
            store.write_json(timing_relative, timing)
        committed_files = {
            "metrics": method_dir / "metrics.json",
            "timings": method_dir / "timings.json",
            "predictions": method_dir / "predictions.json",
            "failures": method_dir / "failures.json",
            "task_state": state_path,
            "request_ledger": request_ledger.path,
        }
        store.write_json(
            relative_dir / "method_manifest.json",
            {
                "schema_version": "archgen.method-commit.v1",
                "status": "complete",
                "run_id": run_id,
                "method": display_name,
                "config": config_tag,
                "fidelity": spec.fidelity,
                "safety_deviations": list(method_safety_deviations(spec.name)),
                "failure_count": len(failures),
                "files": {
                    name: {"path": path.name, "sha256": sha256_file(path)}
                    for name, path in committed_files.items()
                },
            },
        )
        return {
            "run_id": run_id,
            "language": self.config.dataset.language,
            "method": display_name,
            "config": config_tag,
            "fidelity": spec.fidelity,
            "safety_deviations": list(method_safety_deviations(spec.name)),
            "failure_count": len(failures),
            "parameters": {"lambda": self.config.coarse.lambda_, "K": self.config.coarse.budget},
            "artifacts": {
                "resolved_config": "resolved_config.json",
                "metrics": (relative_dir / "metrics.json").as_posix(),
                "timings": (relative_dir / "timings.json").as_posix(),
                "predictions": (relative_dir / "predictions.json").as_posix(),
                "failures": (relative_dir / "failures.json").as_posix(),
                "method_manifest": (relative_dir / "method_manifest.json").as_posix(),
            },
        }
