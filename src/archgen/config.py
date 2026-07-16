"""Strict, composable YAML configuration for all experiment variants."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .types import ArchGenMode

MethodName = Literal[
    "zero_shot",
    "infile_only",
    "random_all",
    "reacc",
    "infercom",
    "hcp",
    "reacc_archgen",
    "infercom_archgen",
    "hcp_archgen",
]

_REACC_NAMES = frozenset({"reacc", "reacc_archgen"})
_INFERCOM_NAMES = frozenset({"infercom", "infercom_archgen"})
_HCP_NAMES = frozenset({"hcp", "hcp_archgen"})
_REACC_ARTIFACT_OPTIONS = frozenset(
    {
        "artifact_lock_manifest",
        "artifact_lock_manifest_sha256",
        "dense_artifact",
        "dense_artifact_sha256",
        "dense_backend_version",
        "dense_model_revision",
        "dense_model_checksum_sha256",
        "sparse_artifact",
        "sparse_artifact_sha256",
        "sparse_backend_version",
        "sparse_backend_config_sha256",
    }
)
_INFERCOM_ARTIFACT_OPTIONS = frozenset(
    {
        "artifact_lock_manifest",
        "artifact_lock_manifest_sha256",
        "draft_artifact",
        "draft_artifact_sha256",
        "draft_mode",
        "draft_provider_id",
        "summary_artifact",
        "summary_artifact_sha256",
        "summary_model_id",
        "summary_model_revision",
        "summary_model_checksum_sha256",
        "summary_backend_id",
        "summary_backend_version",
        "summary_backend_config_sha256",
    }
)
_HCP_OPTIONS = frozenset(
    {
        "top_p",
        "embedding_model",
        "embedding_api_key_env",
        "cost_per_million_tokens",
        "embedding_timeout_seconds",
        "embedding_max_retries",
        "embedding_retry_min_seconds",
        "embedding_retry_max_seconds",
    }
)
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
_ENV_NAME_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def _validate_artifact_path(option: str, value: Any) -> None:
    if type(value) is not str or not value:
        raise ValueError(f"{option} must be a non-empty string")
    placeholders = ("{repository}", "{task_id}")
    remainder = value
    for placeholder in placeholders:
        if value.count(placeholder) > 1:
            raise ValueError(f"{option} may contain {placeholder} at most once")
        remainder = remainder.replace(placeholder, "")
    if "{" in remainder or "}" in remainder:
        raise ValueError(f"{option} may only use repository and task_id placeholders")
    if "\\" in value or "\x00" in value or ":" in value or value.startswith("~"):
        raise ValueError(f"{option} must be a normalized POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or path.as_posix() != value or any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValueError(f"{option} must be a normalized repository-relative path")
    if path.suffix != ".json":
        raise ValueError(f"{option} must point to a JSON artifact")


def _validate_sha256(option: str, value: Any) -> None:
    if type(value) is not str or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{option} must be a lowercase 64-character SHA-256 digest")


def _validate_lock_manifest_path(value: Any) -> None:
    _validate_artifact_path("artifact_lock_manifest", value)
    if "{" in value or "}" in value:
        raise ValueError("artifact_lock_manifest cannot contain task placeholders")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetConfig(StrictModel):
    name: str = "crosscodeeval"
    language: Literal["python", "java"]
    task_file: str
    repositories_root: str = "data/repositories"
    expected_tasks: int
    source_revision: str = "crosscodeeval-local-snapshot"


class DeepSeekConfig(StrictModel):
    provider: Literal["deepseek"] = "deepseek"
    base_url: str = "https://api.deepseek.com"
    model_id: Literal["deepseek-v4-pro"] = "deepseek-v4-pro"
    api_key_env: str = "DEEPSEEK_API_KEY"
    thinking: Literal["disabled"] = "disabled"
    temperature: float = 0.0
    top_p: float = 1.0
    candidates: Literal[1] = 1
    max_input_tokens: Literal[8192] = 8192
    max_output_tokens: Literal[32] = 32
    timeout_seconds: float = 60.0
    max_retries: int = 4
    retry_min_seconds: float = 1.0
    retry_max_seconds: float = 20.0
    input_cost_per_million_cache_hit: float = 0.003625
    input_cost_per_million_cache_miss: float = 0.435
    output_cost_per_million: float = 0.87

    @field_validator("base_url")
    @classmethod
    def official_endpoint(cls, value: str) -> str:
        if value.rstrip("/") != "https://api.deepseek.com":
            raise ValueError("main experiment requires the official DeepSeek endpoint")
        return value.rstrip("/")

    @field_validator(
        "input_cost_per_million_cache_hit",
        "input_cost_per_million_cache_miss",
        "output_cost_per_million",
    )
    @classmethod
    def positive_finite_price(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("model prices must be finite and positive")
        return value

    @field_validator("temperature", "top_p", "timeout_seconds", "retry_min_seconds", "retry_max_seconds")
    @classmethod
    def finite_numeric_control(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("model numeric controls must be finite")
        return value

    @model_validator(mode="after")
    def locked_generation_controls(self) -> DeepSeekConfig:
        if self.temperature != 0.0 or self.top_p != 1.0:
            raise ValueError("main experiment requires temperature=0 and top_p=1")
        if self.timeout_seconds <= 0 or self.retry_min_seconds <= 0 or self.retry_max_seconds <= 0:
            raise ValueError("timeouts and retry delays must be positive")
        if self.retry_max_seconds < self.retry_min_seconds:
            raise ValueError("retry_max_seconds cannot be smaller than retry_min_seconds")
        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        return self


class TokenizerConfig(StrictModel):
    model_id: Literal["deepseek-ai/DeepSeek-V4-Pro"] = "deepseek-ai/DeepSeek-V4-Pro"
    revision: Literal["b5968e9190ef611bbf34a7229255be88a0e937c1"] = "b5968e9190ef611bbf34a7229255be88a0e937c1"
    local_files_only: Literal[True] = True
    snapshot_sha256: str | None = None

    @field_validator("snapshot_sha256")
    @classmethod
    def valid_snapshot_digest(cls, value: str | None) -> str | None:
        if value is not None:
            _validate_sha256("tokenizer.snapshot_sha256", value)
        return value


class EmbeddingConfig(StrictModel):
    model_id: Literal["microsoft/unixcoder-base"] = "microsoft/unixcoder-base"
    checkpoint: str = "utils/unixcoder"
    revision: str = "local-checkpoint"
    checkpoint_sha256: str | None = None
    checkpoint_tree_sha256: str | None = None
    pooling: Literal["cls"] = "cls"
    max_tokens: Literal[512] = 512
    normalize: Literal[True] = True
    dtype: Literal["float32"] = "float32"
    batch_size: int = 32
    device: str = "auto"

    @field_validator("batch_size")
    @classmethod
    def positive_batch_size(cls, value: int) -> int:
        if value < 1:
            raise ValueError("embedding batch_size must be at least one")
        return value

    @field_validator("checkpoint_sha256", "checkpoint_tree_sha256")
    @classmethod
    def valid_checkpoint_digest(cls, value: str | None) -> str | None:
        if value is not None:
            _validate_sha256("embedding.checkpoint_sha256", value)
        return value


class ReACCRetrieverConfig(StrictModel):
    model_id: Literal["microsoft/reacc-py-retriever"] = "microsoft/reacc-py-retriever"
    checkpoint: str = "utils/ReAcc/reacc-py-retriever"
    revision: Literal["de6f2dd28daea74432154cb14d78859e4bda6198"] = (
        "de6f2dd28daea74432154cb14d78859e4bda6198"
    )
    weight_sha256: str | None = None
    checkpoint_tree_sha256: str | None = None

    @field_validator("weight_sha256", "checkpoint_tree_sha256")
    @classmethod
    def valid_retriever_digest(cls, value: str | None) -> str | None:
        if value is not None:
            _validate_sha256("reacc_retriever checksum", value)
        return value


class StaticAnalysisConfig(StrictModel):
    frontend: Literal["enre"] = "enre"
    run_enre: bool = True
    python_command: list[str] = Field(default_factory=lambda: ["python", "-m", "enre"])
    java_jar: str = "utils/ENRE-java/enre_java.jar"
    python_source_tree_sha256: str | None = None
    java_jar_sha256: str | None = None
    relation_types: tuple[str, ...] = ("Import", "Inherit", "Implement", "Contain", "Define", "Use")
    relation_weights: dict[str, float] = Field(
        default_factory=lambda: {name: 1.0 for name in ("Import", "Inherit", "Implement", "Contain", "Define", "Use")}
    )

    @model_validator(mode="after")
    def validate_relation_protocol(self) -> StaticAnalysisConfig:
        if len(self.relation_types) != len(set(self.relation_types)):
            raise ValueError("relation_types cannot contain duplicates")
        if set(self.relation_weights) != set(self.relation_types):
            raise ValueError("relation_weights must exactly cover relation_types")
        if any(not math.isfinite(weight) or weight < 0 for weight in self.relation_weights.values()):
            raise ValueError("relation weights must be finite and non-negative")
        if not self.python_command or any(not str(part).strip() for part in self.python_command):
            raise ValueError("python ENRE command cannot be empty")
        return self

    @field_validator("python_source_tree_sha256", "java_jar_sha256")
    @classmethod
    def valid_frontend_digest(cls, value: str | None, info: Any) -> str | None:
        if value is not None:
            _validate_sha256(f"static_analysis.{info.field_name}", value)
        return value


class RecoveryConfig(StrictModel):
    directory_weight: float = 1 / 3
    relation_weight: float = 1 / 3
    semantic_weight: float = 1 / 3
    semantic_mode: Literal["threshold", "knn", "topk"] = "knn"
    semantic_k: int = 10
    semantic_cosine_threshold: float = 0.2
    community_algorithm: Literal["networkx_cnm_greedy_modularity"] = "networkx_cnm_greedy_modularity"
    resolution: float = 1.0
    random_seed: int = 42
    representative_paths: int = 5
    dependency_neighbors: int = 5
    summary_input_tokens: int = 4096

    @model_validator(mode="after")
    def weights_sum_to_one(self) -> RecoveryConfig:
        weights = (self.directory_weight, self.relation_weight, self.semantic_weight)
        if any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("fusion weights must be finite and non-negative")
        total = self.directory_weight + self.relation_weight + self.semantic_weight
        if abs(total - 1.0) > 1e-9:
            raise ValueError("fusion weights must sum to one")
        if self.semantic_k < 1:
            raise ValueError("semantic_k must be at least one")
        if not math.isfinite(self.semantic_cosine_threshold) or not -1.0 <= self.semantic_cosine_threshold <= 1.0:
            raise ValueError("semantic cosine threshold must be finite and in [-1, 1]")
        if not math.isfinite(self.resolution) or self.resolution <= 0:
            raise ValueError("community resolution must be finite and positive")
        if self.representative_paths < 0 or self.dependency_neighbors < 0:
            raise ValueError("representative and dependency limits cannot be negative")
        if self.summary_input_tokens < 1:
            raise ValueError("summary_input_tokens must be positive")
        return self


class CoarseRetrievalConfig(StrictModel):
    lambda_: float = Field(default=0.5, alias="lambda")
    budget: int | Literal["auto"] = "auto"
    alpha: float = 0.5
    b_min: int = 1
    b_max: int = 5
    rho: float = 0.5

    @field_validator("lambda_")
    @classmethod
    def lambda_range(cls, value: float) -> float:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("lambda must be in [0, 1]")
        return value

    @model_validator(mode="after")
    def validate_budget_protocol(self) -> CoarseRetrievalConfig:
        if isinstance(self.budget, int) and not 0 <= self.budget <= 5:
            raise ValueError("fixed coarse budget must be in [0, 5]")
        if self.b_min < 0 or self.b_max < self.b_min:
            raise ValueError("coarse budget bounds must satisfy 0 <= b_min <= b_max")
        if not math.isfinite(self.alpha) or not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be finite and in [0, 1]")
        if not math.isfinite(self.rho) or not 0.0 <= self.rho <= 1.0:
            raise ValueError("rho must be finite and in [0, 1]")
        return self


class ArchGenScopeReplayConfig(StrictModel):
    """Optional sealed scope used to bind upstream task-scoped retrieval."""

    artifact: str | None = None
    artifact_sha256: str | None = None
    mode: Literal["disabled", "sealed_replay", "live_verify"] = "disabled"
    provider_id: str = "deepseek-official"

    @model_validator(mode="after")
    def complete_replay_identity(self) -> ArchGenScopeReplayConfig:
        if self.mode == "disabled":
            if self.artifact is not None or self.artifact_sha256 is not None:
                raise ValueError("disabled ArchGen scope replay cannot name an artifact")
            return self
        if self.artifact is None or self.artifact_sha256 is None:
            raise ValueError("ArchGen scope replay requires artifact and artifact_sha256")
        _validate_artifact_path("archgen_scope_replay.artifact", self.artifact)
        if "{" in self.artifact or "}" in self.artifact:
            raise ValueError("ArchGen scope replay is one sealed collection")
        _validate_sha256("archgen_scope_replay.artifact_sha256", self.artifact_sha256)
        if not self.provider_id or self.provider_id.strip() != self.provider_id:
            raise ValueError("ArchGen scope replay provider_id must be non-empty canonical text")
        return self


class UpstreamProducerFamilyIdentityConfig(StrictModel):
    """Dependency identity shared by every receipt in one producer family."""

    dependency_id: str
    dependency_lock_sha256: str

    @model_validator(mode="after")
    def complete_family_identity(self) -> UpstreamProducerFamilyIdentityConfig:
        if (
            not self.dependency_id
            or self.dependency_id.strip() != self.dependency_id
            or any(ord(char) < 32 for char in self.dependency_id)
        ):
            raise ValueError("upstream producer dependency_id must be non-empty canonical text")
        _validate_sha256("upstream producer dependency lock sha256", self.dependency_lock_sha256)
        return self


class ReACCProducerReceiptsConfig(UpstreamProducerFamilyIdentityConfig):
    """Per-task producer/conversion receipts and their exact lock table."""

    producer_receipt: str
    conversion_receipt: str
    receipt_lock_manifest: str
    receipt_lock_manifest_sha256: str | None = None

    @model_validator(mode="after")
    def task_templates_are_exact(self) -> ReACCProducerReceiptsConfig:
        for label, template in (
            ("ReACC producer receipt", self.producer_receipt),
            ("ReACC conversion receipt", self.conversion_receipt),
        ):
            _validate_artifact_path(label, template)
            if template.count("{repository}") != 1 or template.count("{task_id}") != 1:
                raise ValueError(f"{label} requires repository and task_id exactly once")
        _validate_lock_manifest_path(self.receipt_lock_manifest)
        if self.receipt_lock_manifest_sha256 is not None:
            _validate_sha256("ReACC receipt lock manifest sha256", self.receipt_lock_manifest_sha256)
        return self


class InferComProducerReceiptConfig(UpstreamProducerFamilyIdentityConfig):
    """One full-dataset producer receipt plus its conversion manifest."""

    producer_receipt: str
    producer_receipt_sha256: str
    conversion_manifest: str
    conversion_manifest_sha256: str

    @model_validator(mode="after")
    def full_pack_artifacts_are_exact(self) -> InferComProducerReceiptConfig:
        for label, path in (
            ("InferCom producer receipt", self.producer_receipt),
            ("InferCom conversion manifest", self.conversion_manifest),
        ):
            _validate_artifact_path(label, path)
            if "{" in path or "}" in path:
                raise ValueError(f"{label} must be one full-input-pack artifact")
        _validate_sha256("InferCom producer receipt sha256", self.producer_receipt_sha256)
        _validate_sha256("InferCom conversion manifest sha256", self.conversion_manifest_sha256)
        return self


class UpstreamProducerReceiptsConfig(StrictModel):
    """Optional formal evidence for isolated ReACC and InferCom preparation."""

    reacc: ReACCProducerReceiptsConfig | None = None
    infercom: InferComProducerReceiptConfig | None = None


class MethodSpec(StrictModel):
    name: MethodName
    profile: str = "default"
    fidelity: str = "native"
    retrieval_top_k: int = 4
    context_tokens: int = 4096
    chunk_tokens: int = 300
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("options", mode="before")
    @classmethod
    def options_are_an_explicit_mapping(cls, value: Any) -> dict[str, Any]:
        if type(value) is not dict:
            raise ValueError("method options must be a mapping")
        if any(type(key) is not str for key in value):
            raise ValueError("method option names must be strings")
        return value

    @field_validator("retrieval_top_k", "context_tokens")
    @classmethod
    def non_negative_sizes(cls, value: int) -> int:
        if value < 0:
            raise ValueError("method size controls cannot be negative")
        return value

    @model_validator(mode="after")
    def locked_chunk_size(self) -> MethodSpec:
        if self.chunk_tokens != 300:
            raise ValueError("paper methods require 300-whitespace-token chunks")
        if self.context_tokens <= 0:
            raise ValueError("context_tokens must be positive")
        return self

    @field_validator("chunk_tokens")
    @classmethod
    def positive_chunk_size(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("chunk_tokens must be positive")
        return value

    @model_validator(mode="after")
    def method_options_match_protocol(self) -> MethodSpec:
        if self.name in _REACC_NAMES:
            allowed = (
                _REACC_ARTIFACT_OPTIONS
                if self.profile == "official_python" and self.fidelity == "upstream"
                else frozenset()
            )
        elif self.name in _INFERCOM_NAMES:
            allowed = (
                _INFERCOM_ARTIFACT_OPTIONS
                if self.profile == "draft_uer_fsr_api" and self.fidelity == "upstream"
                else frozenset()
            )
        elif self.name in _HCP_NAMES:
            allowed = _HCP_OPTIONS
        else:
            allowed = frozenset()
        unknown = sorted(set(self.options) - allowed)
        if unknown:
            raise ValueError(f"unsupported options for {self.name}/{self.profile}: {', '.join(unknown)}")
        for option in ("dense_artifact", "sparse_artifact", "summary_artifact", "draft_artifact"):
            if option in self.options:
                _validate_artifact_path(option, self.options[option])
        if "draft_artifact" in self.options and "{" in str(self.options["draft_artifact"]):
            raise ValueError("draft_artifact is one sealed replay collection and cannot contain task placeholders")
        if "artifact_lock_manifest" in self.options:
            _validate_lock_manifest_path(self.options["artifact_lock_manifest"])
        for option in (
            "artifact_lock_manifest_sha256",
            "dense_artifact_sha256",
            "dense_model_checksum_sha256",
            "draft_artifact_sha256",
            "sparse_artifact_sha256",
            "sparse_backend_config_sha256",
            "summary_artifact_sha256",
            "summary_backend_config_sha256",
            "summary_model_checksum_sha256",
        ):
            if option in self.options:
                _validate_sha256(option, self.options[option])
                if option in {
                    "artifact_lock_manifest_sha256",
                    "dense_artifact_sha256",
                    "draft_artifact_sha256",
                    "sparse_artifact_sha256",
                    "summary_artifact_sha256",
                }:
                    artifact_option = option.removesuffix("_sha256")
                    if artifact_option not in self.options:
                        raise ValueError(f"{option} requires {artifact_option}")
                    if option != "artifact_lock_manifest_sha256" and "{" in str(self.options[artifact_option]):
                        raise ValueError(
                            f"{option} cannot pin a task-templated path; use artifact_lock_manifest entries"
                        )
        identity_options = {
            "dense_backend_version",
            "dense_model_revision",
            "draft_provider_id",
            "sparse_backend_version",
            "summary_model_id",
            "summary_model_revision",
            "summary_backend_id",
            "summary_backend_version",
        }
        for option in identity_options.intersection(self.options):
            value = self.options[option]
            if type(value) is not str or not value or value.strip() != value or any(ord(char) < 32 for char in value):
                raise ValueError(f"{option} must be a non-empty canonical string")
        if "draft_mode" in self.options and self.options["draft_mode"] not in {
            "sealed_replay",
            "live_verify",
        }:
            raise ValueError("draft_mode must be 'sealed_replay' or 'live_verify'")
        required: frozenset[str] = frozenset()
        if self.name in _REACC_NAMES and self.profile == "official_python" and self.fidelity == "upstream":
            required = frozenset({"artifact_lock_manifest", "dense_artifact", "sparse_artifact"})
        elif self.name in _INFERCOM_NAMES and self.profile == "draft_uer_fsr_api" and self.fidelity == "upstream":
            required = frozenset(
                {
                    "artifact_lock_manifest",
                    "draft_artifact",
                    "draft_mode",
                    "draft_provider_id",
                    "summary_artifact",
                }
            )
        missing = sorted(required - self.options.keys())
        if missing:
            raise ValueError(f"formal {self.name} profile requires options: {', '.join(missing)}")

        if self.name in _HCP_NAMES and "top_p" in self.options:
            raw_top_p = self.options["top_p"]
            if isinstance(raw_top_p, bool) or not isinstance(raw_top_p, (int, float)):
                raise ValueError("HCP top_p must be a number")
            top_p = float(raw_top_p)
            if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
                raise ValueError("HCP top_p must be in (0, 1]")
        if self.name in _HCP_NAMES:
            for option in ("embedding_model", "embedding_api_key_env"):
                if option in self.options and (
                    type(self.options[option]) is not str
                    or not self.options[option]
                    or self.options[option].strip() != self.options[option]
                ):
                    raise ValueError(f"HCP {option} must be a non-empty trimmed string")
            if (
                "embedding_api_key_env" in self.options
                and _ENV_NAME_PATTERN.fullmatch(self.options["embedding_api_key_env"]) is None
            ):
                raise ValueError("HCP embedding_api_key_env must be a valid environment variable name")
            if "cost_per_million_tokens" in self.options:
                raw_price = self.options["cost_per_million_tokens"]
                if isinstance(raw_price, bool) or not isinstance(raw_price, (int, float)):
                    raise ValueError("HCP embedding price must be a number")
                price = float(raw_price)
                if not math.isfinite(price) or price <= 0:
                    raise ValueError("HCP upstream embedding price must be finite and positive")
            timeout = float(self.options.get("embedding_timeout_seconds", 60.0))
            retry_min = float(self.options.get("embedding_retry_min_seconds", 1.0))
            retry_max = float(self.options.get("embedding_retry_max_seconds", 20.0))
            retries = self.options.get("embedding_max_retries", 4)
            if (
                not math.isfinite(timeout)
                or timeout <= 0
                or not math.isfinite(retry_min)
                or retry_min <= 0
                or not math.isfinite(retry_max)
                or retry_max < retry_min
                or isinstance(retries, bool)
                or not isinstance(retries, int)
                or retries < 0
            ):
                raise ValueError("HCP embedding timeout/retry controls are invalid")
        if self.name in _HCP_NAMES and self.profile == "upstream":
            model = self.options.get("embedding_model", "text-embedding-ada-002")
            if model != "text-embedding-ada-002":
                raise ValueError("HCP upstream requires text-embedding-ada-002")
            credential_env = self.options.get("embedding_api_key_env", "HCP_EMBEDDING_API_KEY")
            if not credential_env or credential_env == "DEEPSEEK_API_KEY":
                raise ValueError("HCP upstream requires a distinct non-empty embedding credential environment")
        return self


class RuntimeConfig(StrictModel):
    seed: int = 42
    workers: int = 1
    output_dir: str = "runs"
    no_api: bool = False
    dry_run: bool = False
    max_cost_usd: float = 0.0
    warmup_runs: int = 0
    repetitions: int = 1
    fail_fast: bool = False

    @field_validator("workers", "repetitions")
    @classmethod
    def positive_counts(cls, value: int) -> int:
        if value < 1:
            raise ValueError("workers and repetitions must be at least one")
        return value

    @field_validator("warmup_runs")
    @classmethod
    def non_negative_warmups(cls, value: int) -> int:
        if value < 0:
            raise ValueError("warmup_runs cannot be negative")
        return value

    @field_validator("max_cost_usd")
    @classmethod
    def finite_cost_limit(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0:
            raise ValueError("max_cost_usd must be finite and non-negative")
        return value


class ExperimentConfig(StrictModel):
    experiment_name: str = "archgen"
    dataset: DatasetConfig
    llm: DeepSeekConfig = Field(default_factory=DeepSeekConfig)
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    reacc_retriever: ReACCRetrieverConfig = Field(default_factory=ReACCRetrieverConfig)
    static_analysis: StaticAnalysisConfig = Field(default_factory=StaticAnalysisConfig)
    recovery: RecoveryConfig = Field(default_factory=RecoveryConfig)
    coarse: CoarseRetrievalConfig = Field(default_factory=CoarseRetrievalConfig)
    archgen_scope_replay: ArchGenScopeReplayConfig = Field(default_factory=ArchGenScopeReplayConfig)
    upstream_producer_receipts: UpstreamProducerReceiptsConfig = Field(
        default_factory=UpstreamProducerReceiptsConfig
    )
    archgen_mode: ArchGenMode = ArchGenMode.SCOPE_ONLY
    methods: tuple[MethodSpec, ...]
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    tool_version: str = "archgen-v1"

    @model_validator(mode="after")
    def unique_methods(self) -> ExperimentConfig:
        names = [method.name for method in self.methods]
        if len(names) != len(set(names)):
            raise ValueError("method names must be unique")
        canonical = (
            "zero_shot",
            "infile_only",
            "random_all",
            "reacc",
            "infercom",
            "hcp",
            "reacc_archgen",
            "infercom_archgen",
            "hcp_archgen",
        )
        order = {name: index for index, name in enumerate(canonical)}
        if [order[name] for name in names] != sorted(order[name] for name in names):
            raise ValueError("methods must follow the locked paper order")

        by_name = {method.name: method for method in self.methods}
        native_profiles: dict[MethodName, str] = {
            "zero_shot": "task_original_prefix",
            "infile_only": "prefix_only",
            "random_all": "deterministic_without_replacement",
        }
        for name, profile in native_profiles.items():
            method = by_name.get(name)
            if method is not None and (method.profile != profile or method.fidelity != "native"):
                raise ValueError(f"{name} must use profile={profile!r} and fidelity='native'")

        for method in self.methods:
            if method.name in native_profiles:
                continue
            adapted = method.profile in {"adapted", "unixcoder_smoke"}
            expected = "adapted" if adapted else "upstream" if self.dataset.language == "python" else "faithful_port"
            if method.fidelity != expected:
                raise ValueError(
                    f"{method.name} profile {method.profile!r} requires fidelity={expected!r} "
                    f"for {self.dataset.language}"
                )

        comparison_pairs: tuple[tuple[MethodName, MethodName], ...] = (
            ("reacc", "reacc_archgen"),
            ("infercom", "infercom_archgen"),
            ("hcp", "hcp_archgen"),
        )
        for baseline, augmented in comparison_pairs:
            left = by_name.get(baseline)
            right = by_name.get(augmented)
            if left is None or right is None:
                continue
            comparable_fields = ("profile", "fidelity", "retrieval_top_k", "context_tokens", "chunk_tokens", "options")
            if any(getattr(left, field) != getattr(right, field) for field in comparable_fields):
                raise ValueError(f"{augmented} must share all retrieval and budget controls with {baseline}")
        return self

    def fingerprint(self) -> str:
        raw = json.dumps(self.model_dump(mode="json", by_alias=True), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()


def _merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    merged = dict(left)
    for key, value in right.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_mapping(path: Path, seen: set[Path]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in seen:
        raise ValueError(f"cyclic config include: {path}")
    seen.add(resolved)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"config must be a mapping: {path}")
    includes = raw.pop("include", [])
    if isinstance(includes, str):
        includes = [includes]
    merged: dict[str, Any] = {}
    for include in includes:
        merged = _merge(merged, _load_mapping(path.parent / str(include), seen))
    seen.remove(resolved)
    return _merge(merged, raw)


def load_config(path: str | Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(_load_mapping(Path(path), set()))
