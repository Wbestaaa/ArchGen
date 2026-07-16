"""DeepSeek and UniXcoder adapters with cost, retry, and cache controls."""

from __future__ import annotations

import hashlib
import math
import os
import random
import re
import threading
import time
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from .artifacts import RequestLedger, fingerprint
from .config import DeepSeekConfig, EmbeddingConfig, TokenizerConfig


class ApiDisabledError(RuntimeError):
    pass


class CostLimitExceeded(RuntimeError):
    pass


class ResponseValidationError(RuntimeError):
    pass


class AmbiguousRequestError(RuntimeError):
    pass


class CostGuard:
    def __init__(self, maximum_usd: float) -> None:
        if not math.isfinite(maximum_usd) or maximum_usd < 0:
            raise ValueError("maximum cost must be finite and non-negative")
        self.maximum_usd = maximum_usd
        self.committed_usd = 0.0
        self._lock = threading.Lock()

    def reserve(self, estimate_usd: float) -> None:
        with self._lock:
            if not math.isfinite(estimate_usd) or estimate_usd < 0:
                raise ValueError("cost estimate must be finite and non-negative")
            if self.maximum_usd <= 0 or self.committed_usd + estimate_usd > self.maximum_usd + 1e-12:
                raise CostLimitExceeded(
                    f"request would exceed hard cost limit (${self.committed_usd + estimate_usd:.6f} > ${self.maximum_usd:.6f})"
                )
            self.committed_usd += estimate_usd

    def reconcile(self, reserved_usd: float, actual_usd: float) -> None:
        with self._lock:
            if not math.isfinite(reserved_usd) or reserved_usd < 0:
                raise ValueError("reserved cost must be finite and non-negative")
            if not math.isfinite(actual_usd) or actual_usd < 0:
                raise ValueError("actual cost must be finite and non-negative")
            reconciled = self.committed_usd + actual_usd - reserved_usd
            self.committed_usd = reconciled
            if reconciled > self.maximum_usd + 1e-12:
                raise CostLimitExceeded(
                    f"actual request cost exceeded hard limit (${reconciled:.6f} > ${self.maximum_usd:.6f})"
                )

    def restore(self, committed_usd: float) -> None:
        """Restore conservative spend before a resumed run makes requests."""

        with self._lock:
            if not math.isfinite(committed_usd) or committed_usd < 0:
                raise ValueError("restored cost must be finite and non-negative")
            if committed_usd > self.maximum_usd + 1e-12:
                raise CostLimitExceeded(
                    f"restored spend exceeds hard cost limit (${committed_usd:.6f} > ${self.maximum_usd:.6f})"
                )
            self.committed_usd = committed_usd


class DeepSeekTokenCounter:
    def __init__(self, config: TokenizerConfig) -> None:
        self.config = config
        self._tokenizer: Any | None = None
        self.approximate = False
        self._lock = threading.RLock()

    def _load(self) -> Any | None:
        with self._lock:
            if self._tokenizer is False:
                return None
            if self._tokenizer is not None:
                return self._tokenizer
            try:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.config.model_id,
                    revision=self.config.revision,
                    local_files_only=self.config.local_files_only,
                    trust_remote_code=False,
                )
            except (ImportError, OSError, ValueError):
                self.approximate = True
                self._tokenizer = False
            return self._tokenizer or None

    def count(self, text: str) -> int:
        tokenizer = self._load()
        if tokenizer is not None:
            return len(tokenizer.encode(text, add_special_tokens=False))
        # Conservative offline fallback for dry-run and mock smoke tests.
        return max(1, math.ceil(len(text.encode("utf-8")) / 3)) if text else 0

    def count_chat_prompt(self, text: str) -> int:
        """Count the provider-visible single-user chat including framing."""

        tokenizer = self._load()
        chat_template = None if tokenizer is None else getattr(tokenizer, "chat_template", None)
        if tokenizer is not None and chat_template:
            try:
                encoded = tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
            except (TypeError, ValueError):
                # Some pinned provider tokenizers publish a callable template
                # surface but no usable default template.  The exact tokenizer
                # still counts the message body; reserve a conservative fixed
                # allowance for the single-user chat framing below.
                pass
            else:
                return len(encoded)
        # DeepSeek-V4-Pro's pinned snapshot has no chat_template.  Sixteen
        # tokens conservatively cover the single user/assistant framing while
        # keeping the message body on the exact reviewed tokenizer.
        return self.count(text) + 16

    def local_snapshot_path(self) -> Path | None:
        """Resolve the exact local-only HF snapshot used by the tokenizer."""

        try:
            from huggingface_hub import snapshot_download

            return Path(
                snapshot_download(
                    repo_id=self.config.model_id,
                    revision=self.config.revision,
                    local_files_only=True,
                )
            ).resolve()
        except (ImportError, OSError, ValueError):
            return None


def estimate_deepseek_cost(
    config: DeepSeekConfig,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_hit: bool = False,
) -> float:
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("token counts cannot be negative")
    input_rate = config.input_cost_per_million_cache_hit if cache_hit else config.input_cost_per_million_cache_miss
    estimate = input_tokens * input_rate / 1_000_000 + output_tokens * config.output_cost_per_million / 1_000_000
    if not math.isfinite(estimate) or estimate < 0:
        raise ValueError("estimated DeepSeek cost must be finite and non-negative")
    return estimate


class MockCodeGenerator:
    model_id = "mock-code-generator-v1"

    def __init__(self, language: str = "python") -> None:
        self.language = language
        self.calls: list[dict[str, Any]] = []

    def generate(self, prompt: str, *, request_metadata: Mapping[str, Any] | None = None) -> str:
        self.calls.append({"prompt": prompt, "request_metadata": dict(request_metadata or {})})
        return "pass" if self.language == "python" else ";"


class DeepSeekGenerator:
    model_id: str

    def __init__(
        self,
        config: DeepSeekConfig,
        tokenizer: DeepSeekTokenCounter,
        *,
        ledger: RequestLedger,
        cost_guard: CostGuard,
        no_api: bool,
    ) -> None:
        self.config = config
        self.model_id = config.model_id
        self.tokenizer = tokenizer
        self.ledger = ledger
        self.cost_guard = cost_guard
        self.no_api = no_api
        self._client: Any | None = None
        self._diagnostics: ContextVar[dict[str, Any] | None] = ContextVar(
            f"deepseek_diagnostics_{id(self)}", default=None
        )

    def consume_diagnostics(self) -> dict[str, Any]:
        diagnostics = dict(self._diagnostics.get() or {})
        self._diagnostics.set(None)
        return diagnostics

    def _get_client(self) -> Any:
        if self.no_api:
            raise ApiDisabledError("real API calls are disabled")
        api_key = os.getenv(self.config.api_key_env)
        if not api_key:
            raise ApiDisabledError(f"missing environment variable {self.config.api_key_env}")
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=api_key,
                base_url=self.config.base_url,
                timeout=self.config.timeout_seconds,
                max_retries=0,
            )
        return self._client

    def generate(self, prompt: str, *, request_metadata: Mapping[str, Any] | None = None) -> str:
        input_tokens = self.tokenizer.count_chat_prompt(prompt)
        if input_tokens > self.config.max_input_tokens:
            raise ValueError(f"prompt exceeds {self.config.max_input_tokens}-token input budget")
        metadata = dict(request_metadata or {})
        request_fp = fingerprint(
            self.model_id,
            prompt,
            metadata,
            {
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "max_tokens": self.config.max_output_tokens,
                "thinking": self.config.thinking,
            },
        )
        cached = self.ledger.successful(request_fp)
        if cached is not None:
            if cached.get("model_id") != self.model_id or cached.get("observed_model_id") != self.model_id:
                raise ResponseValidationError("cached generation model identity is invalid")
            cached_response = cached.get("response")
            if not isinstance(cached_response, str):
                raise ResponseValidationError("cached generation response is invalid")
            self._diagnostics.set({"cache_hit": True, "network": False, "retry_count": 0})
            return cached_response
        if self.ledger.unresolved(request_fp):
            raise AmbiguousRequestError("a prior request has no terminal ledger record")
        if self.no_api:
            raise ApiDisabledError("cache miss while --no-api is active")
        maximum_attempt_cost = estimate_deepseek_cost(
            self.config,
            input_tokens=self.config.max_input_tokens,
            output_tokens=self.config.max_output_tokens,
        )
        started = time.perf_counter()
        for attempt in range(1, self.config.max_retries + 2):
            self.cost_guard.reserve(maximum_attempt_cost)
            self.ledger.append(
                {
                    "request_fingerprint": request_fp,
                    "status": "started",
                    "model_id": self.model_id,
                    "attempt": attempt,
                    "reserved_cost_usd": maximum_attempt_cost,
                    "metadata": metadata,
                }
            )
            network_started = time.perf_counter()
            try:
                response = self._get_client().chat.completions.create(
                    model=self.model_id,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    n=1,
                    max_tokens=self.config.max_output_tokens,
                    extra_body={"thinking": {"type": "disabled"}},
                )
            except Exception as exc:
                # Record class only: provider exception messages may echo headers.
                self.ledger.append(
                    {
                        "request_fingerprint": request_fp,
                        "status": "failure",
                        "model_id": self.model_id,
                        "attempt": attempt,
                        "error_type": type(exc).__name__,
                        "network_seconds": time.perf_counter() - network_started,
                        "metadata": metadata,
                    }
                )
                if attempt > self.config.max_retries:
                    self._diagnostics.set(
                        {"cache_hit": False, "network": True, "retry_count": attempt - 1}
                    )
                    raise
                ceiling = min(
                    self.config.retry_max_seconds,
                    self.config.retry_min_seconds * (2 ** (attempt - 1)),
                )
                time.sleep(random.uniform(self.config.retry_min_seconds, max(self.config.retry_min_seconds, ceiling)))
                continue

            network_seconds = time.perf_counter() - network_started
            try:
                observed_model_id = getattr(response, "model", None)
                if observed_model_id != self.model_id:
                    raise ResponseValidationError("generation provider returned a different model identity")
                if not isinstance(response.choices, list) or len(response.choices) != 1:
                    raise ResponseValidationError("generation provider returned the wrong candidate count")
                content = response.choices[0].message.content
                if not isinstance(content, str):
                    raise ResponseValidationError("generation provider returned invalid content")
                usage = getattr(response, "usage", None)
                actual_input = int(getattr(usage, "prompt_tokens", input_tokens) or input_tokens)
                actual_output = int(getattr(usage, "completion_tokens", self.tokenizer.count(content)) or 0)
                if (
                    actual_input < 0
                    or actual_output < 0
                    or actual_input > self.config.max_input_tokens
                    or actual_output > self.config.max_output_tokens
                ):
                    raise ResponseValidationError("generation provider returned invalid token usage")
                actual_cost = estimate_deepseek_cost(
                    self.config, input_tokens=actual_input, output_tokens=actual_output
                )
            except Exception as exc:
                validation_error = (
                    exc
                    if isinstance(exc, ResponseValidationError)
                    else ResponseValidationError("generation provider returned a malformed response")
                )
                self.ledger.append(
                    {
                        "request_fingerprint": request_fp,
                        "status": "failure",
                        "model_id": self.model_id,
                        "attempt": attempt,
                        "error_type": type(validation_error).__name__,
                        "network_seconds": network_seconds,
                        "metadata": metadata,
                    }
                )
                self._diagnostics.set(
                    {"cache_hit": False, "network": True, "retry_count": attempt - 1}
                )
                if validation_error is exc:
                    raise
                raise validation_error from exc

            # Provider I/O and validation succeeded. Persistence and accounting
            # deliberately sit outside the retry catch: if either fails,
            # repeating the call could duplicate a paid request.
            self.cost_guard.reconcile(maximum_attempt_cost, actual_cost)
            self.ledger.append(
                {
                    "request_fingerprint": request_fp,
                    "status": "success",
                    "model_id": self.model_id,
                    "observed_model_id": observed_model_id,
                    "attempt": attempt,
                    "attempts": attempt,
                    "input_tokens": actual_input,
                    "output_tokens": actual_output,
                    "estimated_cost_usd": actual_cost,
                    "network_seconds": network_seconds,
                    "wall_seconds": time.perf_counter() - started,
                    "response": content,
                    "metadata": metadata,
                }
            )
            self._diagnostics.set({"cache_hit": False, "network": True, "retry_count": attempt - 1})
            return content
        raise AssertionError("unreachable")


class DeterministicEmbedder:
    """Normalized, deterministic no-API embedder for tests and smoke runs."""

    model_id = "deterministic-hash-embedding-v1"

    def __init__(self, dimensions: int = 64) -> None:
        self.dimensions = dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        result: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for token in re.findall(r"[A-Za-z_]\w*", text.lower()):
                digest = hashlib.sha256(token.encode()).digest()
                index = int.from_bytes(digest[:4], "big") % self.dimensions
                vector[index] += -1.0 if digest[4] & 1 else 1.0
            norm = math.sqrt(sum(value * value for value in vector))
            if norm:
                vector = [value / norm for value in vector]
            result.append(vector)
        return result


class CachingTextEmbedder:
    """Thread-safe in-process cache around a corpus/query embedder.

    File-block vectors are populated during Fine Offline and then reused by
    retrieval.  Missing query vectors are encoded on demand.  Keeping this
    wrapper provider-agnostic also gives the optional HCP API profile the same
    deterministic batching and resume behaviour as local retrievers.
    """

    def __init__(self, delegate: Any, *, batch_size: int = 64) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.delegate = delegate
        self.model_id = str(delegate.model_id)
        self.batch_size = batch_size
        self._vectors: dict[str, tuple[float, ...]] = {}
        self._dimension: int | None = None
        self._lock = threading.RLock()
        self._diagnostics: ContextVar[dict[str, Any] | None] = ContextVar(
            f"embedding_cache_diagnostics_{id(self)}", default=None
        )

    def _store_diagnostics(self, current: Mapping[str, Any]) -> None:
        previous = dict(self._diagnostics.get() or {})
        value = dict(current)
        if previous:
            value = {
                "cache_hit": bool(previous.get("cache_hit", False))
                and bool(current.get("cache_hit", False)),
                "network": bool(previous.get("network", False))
                or bool(current.get("network", False)),
                "retry_count": int(previous.get("retry_count", 0))
                + int(current.get("retry_count", 0)),
                "requested_texts": int(previous.get("requested_texts", 0))
                + int(current.get("requested_texts", 0)),
                "missing_texts": int(previous.get("missing_texts", 0))
                + int(current.get("missing_texts", 0)),
                "delegate_calls": int(previous.get("delegate_calls", 0))
                + int(current.get("delegate_calls", 0)),
            }
        self._diagnostics.set(value)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        # Transformer modules and provider clients are not assumed to be
        # thread-safe.  One lock protects both the cache and delegated calls.
        with self._lock:
            missing = tuple(dict.fromkeys(text for text in texts if text not in self._vectors))
            observations: list[dict[str, Any]] = []
            for start in range(0, len(missing), self.batch_size):
                batch = missing[start : start + self.batch_size]
                try:
                    vectors = self.delegate.embed(batch)
                except Exception:
                    if hasattr(self.delegate, "consume_diagnostics"):
                        observations.append(dict(self.delegate.consume_diagnostics()))
                    self._store_diagnostics(
                        {
                            "cache_hit": False,
                            "network": any(bool(item.get("network", False)) for item in observations),
                            "retry_count": sum(int(item.get("retry_count", 0)) for item in observations),
                            "requested_texts": len(texts),
                            "missing_texts": len(missing),
                            "delegate_calls": len(observations),
                        }
                    )
                    raise
                if hasattr(self.delegate, "consume_diagnostics"):
                    observations.append(dict(self.delegate.consume_diagnostics()))
                try:
                    if len(vectors) != len(batch):
                        raise ResponseValidationError("embedder returned an unexpected vector count")
                    converted_batch: list[tuple[float, ...]] = []
                    dimension = self._dimension
                    for vector in vectors:
                        converted = tuple(float(value) for value in vector)
                        if not converted or any(not math.isfinite(value) for value in converted):
                            raise ResponseValidationError("embedder returned an empty or non-finite vector")
                        if dimension is None:
                            dimension = len(converted)
                        elif len(converted) != dimension:
                            raise ResponseValidationError("embedder returned inconsistent vector dimensions")
                        converted_batch.append(converted)
                    for text, converted in zip(batch, converted_batch, strict=True):
                        self._vectors[text] = converted
                    self._dimension = dimension
                except (TypeError, ValueError, OverflowError, ResponseValidationError):
                    self._store_diagnostics(
                        {
                            "cache_hit": False,
                            "network": any(bool(item.get("network", False)) for item in observations),
                            "retry_count": sum(int(item.get("retry_count", 0)) for item in observations),
                            "requested_texts": len(texts),
                            "missing_texts": len(missing),
                            "delegate_calls": len(observations),
                        }
                    )
                    raise
            self._store_diagnostics(
                {
                    "cache_hit": not missing
                    or bool(observations)
                    and all(bool(item.get("cache_hit", False)) for item in observations),
                    "network": any(bool(item.get("network", False)) for item in observations),
                    "retry_count": sum(int(item.get("retry_count", 0)) for item in observations),
                    "requested_texts": len(texts),
                    "missing_texts": len(missing),
                    "delegate_calls": len(observations),
                }
            )
            return [list(self._vectors[text]) for text in texts]

    def consume_diagnostics(self) -> dict[str, Any]:
        result = dict(self._diagnostics.get() or {})
        self._diagnostics.set(None)
        return result

    @property
    def cached_texts(self) -> int:
        return len(self._vectors)


class UniXcoderEmbedder:
    """Local UniXcoder adapter: CLS pooling, 512 tokens, FP32, L2 norm."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self.config = config
        self.model_id: str = config.model_id
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._device = "cpu"
        self._lock = threading.RLock()

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        checkpoint = Path(self.config.checkpoint)
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        if self.config.device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.config.device
        self._tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self._model = AutoModel.from_pretrained(checkpoint, local_files_only=True).to(self._device, dtype=torch.float32)
        self._model.eval()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        with self._lock:
            return self._embed_locked(texts)

    def _embed_locked(self, texts: Sequence[str]) -> list[list[float]]:
        import torch

        self._load()
        vectors: list[list[float]] = []
        assert self._model is not None and self._tokenizer is not None
        for start in range(0, len(texts), self.config.batch_size):
            encoded = self._tokenizer(
                list(texts[start : start + self.config.batch_size]),
                padding=True,
                truncation=True,
                max_length=self.config.max_tokens,
                return_tensors="pt",
            ).to(self._device)
            with torch.inference_mode():
                cls = self._model(**encoded).last_hidden_state[:, 0, :].to(dtype=torch.float32)
                cls = torch.nn.functional.normalize(cls, p=2, dim=1)
            vectors.extend(cls.cpu().tolist())
        return vectors

    def checkpoint_checksum(self) -> str:
        checkpoint = Path(self.config.checkpoint)
        candidates = [checkpoint / "model.safetensors", checkpoint / "pytorch_model.bin"]
        weight = next((path for path in candidates if path.is_file()), None)
        if weight is None:
            raise FileNotFoundError("UniXcoder weight file not found")
        digest = hashlib.sha256()
        with weight.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()


class InferComUniXcoderEmbedder(UniXcoderEmbedder):
    """InferCom's dedicated UniXcoder encoder profile.

    InferCom does not use the CLS profile locked for ArchGen module vectors.
    Its upstream code frames inputs with ``<encoder-only>``, mean-pools all
    non-padding token states, then performs float32 L2 normalization.
    """

    def __init__(self, config: EmbeddingConfig) -> None:
        super().__init__(config)
        self.model_id = f"{config.model_id}:infercom-encoder-only-masked-mean"

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        checkpoint = Path(self.config.checkpoint)
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        if self.config.device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.config.device
        self._tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model_config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
        model_config.is_decoder = True
        self._model = AutoModel.from_pretrained(
            checkpoint,
            config=model_config,
            local_files_only=True,
        ).to(self._device, dtype=torch.float32)
        self._model.eval()

    @staticmethod
    def _framed_token_ids(tokenizer: Any, text: str, max_tokens: int) -> list[int]:
        if max_tokens < 4:
            raise ValueError("InferCom UniXcoder max_tokens must be at least four")
        tokens = tokenizer.tokenize(text)[: max_tokens - 4]
        framed = [tokenizer.cls_token, "<encoder-only>", tokenizer.sep_token, *tokens, tokenizer.sep_token]
        token_ids = tokenizer.convert_tokens_to_ids(framed)
        if len(token_ids) > max_tokens or any(not isinstance(value, int) for value in token_ids):
            raise ResponseValidationError("InferCom UniXcoder tokenizer returned invalid framed IDs")
        return list(token_ids)

    def _embed_locked(self, texts: Sequence[str]) -> list[list[float]]:
        import torch

        self._load()
        assert self._model is not None and self._tokenizer is not None
        result: list[list[float]] = []
        for start in range(0, len(texts), self.config.batch_size):
            raw_batch = texts[start : start + self.config.batch_size]
            framed = [
                self._framed_token_ids(self._tokenizer, text, self.config.max_tokens)
                for text in raw_batch
            ]
            width = max((len(row) for row in framed), default=0)
            pad_id = int(self._tokenizer.pad_token_id)
            source_ids = torch.tensor(
                [row + [pad_id] * (width - len(row)) for row in framed],
                dtype=torch.long,
                device=self._device,
            )
            mask = source_ids.ne(pad_id)
            attention = mask.unsqueeze(1) * mask.unsqueeze(2)
            with torch.inference_mode():
                token_embeddings = self._model(source_ids, attention_mask=attention).last_hidden_state
                token_embeddings = token_embeddings.to(dtype=torch.float32)
                pooled = (token_embeddings * mask.unsqueeze(-1)).sum(1) / mask.sum(-1).clamp_min(1).unsqueeze(-1)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            result.extend(pooled.cpu().tolist())
        return result


class LocalTransformerCLSEmbedder:
    """Pinned local dense retriever adapter used by the ReACC upstream profile."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        model_id: str,
        max_tokens: int = 512,
        batch_size: int = 32,
        device: str = "auto",
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.device = device
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._resolved_device = "cpu"
        self._lock = threading.RLock()

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        if not self.checkpoint.is_dir():
            raise FileNotFoundError(self.checkpoint)
        self._resolved_device = (
            "cuda"
            if self.device == "auto" and torch.cuda.is_available()
            else "cpu"
            if self.device == "auto"
            else self.device
        )
        self._tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, local_files_only=True)
        self._model = AutoModel.from_pretrained(self.checkpoint, local_files_only=True).to(
            self._resolved_device, dtype=torch.float32
        )
        self._model.eval()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        with self._lock:
            return self._embed_locked(texts)

    def _embed_locked(self, texts: Sequence[str]) -> list[list[float]]:
        import torch

        self._load()
        assert self._model is not None and self._tokenizer is not None
        result: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = self._tokenizer(
                list(texts[start : start + self.batch_size]),
                return_tensors="pt",
                max_length=self.max_tokens,
                truncation=True,
                padding=True,
            ).to(self._resolved_device)
            with torch.inference_mode():
                vector = self._model(**batch).last_hidden_state[:, 0, :].to(dtype=torch.float32)
                vector = torch.nn.functional.normalize(vector, p=2, dim=1)
            result.extend(vector.cpu().tolist())
        return result


class OpenAITextEmbedder:
    """Optional HCP upstream embedding profile with an independent credential."""

    def __init__(
        self,
        *,
        model_id: str,
        api_key_env: str,
        ledger: RequestLedger,
        cost_guard: CostGuard,
        token_counter: DeepSeekTokenCounter,
        cost_per_million_tokens: float | None,
        no_api: bool,
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 60.0,
        max_retries: int = 4,
        retry_min_seconds: float = 1.0,
        retry_max_seconds: float = 20.0,
    ) -> None:
        self.model_id = model_id
        self.api_key_env = api_key_env
        self.ledger = ledger
        self.cost_guard = cost_guard
        self.token_counter = token_counter
        self.cost_per_million_tokens = cost_per_million_tokens
        if cost_per_million_tokens is not None and (
            not math.isfinite(cost_per_million_tokens) or cost_per_million_tokens <= 0
        ):
            raise ValueError("embedding price must be finite and positive")
        self.no_api = no_api
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_min_seconds = retry_min_seconds
        self.retry_max_seconds = retry_max_seconds
        if (
            not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
            or isinstance(max_retries, bool)
            or max_retries < 0
            or not math.isfinite(retry_min_seconds)
            or retry_min_seconds <= 0
            or not math.isfinite(retry_max_seconds)
            or retry_max_seconds < retry_min_seconds
        ):
            raise ValueError("embedding timeout/retry controls are invalid")
        self._client: Any | None = None
        self._diagnostics: ContextVar[dict[str, Any] | None] = ContextVar(
            f"openai_embedding_diagnostics_{id(self)}", default=None
        )

    def consume_diagnostics(self) -> dict[str, Any]:
        result = dict(self._diagnostics.get() or {})
        self._diagnostics.set(None)
        return result

    def _billing_tokens(self, texts: Sequence[str]) -> int:
        """Count ada embedding tokens with its own tokenizer, never DeepSeek's."""

        try:
            import tiktoken
        except ImportError as error:
            raise RuntimeError("HCP upstream billing requires tiktoken for text-embedding-ada-002") from error
        try:
            encoding = tiktoken.encoding_for_model(self.model_id)
        except KeyError as error:
            raise RuntimeError(f"no locked billing tokenizer is available for {self.model_id}") from error
        return sum(len(encoding.encode(text, disallowed_special=())) for text in texts)

    def _get_client(self) -> Any:
        if self.no_api:
            raise ApiDisabledError("HCP embedding API is disabled")
        key = os.getenv(self.api_key_env)
        if not key:
            raise ApiDisabledError(f"missing independent HCP credential {self.api_key_env}")
        if self.cost_per_million_tokens is None:
            raise CostLimitExceeded("HCP embedding price is unconfirmed; configure cost_per_million_tokens first")
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=key, base_url=self.base_url, timeout=self.timeout_seconds, max_retries=0)
        return self._client

    @staticmethod
    def _validated_vectors(value: Any, *, expected_count: int) -> list[list[float]]:
        if not isinstance(value, list) or len(value) != expected_count:
            raise ResponseValidationError("embedding provider returned the wrong vector count")
        vectors: list[list[float]] = []
        dimension: int | None = None
        for raw_vector in value:
            if not isinstance(raw_vector, (list, tuple)) or not raw_vector:
                raise ResponseValidationError("embedding provider returned an empty vector")
            vector = [float(component) for component in raw_vector]
            if any(not math.isfinite(component) for component in vector):
                raise ResponseValidationError("embedding provider returned a non-finite vector")
            if dimension is None:
                dimension = len(vector)
            elif len(vector) != dimension:
                raise ResponseValidationError("embedding provider returned inconsistent dimensions")
            vectors.append(vector)
        return vectors

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            self._diagnostics.set({"cache_hit": True, "network": False, "retry_count": 0})
            return []
        request_fp = fingerprint(self.model_id, tuple(texts))
        cached = self.ledger.successful(request_fp)
        if cached is not None:
            vectors = cached.get("vectors")
            if cached.get("observed_model_id") != self.model_id:
                raise ResponseValidationError("cached embedding model identity is invalid")
            self._diagnostics.set({"cache_hit": True, "network": False, "retry_count": 0})
            return self._validated_vectors(vectors, expected_count=len(texts))
        if self.ledger.unresolved(request_fp):
            raise AmbiguousRequestError("a prior embedding request has no terminal ledger record")
        if self.no_api:
            raise ApiDisabledError("HCP embedding cache miss while --no-api is active")
        tokens = self._billing_tokens(texts)
        if self.cost_per_million_tokens is None:
            raise CostLimitExceeded("HCP embedding price is unconfirmed")
        reserved = tokens * self.cost_per_million_tokens / 1_000_000
        started = time.perf_counter()
        for attempt in range(1, self.max_retries + 2):
            self.cost_guard.reserve(reserved)
            self.ledger.append(
                {
                    "request_fingerprint": request_fp,
                    "status": "started",
                    "model_id": self.model_id,
                    "attempt": attempt,
                    "reserved_cost_usd": reserved,
                }
            )
            network_started = time.perf_counter()
            try:
                response = self._get_client().embeddings.create(model=self.model_id, input=list(texts))
            except Exception as exc:
                self.ledger.append(
                    {
                        "request_fingerprint": request_fp,
                        "status": "failure",
                        "model_id": self.model_id,
                        "attempt": attempt,
                        "error_type": type(exc).__name__,
                        "network_seconds": time.perf_counter() - network_started,
                    }
                )
                if attempt > self.max_retries:
                    self._diagnostics.set(
                        {"cache_hit": False, "network": True, "retry_count": attempt - 1}
                    )
                    raise
                ceiling = min(
                    self.retry_max_seconds,
                    self.retry_min_seconds * (2 ** (attempt - 1)),
                )
                time.sleep(
                    random.uniform(
                        self.retry_min_seconds,
                        max(self.retry_min_seconds, ceiling),
                    )
                )
                continue

            network_seconds = time.perf_counter() - network_started
            try:
                observed_model_id = getattr(response, "model", None)
                if observed_model_id != self.model_id:
                    raise ResponseValidationError("embedding provider returned a different model identity")
                vectors = self._validated_vectors(
                    [item.embedding for item in response.data],
                    expected_count=len(texts),
                )
            except Exception as exc:
                validation_error = (
                    exc
                    if isinstance(exc, ResponseValidationError)
                    else ResponseValidationError("embedding provider returned a malformed response")
                )
                self.ledger.append(
                    {
                        "request_fingerprint": request_fp,
                        "status": "failure",
                        "model_id": self.model_id,
                        "attempt": attempt,
                        "error_type": type(validation_error).__name__,
                        "network_seconds": network_seconds,
                    }
                )
                self._diagnostics.set(
                    {"cache_hit": False, "network": True, "retry_count": attempt - 1}
                )
                if validation_error is exc:
                    raise
                raise validation_error from exc

            # Never retry after provider I/O succeeded: persistence/accounting
            # failures are ambiguous and a repeated request could be billed.
            self.cost_guard.reconcile(reserved, reserved)
            self.ledger.append(
                {
                    "request_fingerprint": request_fp,
                    "status": "success",
                    "model_id": self.model_id,
                    "observed_model_id": observed_model_id,
                    "attempt": attempt,
                    "attempts": attempt,
                    "input_tokens": tokens,
                    "estimated_cost_usd": reserved,
                    "network_seconds": network_seconds,
                    "wall_seconds": time.perf_counter() - started,
                    "vectors": vectors,
                }
            )
            self._diagnostics.set(
                {"cache_hit": False, "network": True, "retry_count": attempt - 1}
            )
            return vectors
        raise AssertionError("unreachable")
