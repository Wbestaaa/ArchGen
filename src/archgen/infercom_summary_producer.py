"""Offline strict-JSON producer for InferCom function and FSR summaries.

This adapted adapter is deliberately narrower than the pinned InferCom runtime.  It
never imports the checkout, opens pickle, selects a model, or contacts a model
hub/API.  The official checkout contributes only three checksum-pinned text
files.  Formal execution requires an explicitly selected, regular-file local
``safetensors`` model tree and a separately sealed identity manifest.

The module is intended to run inside the environment controlled by
``archgen.upstream_producer``::

    python -m archgen.infercom_summary_producer produce ...

``fixture`` is a deterministic hash backend for tests only.  It cannot consume
a full-dataset input pack.  The local Transformers profile is explicitly
``adapted`` and cannot be relabelled as upstream.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import importlib.metadata
import json
import os
import platform
import re
import stat
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn

INFERCOM_SOURCE_REVISION = "423e8c63ce16ca7122f27bc8a03659b4ccfa268d"
INFERCOM_SUMMARY_INPUT_PACK_SCHEMA = "archgen.infercom.summary-input-pack/v1"
INFERCOM_SUMMARY_RAW_RESULTS_SCHEMA = "archgen.infercom.summary-raw-results/v1"
INFERCOM_SUMMARY_PRODUCER_IDENTITY_SCHEMA = "archgen.infercom.summary-producer-identity/v1"
INFERCOM_SUMMARY_PRODUCER_ID = "archgen.infercom.summary-producer"
INFERCOM_SUMMARY_PRODUCER_VERSION = "archgen-infercom-summary-producer-v1"
INFERCOM_MODEL_TREE_ALGORITHM = "archgen.infercom.regular-safetensors-tree-sha256/v1"

INFERCOM_PYTHON_PROMPT_SHA256 = "7bc114cdbabb058e8c8a3af3f9107f191f696bc969d1ca45f033a9fb7eca2d50"
INFERCOM_PYTHON_PROMPT_TEMPLATE_SHA256 = "1f3540d8361664b52e3d5c3daa678bdab8ad569b18fbba62d14a5c0341020060"
INFERCOM_SUMMARY_IMPLEMENTATION_SHA256 = "a211de170f7c278dc5cfadca39e64ef4e4de74159a677012c02cf95a4729ef0b"
INFERCOM_QUERY_IMPLEMENTATION_SHA256 = "4bd47db4dea8e16a755c9866bcbddd788f84eae4a86b7870cdc5612dafd004cf"

ADAPTED_PROFILE = "adapted_local_transformers"
UPSTREAM_PROFILE = "upstream_author_checkpoint"
FIXTURE_PROFILE = "fixture"
ADAPTED_BACKEND_ID = "archgen.infercom.adapted-transformers-local"
FIXTURE_BACKEND_ID = "archgen.infercom.deterministic-fixture"
FIXTURE_BACKEND_VERSION = "1"
FIXTURE_MODEL_ID = "archgen/infercom-summary-fixture"
FIXTURE_MODEL_REVISION = "deterministic-v1"
FIXTURE_MODEL_CHECKSUM = hashlib.sha256(b"archgen-infercom-summary-fixture-model-v1").hexdigest()

_FIXTURE_CONFIGURATION: dict[str, Any] = {
    "adapter_version": INFERCOM_SUMMARY_PRODUCER_VERSION,
    "algorithm": "sha256-content-prefix",
    "response_prefix": "Summary: deterministic fixture",
}
FIXTURE_BACKEND_CONFIG_SHA256 = hashlib.sha256(
    json.dumps(
        _FIXTURE_CONFIGURATION,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
).hexdigest()

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_FUNCTION_ID_RE = re.compile(r"[0-9a-f]{20}\Z")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_PLACEHOLDER_RE = re.compile(r"(?:placeholder|unknown|unlocked|latest|main|local(?:-checkpoint)?)", re.IGNORECASE)
_MAX_JSON_BYTES = 512 * 1024 * 1024
_UNSAFE_MODEL_SUFFIXES = {".bin", ".joblib", ".pickle", ".pkl", ".pt", ".pth"}
_OFFLINE_ENVIRONMENT = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


class InferComSummaryProducerError(ValueError):
    """Raised when an offline producer input or identity is not exact."""


def canonical_json(value: Any, *, indent: int | None = None) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":") if indent is None else None,
        indent=indent,
        allow_nan=False,
    )


def canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return (canonical_json(value, indent=2) + "\n").encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_source_sha256() -> str:
    path = Path(__file__)
    if path.is_symlink() or not path.is_file():
        raise InferComSummaryProducerError("producer adapter source must be a regular file")
    return sha256_file(path)


def sha256_regular_model_tree(root: Path) -> str:
    """Hash a symlink-free, safetensors-only model tree.

    Relative paths and bytes are both covered.  Executable Python checkpoint
    formats are rejected even if a caller supplies their checksum.
    """

    model_root = _safe_directory(root, label="local model tree")
    digest = hashlib.sha256()
    files: list[Path] = []
    has_safetensors = False
    try:
        entries = sorted(model_root.rglob("*"), key=lambda path: path.relative_to(model_root).as_posix())
        for path in entries:
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise InferComSummaryProducerError("local model tree contains a link or special entry")
            if stat.S_ISDIR(mode):
                continue
            if path.suffix.lower() in _UNSAFE_MODEL_SUFFIXES:
                raise InferComSummaryProducerError("adapted model tree contains an executable checkpoint format")
            if path.suffix.lower() == ".safetensors":
                has_safetensors = True
            files.append(path)
    except OSError as error:
        raise InferComSummaryProducerError("local model tree cannot be inspected") from error
    if not files or not has_safetensors:
        raise InferComSummaryProducerError("adapted model tree requires at least one safetensors weight file")
    for path in files:
        relative = path.relative_to(model_root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def build_producer_identity(
    *,
    profile: str,
    dependency_lock: Path,
    model_root: Path | None = None,
    model_id: str | None = None,
    model_revision: str | None = None,
    device: str = "cpu",
    torch_dtype: str = "float32",
    max_input_tokens: int = 8192,
    max_new_tokens: int = 100,
) -> dict[str, Any]:
    """Build an identity from an already installed environment/local model.

    No model is selected or downloaded.  Formal callers must supply every
    model field and a local regular-file model tree.
    """

    lock = _safe_file(dependency_lock, label="dependency lock")
    dependency_digest = sha256_file(lock)
    environment: dict[str, Any] = {
        "python_full_version": platform.python_version(),
        "dependency_lock_sha256": dependency_digest,
        "packages": {},
    }
    if profile == FIXTURE_PROFILE:
        if model_root is not None or model_id is not None or model_revision is not None:
            raise InferComSummaryProducerError("fixture identity cannot declare a local model")
        model: dict[str, Any] = {
            "model_id": FIXTURE_MODEL_ID,
            "model_revision": FIXTURE_MODEL_REVISION,
            "model_checksum_sha256": FIXTURE_MODEL_CHECKSUM,
            "checksum_algorithm": "archgen.infercom.fixture-model-identity-sha256/v1",
        }
        backend: dict[str, Any] = {
            "backend_id": FIXTURE_BACKEND_ID,
            "backend_version": FIXTURE_BACKEND_VERSION,
            "backend_config_sha256": FIXTURE_BACKEND_CONFIG_SHA256,
            "configuration": dict(_FIXTURE_CONFIGURATION),
        }
    elif profile == UPSTREAM_PROFILE:
        raise InferComSummaryProducerError(
            "upstream identity is unavailable: the pinned source names only a private llama3-8b-instruct path "
            "without a public revision or checksum"
        )
    elif profile == ADAPTED_PROFILE:
        if model_root is None or model_id is None or model_revision is None:
            raise InferComSummaryProducerError("adapted identity requires an explicit local model, ID, and revision")
        _nonplaceholder(model_id, "model ID")
        _nonplaceholder(model_revision, "model revision")
        generation = _adapted_generation_configuration(
            device=device,
            torch_dtype=torch_dtype,
            max_input_tokens=max_input_tokens,
            max_new_tokens=max_new_tokens,
        )
        packages = _active_exact_lock_versions(lock)
        for distribution, expected_version in packages.items():
            _literal(_distribution_version(distribution), expected_version, f"{distribution} version")
        if not {"torch", "transformers"}.issubset(packages):
            raise InferComSummaryProducerError("adapted dependency lock must include torch and transformers")
        environment["packages"] = packages
        backend_configuration = {
            "adapter_version": INFERCOM_SUMMARY_PRODUCER_VERSION,
            "generation": generation,
        }
        model = {
            "model_id": _canonical_text(model_id, "model ID"),
            "model_revision": _canonical_text(model_revision, "model revision"),
            "model_checksum_sha256": sha256_regular_model_tree(model_root),
            "checksum_algorithm": INFERCOM_MODEL_TREE_ALGORITHM,
        }
        backend = {
            "backend_id": ADAPTED_BACKEND_ID,
            "backend_version": packages["transformers"],
            "backend_config_sha256": _canonical_sha256(backend_configuration),
            "configuration": backend_configuration,
        }
    else:
        raise InferComSummaryProducerError(
            "producer profile must be fixture, adapted_local_transformers, or upstream_author_checkpoint"
        )
    identity = {
        "schema": INFERCOM_SUMMARY_PRODUCER_IDENTITY_SCHEMA,
        "profile": profile,
        "source_revision": INFERCOM_SOURCE_REVISION,
        "adapter": {
            "adapter_id": INFERCOM_SUMMARY_PRODUCER_ID,
            "adapter_version": INFERCOM_SUMMARY_PRODUCER_VERSION,
            "adapter_source_sha256": adapter_source_sha256(),
        },
        "environment": environment,
        "model": model,
        "backend": backend,
    }
    validate_producer_identity(
        identity,
        dependency_lock=lock,
        model_root=model_root,
    )
    return identity


def validate_producer_identity(
    payload: Mapping[str, Any],
    *,
    dependency_lock: Path,
    model_root: Path | None,
) -> None:
    _expect_keys(
        payload,
        {"schema", "profile", "source_revision", "adapter", "environment", "model", "backend"},
        "producer identity",
    )
    _literal(payload["schema"], INFERCOM_SUMMARY_PRODUCER_IDENTITY_SCHEMA, "producer identity schema")
    _literal(payload["source_revision"], INFERCOM_SOURCE_REVISION, "InferCom source revision")
    profile = _canonical_text(payload["profile"], "producer profile")
    if profile not in {FIXTURE_PROFILE, ADAPTED_PROFILE}:
        raise InferComSummaryProducerError("producer profile is unsupported")

    adapter = _object(payload["adapter"], "adapter identity")
    _expect_keys(adapter, {"adapter_id", "adapter_version", "adapter_source_sha256"}, "adapter identity")
    _literal(adapter["adapter_id"], INFERCOM_SUMMARY_PRODUCER_ID, "adapter ID")
    _literal(adapter["adapter_version"], INFERCOM_SUMMARY_PRODUCER_VERSION, "adapter version")
    if not hmac.compare_digest(
        _sha256(adapter["adapter_source_sha256"], "adapter source SHA-256"),
        adapter_source_sha256(),
    ):
        raise InferComSummaryProducerError("producer adapter source checksum does not match")

    environment = _object(payload["environment"], "producer environment")
    _expect_keys(
        environment,
        {"python_full_version", "dependency_lock_sha256", "packages"},
        "producer environment",
    )
    _literal(environment["python_full_version"], platform.python_version(), "Python full version")
    lock = _safe_file(dependency_lock, label="dependency lock")
    if not hmac.compare_digest(
        _sha256(environment["dependency_lock_sha256"], "dependency lock SHA-256"),
        sha256_file(lock),
    ):
        raise InferComSummaryProducerError("producer dependency lock checksum does not match")
    packages = _object(environment["packages"], "producer package versions")

    model = _object(payload["model"], "summary model identity")
    _expect_keys(
        model,
        {"model_id", "model_revision", "model_checksum_sha256", "checksum_algorithm"},
        "summary model identity",
    )
    backend = _object(payload["backend"], "summary backend identity")
    _expect_keys(
        backend,
        {"backend_id", "backend_version", "backend_config_sha256", "configuration"},
        "summary backend identity",
    )
    _sha256(model["model_checksum_sha256"], "model checksum")
    _sha256(backend["backend_config_sha256"], "backend configuration checksum")

    if profile == FIXTURE_PROFILE:
        if model_root is not None:
            raise InferComSummaryProducerError("fixture producer cannot receive a model path")
        if packages:
            raise InferComSummaryProducerError("fixture producer identity cannot claim model packages")
        expected_model = {
            "model_id": FIXTURE_MODEL_ID,
            "model_revision": FIXTURE_MODEL_REVISION,
            "model_checksum_sha256": FIXTURE_MODEL_CHECKSUM,
            "checksum_algorithm": "archgen.infercom.fixture-model-identity-sha256/v1",
        }
        expected_backend = {
            "backend_id": FIXTURE_BACKEND_ID,
            "backend_version": FIXTURE_BACKEND_VERSION,
            "backend_config_sha256": FIXTURE_BACKEND_CONFIG_SHA256,
            "configuration": _FIXTURE_CONFIGURATION,
        }
        if dict(model) != expected_model or dict(backend) != expected_backend:
            raise InferComSummaryProducerError("fixture model/backend identity is not the deterministic lock")
        return

    if model_root is None:
        raise InferComSummaryProducerError("adapted producer requires an explicit local model path")
    _nonplaceholder(model["model_id"], "model ID")
    _nonplaceholder(model["model_revision"], "model revision")
    _literal(model["checksum_algorithm"], INFERCOM_MODEL_TREE_ALGORITHM, "model checksum algorithm")
    if not hmac.compare_digest(
        _sha256(model["model_checksum_sha256"], "model checksum"),
        sha256_regular_model_tree(model_root),
    ):
        raise InferComSummaryProducerError("local model tree checksum does not match its identity")
    locked_packages = _active_exact_lock_versions(lock)
    if dict(packages) != locked_packages:
        raise InferComSummaryProducerError("adapted environment package identity does not match every active lock entry")
    for distribution, expected_version in locked_packages.items():
        _literal(_distribution_version(distribution), expected_version, f"{distribution} version")
    _literal(backend["backend_id"], ADAPTED_BACKEND_ID, "adapted backend ID")
    _literal(backend["backend_version"], packages["transformers"], "adapted backend version")
    configuration = _object(backend["configuration"], "adapted backend configuration")
    _expect_keys(configuration, {"adapter_version", "generation"}, "adapted backend configuration")
    _literal(configuration["adapter_version"], INFERCOM_SUMMARY_PRODUCER_VERSION, "backend adapter version")
    generation = _object(configuration["generation"], "generation configuration")
    _validate_adapted_generation_configuration(generation)
    if _canonical_sha256(configuration) != backend["backend_config_sha256"]:
        raise InferComSummaryProducerError("adapted backend configuration checksum does not match")


def validate_summary_input_pack(payload: Mapping[str, Any]) -> None:
    """Validate the producer-visible strict subset of the sealed input pack.

    The outer bridge performs the complete ArchGen semantic validation before
    invoking this adapter.  This second pass keeps the independent environment
    strict without importing the main runtime and its unrelated dependencies.
    """

    _expect_keys(
        payload,
        {
            "schema",
            "source_revision",
            "exporter_version",
            "mode",
            "dataset",
            "draft_artifact_sha256",
            "candidate_scope_manifest_sha256",
            "upstream_contract",
            "tasks",
        },
        "InferCom summary input pack",
    )
    _literal(payload["schema"], INFERCOM_SUMMARY_INPUT_PACK_SCHEMA, "input-pack schema")
    _literal(payload["source_revision"], INFERCOM_SOURCE_REVISION, "InferCom source revision")
    mode = _canonical_text(payload["mode"], "input-pack mode")
    if mode not in {"fixture", "full_dataset"}:
        raise InferComSummaryProducerError("input-pack mode is unsupported")
    _sha256(payload["draft_artifact_sha256"], "draft artifact SHA-256")
    if payload["candidate_scope_manifest_sha256"] is not None:
        _sha256(payload["candidate_scope_manifest_sha256"], "candidate scope SHA-256")

    contract = _object(payload["upstream_contract"], "upstream contract")
    _expect_keys(
        contract,
        {
            "prompt_template",
            "prompt_template_path",
            "prompt_template_sha256",
            "prompt_template_source_sha256",
            "query_implementation_path",
            "query_implementation_sha256",
            "summary_implementation_path",
            "summary_implementation_sha256",
            "postprocess",
        },
        "upstream contract",
    )
    prompt = _text(contract["prompt_template"], "prompt template")
    if prompt.count("@{}@") != 1 or _sha256_text(prompt) != INFERCOM_PYTHON_PROMPT_TEMPLATE_SHA256:
        raise InferComSummaryProducerError("official InferCom prompt template does not match")
    expected_contract = {
        "prompt_template_path": "utils/python.prompt",
        "prompt_template_sha256": INFERCOM_PYTHON_PROMPT_TEMPLATE_SHA256,
        "prompt_template_source_sha256": INFERCOM_PYTHON_PROMPT_SHA256,
        "query_implementation_path": "build_func_prompt.py",
        "query_implementation_sha256": INFERCOM_QUERY_IMPLEMENTATION_SHA256,
        "summary_implementation_path": "utils/summarize_code.py",
        "summary_implementation_sha256": INFERCOM_SUMMARY_IMPLEMENTATION_SHA256,
        "postprocess": "lowercase/remove-known-summary-prefixes/strip",
    }
    for key, expected in expected_contract.items():
        _literal(contract[key], expected, key)

    dataset = _object(payload["dataset"], "dataset identity")
    required_dataset_keys = {
        "language",
        "name",
        "sha256",
        "source_revision",
        "expected_task_count",
        "selected_task_count",
        "task_order_sha256",
    }
    _expect_keys(dataset, required_dataset_keys, "dataset identity")
    _literal(dataset["language"], "python", "dataset language")
    _canonical_text(dataset["name"], "dataset name")
    _canonical_text(dataset["source_revision"], "dataset revision")
    _sha256(dataset["sha256"], "dataset SHA-256")
    expected_count = _positive_integer(dataset["expected_task_count"], "expected task count")
    selected_count = _positive_integer(dataset["selected_task_count"], "selected task count")
    if selected_count != expected_count:
        raise InferComSummaryProducerError("producer input pack must cover its declared task count")

    tasks = _array(payload["tasks"], "input-pack tasks")
    if not tasks or len(tasks) != selected_count:
        raise InferComSummaryProducerError("input-pack task count does not match")
    identities: list[tuple[str, str]] = []
    task_order: list[str] = []
    for raw_task in tasks:
        task = _object(raw_task, "summary task input")
        _validate_summary_task(task)
        identity = (str(task["repository"]), str(task["task_id"]))
        identities.append(identity)
        task_order.append(f"{identity[0]}\0{identity[1]}")
    if identities != sorted(set(identities)):
        raise InferComSummaryProducerError("input-pack tasks must be sorted and unique")
    if _sha256_text(canonical_json(task_order)) != dataset["task_order_sha256"]:
        raise InferComSummaryProducerError("input-pack task order checksum does not match")


def produce_summary_results(
    input_pack: Mapping[str, Any],
    *,
    input_pack_sha256: str,
    identity: Mapping[str, Any],
    summarize: Callable[[str], str],
) -> dict[str, Any]:
    validate_summary_input_pack(input_pack)
    profile = str(identity["profile"])
    mode = str(input_pack["mode"])
    if profile == FIXTURE_PROFILE and mode != "fixture":
        raise InferComSummaryProducerError("fixture backend cannot consume a full-dataset pack")
    if profile == ADAPTED_PROFILE and mode != "full_dataset":
        raise InferComSummaryProducerError("adapted backend cannot produce fixture-labelled results")
    template = str(_object(input_pack["upstream_contract"], "upstream contract")["prompt_template"])
    result_tasks: list[dict[str, Any]] = []
    for raw_task in _array(input_pack["tasks"], "input-pack tasks"):
        task = _object(raw_task, "summary task input")
        functions = [
            _response_row(row, kind="function", template=template, summarize=summarize)
            for row in _array(task["functions"], "function inputs")
        ]
        queries = [
            _response_row(row, kind="query", template=template, summarize=summarize)
            for row in _array(task["queries"], "query inputs")
        ]
        result_tasks.append(
            {
                "repository": task["repository"],
                "task_id": task["task_id"],
                "repository_revision": task["repository_revision"],
                "task_hash": task["task_hash"],
                "view_hash": task["view_hash"],
                "functions": functions,
                "queries": queries,
            }
        )
    model = _object(identity["model"], "model identity")
    backend = _object(identity["backend"], "backend identity")
    return {
        "schema": INFERCOM_SUMMARY_RAW_RESULTS_SCHEMA,
        "source_revision": INFERCOM_SOURCE_REVISION,
        "input_pack_sha256": _sha256(input_pack_sha256, "input pack SHA-256"),
        "mode": mode,
        "model": {
            "model_id": model["model_id"],
            "model_revision": model["model_revision"],
            "model_checksum_sha256": model["model_checksum_sha256"],
        },
        "backend": {
            "backend_id": backend["backend_id"],
            "backend_version": backend["backend_version"],
            "backend_config_sha256": backend["backend_config_sha256"],
        },
        "tasks": result_tasks,
    }


class DeterministicFixtureBackend:
    def summarize(self, prompt: str) -> str:
        return f"Summary: deterministic fixture {_sha256_text(prompt)[:20]}"


class AdaptedLocalTransformersBackend:
    """Exact local-only implementation of InferCom's SummaryModel boundary."""

    def __init__(self, model_root: Path, configuration: Mapping[str, Any]) -> None:
        if any(os.getenv(name) != "1" for name in _OFFLINE_ENVIRONMENT):
            raise InferComSummaryProducerError("adapted producer requires Hugging Face offline mode")
        generation = _object(configuration["generation"], "generation configuration")
        _validate_adapted_generation_configuration(generation)
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise InferComSummaryProducerError("adapted producer environment is missing torch/transformers") from error

        device = str(generation["device"])
        if device.startswith("cuda:") and not torch.cuda.is_available():
            raise InferComSummaryProducerError("adapted producer requested CUDA but CUDA is unavailable")
        dtype_name = str(generation["torch_dtype"])
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_name]
        root = str(_safe_directory(model_root, label="local model tree"))
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                root,
                local_files_only=True,
                trust_remote_code=False,
            )
            loaded_model: Any = AutoModelForCausalLM.from_pretrained(
                root,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                torch_dtype=dtype,
            )
            self.model = loaded_model.to(device)
        except Exception as error:
            raise InferComSummaryProducerError("locked local transformers model could not be loaded") from error
        self.model.eval()
        self.torch = torch
        self.device = device
        self.generation = dict(generation)

    def summarize(self, prompt: str) -> str:
        messages = [
            {"role": "system", "content": self.generation["system_prompt"]},
            {"role": "user", "content": prompt},
        ]
        try:
            encoded = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            input_ids = encoded["input_ids"]
            input_length = int(input_ids.shape[-1])
        except Exception as error:
            raise InferComSummaryProducerError("locked tokenizer cannot apply the required chat template") from error
        if input_length > int(self.generation["max_input_tokens"]):
            raise InferComSummaryProducerError("summary prompt exceeds the locked input budget")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        eos: list[int] = []
        if isinstance(self.tokenizer.eos_token_id, int):
            eos.append(self.tokenizer.eos_token_id)
        eot = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if isinstance(eot, int) and eot >= 0 and eot != self.tokenizer.unk_token_id and eot not in eos:
            eos.append(eot)
        if not eos:
            raise InferComSummaryProducerError("locked tokenizer has no usable end-of-sequence token")
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = eos[0]
        self.torch.manual_seed(int(self.generation["seed"]))
        if self.torch.cuda.is_available():
            self.torch.cuda.manual_seed_all(int(self.generation["seed"]))
        try:
            with self.torch.inference_mode():
                outputs = self.model.generate(
                    **encoded,
                    do_sample=False,
                    eos_token_id=eos,
                    max_new_tokens=int(self.generation["max_new_tokens"]),
                    pad_token_id=pad_token_id,
                )
            response = self.tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True).strip()
        except Exception as error:
            raise InferComSummaryProducerError("locked local transformers generation failed") from error
        return _text(response, "summary response")


def _response_row(
    raw: Any,
    *,
    kind: str,
    template: str,
    summarize: Callable[[str], str],
) -> dict[str, Any]:
    row = _object(raw, f"{kind} input")
    content_key = "body" if kind == "function" else "code"
    digest_key = "body_sha256" if kind == "function" else "code_sha256"
    identity_key = "function_id" if kind == "function" else "task_id"
    prompt = template.replace("@{}@", str(row[content_key]))
    response = _text(summarize(prompt), f"{kind} summary response")
    return {
        "ordinal": row["ordinal"],
        "input_id": row["input_id"],
        identity_key: row[identity_key],
        digest_key: row[digest_key],
        "response": response,
        "response_sha256": _sha256_text(response),
    }


def _validate_summary_task(task: Mapping[str, Any]) -> None:
    _expect_keys(
        task,
        {
            "repository",
            "task_id",
            "file_path",
            "language",
            "repository_revision",
            "repository_dirty",
            "task_hash",
            "view_hash",
            "draft",
            "candidate_scope",
            "functions",
            "queries",
            "target_exclusion_audit",
        },
        "summary task input",
    )
    repository = _canonical_text(task["repository"], "repository")
    task_id = _canonical_text(task["task_id"], "task ID")
    target = _canonical_path(task["file_path"], "target path")
    _literal(task["language"], "python", "task language")
    revision = _canonical_text(task["repository_revision"], "repository revision")
    _sha256(task["task_hash"], "task hash")
    view_hash = _sha256(task["view_hash"], "view hash")
    if not isinstance(task["repository_dirty"], bool):
        raise InferComSummaryProducerError("repository_dirty must be boolean")

    functions = _array(task["functions"], "function inputs")
    function_order: list[tuple[str, int, int, str]] = []
    function_ids: set[str] = set()
    for ordinal, raw in enumerate(functions):
        row = _object(raw, "function input")
        _expect_keys(
            row,
            {
                "ordinal",
                "input_id",
                "function_id",
                "path",
                "qualified_name",
                "start_line",
                "end_line",
                "parser_backend",
                "body",
                "body_sha256",
            },
            "function input",
        )
        _literal(row["ordinal"], ordinal, "function ordinal")
        function_id = _canonical_text(row["function_id"], "function ID")
        if _FUNCTION_ID_RE.fullmatch(function_id) is None:
            raise InferComSummaryProducerError("function ID is not canonical")
        path = _canonical_path(row["path"], "function path")
        if path == target:
            raise InferComSummaryProducerError("current target appears in function inputs")
        qualified_name = _canonical_text(row["qualified_name"], "qualified name")
        start = _positive_integer(row["start_line"], "function start line")
        end = _positive_integer(row["end_line"], "function end line")
        if end < start:
            raise InferComSummaryProducerError("function line interval is invalid")
        _canonical_text(row["parser_backend"], "function parser backend")
        body = _text(row["body"], "function body")
        body_sha = _sha256(row["body_sha256"], "function body SHA-256")
        if _sha256_text(body) != body_sha:
            raise InferComSummaryProducerError("function body checksum does not match")
        expected_id = _input_id(
            "function",
            {"body_sha256": body_sha, "function_id": function_id, "path": path},
        )
        if row["input_id"] != expected_id or expected_id in function_ids:
            raise InferComSummaryProducerError("function input identity is invalid or duplicated")
        function_ids.add(expected_id)
        function_order.append((path, start, end, qualified_name))
    if function_order != sorted(function_order):
        raise InferComSummaryProducerError("function inputs are not in stable source order")

    queries = _array(task["queries"], "query inputs")
    if not queries:
        raise InferComSummaryProducerError("summary task has no FSR query")
    query_ids: set[str] = set()
    for ordinal, raw in enumerate(queries):
        row = _object(raw, "query input")
        _expect_keys(
            row,
            {
                "ordinal",
                "input_id",
                "task_id",
                "roles",
                "retrieval_query",
                "retrieval_query_sha256",
                "code",
                "code_sha256",
            },
            "query input",
        )
        _literal(row["ordinal"], ordinal, "query ordinal")
        _literal(row["task_id"], task_id, "query task ID")
        roles = _array(row["roles"], "query roles")
        if roles != [role for role in ("baseline", "archgen") if role in roles] or not roles:
            raise InferComSummaryProducerError("query roles are invalid")
        retrieval_query = _text(row["retrieval_query"], "retrieval query", allow_empty=True)
        if _sha256_text(retrieval_query) != row["retrieval_query_sha256"]:
            raise InferComSummaryProducerError("retrieval query checksum does not match")
        code = _text(row["code"], "FSR query code")
        code_sha = _sha256(row["code_sha256"], "FSR query code SHA-256")
        if _sha256_text(code) != code_sha:
            raise InferComSummaryProducerError("FSR query code checksum does not match")
        expected_id = _input_id(
            "query",
            {
                "code_sha256": code_sha,
                "repository": repository,
                "repository_revision": revision,
                "task_id": task_id,
                "view_hash": view_hash,
            },
        )
        if row["input_id"] != expected_id or expected_id in query_ids:
            raise InferComSummaryProducerError("query input identity is invalid or duplicated")
        query_ids.add(expected_id)

    audit = _object(task["target_exclusion_audit"], "target exclusion audit")
    required_audit_keys = {
        "candidate_paths_before_load",
        "current_target_in_candidate_paths",
        "current_target_in_loaded_function_shards",
        "exclude_before_read",
        "loaded_function_paths",
        "loaded_function_paths_sha256",
        "passed",
        "target_path",
    }
    _expect_keys(audit, required_audit_keys, "target exclusion audit")
    candidate_paths = [_canonical_path(value, "candidate path") for value in _array(audit["candidate_paths_before_load"], "candidate paths")]
    loaded_paths = [_canonical_path(value, "loaded path") for value in _array(audit["loaded_function_paths"], "loaded paths")]
    if candidate_paths != sorted(set(candidate_paths)) or target in candidate_paths:
        raise InferComSummaryProducerError("candidate paths are not sorted, unique, and target-free")
    if loaded_paths != sorted(set(loaded_paths)) or target in loaded_paths or not set(loaded_paths).issubset(candidate_paths):
        raise InferComSummaryProducerError("loaded paths are not sorted, unique, target-free, and contained")
    if _sha256_text(canonical_json(loaded_paths)) != audit["loaded_function_paths_sha256"]:
        raise InferComSummaryProducerError("loaded path checksum does not match")
    _literal(audit["target_path"], target, "target audit path")
    _literal(audit["current_target_in_candidate_paths"], False, "current target candidate flag")
    _literal(audit["current_target_in_loaded_function_shards"], False, "current target shard flag")
    _literal(audit["exclude_before_read"], True, "exclude-before-read flag")
    _literal(audit["passed"], True, "target exclusion audit result")


def _verify_official_checkout(checkout: Path, input_pack: Mapping[str, Any]) -> None:
    root = _safe_directory(checkout, label="pinned InferCom source snapshot")
    contract = _object(input_pack["upstream_contract"], "upstream contract")
    expected = {
        "utils/python.prompt": contract["prompt_template_source_sha256"],
        "utils/summarize_code.py": contract["summary_implementation_sha256"],
        "build_func_prompt.py": contract["query_implementation_sha256"],
    }
    for relative, digest in expected.items():
        source = _safe_file(root / relative, label="pinned InferCom source")
        if source.resolve().parent != root.resolve() and root.resolve() not in source.resolve().parents:
            raise InferComSummaryProducerError("pinned InferCom source path escapes its snapshot")
        if not hmac.compare_digest(sha256_file(source), _sha256(digest, "pinned source SHA-256")):
            raise InferComSummaryProducerError("pinned InferCom source checksum does not match")


def _adapted_generation_configuration(
    *,
    device: str,
    torch_dtype: str,
    max_input_tokens: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    configuration = {
        "device": device,
        "do_sample": False,
        "local_files_only": True,
        "max_input_tokens": max_input_tokens,
        "max_new_tokens": max_new_tokens,
        "seed": 0,
        "system_prompt": "You are an expert programmer",
        "torch_dtype": torch_dtype,
        "trust_remote_code": False,
        "use_safetensors": True,
    }
    _validate_adapted_generation_configuration(configuration)
    return configuration


def _validate_adapted_generation_configuration(payload: Mapping[str, Any]) -> None:
    _expect_keys(
        payload,
        {
            "device",
            "do_sample",
            "local_files_only",
            "max_input_tokens",
            "max_new_tokens",
            "seed",
            "system_prompt",
            "torch_dtype",
            "trust_remote_code",
            "use_safetensors",
        },
        "adapted generation configuration",
    )
    device = _canonical_text(payload["device"], "generation device")
    if device != "cpu" and re.fullmatch(r"cuda:[0-9]+", device) is None:
        raise InferComSummaryProducerError("generation device must be cpu or one explicit CUDA device")
    if payload["torch_dtype"] not in {"float32", "float16", "bfloat16"}:
        raise InferComSummaryProducerError("generation torch dtype is unsupported")
    _literal(payload["do_sample"], False, "do_sample")
    _literal(payload["local_files_only"], True, "local_files_only")
    _literal(payload["trust_remote_code"], False, "trust_remote_code")
    _literal(payload["use_safetensors"], True, "use_safetensors")
    _literal(payload["seed"], 0, "generation seed")
    _literal(payload["system_prompt"], "You are an expert programmer", "system prompt")
    max_input = _positive_integer(payload["max_input_tokens"], "maximum input tokens")
    max_output = _positive_integer(payload["max_new_tokens"], "maximum new tokens")
    if max_input > 131_072 or max_output > 1_024:
        raise InferComSummaryProducerError("generation token bounds exceed the adapter safety limit")


def _load_strict_json(path: Path, *, expected_sha256: str | None = None) -> tuple[dict[str, Any], str]:
    artifact = _safe_file(path, label="strict JSON interchange", suffix=".json")
    try:
        if artifact.stat().st_size > _MAX_JSON_BYTES:
            raise InferComSummaryProducerError("strict JSON interchange exceeds the size limit")
        raw = artifact.read_bytes()
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise InferComSummaryProducerError("interchange is not strict UTF-8 JSON") from error
    if not isinstance(payload, dict):
        raise InferComSummaryProducerError("strict JSON interchange root must be an object")
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and not hmac.compare_digest(digest, _sha256(expected_sha256, "expected SHA-256")):
        raise InferComSummaryProducerError("strict JSON interchange checksum does not match")
    return payload, digest


def _publish_exclusive(path: Path, raw: bytes) -> None:
    destination = Path(os.path.abspath(path))
    if _is_environment_path(destination) or destination.suffix.lower() != ".json":
        raise InferComSummaryProducerError("producer output must be a non-environment JSON file")
    if destination.exists() or destination.is_symlink():
        raise InferComSummaryProducerError("refusing to overwrite producer output")
    destination.parent.mkdir(parents=True, exist_ok=True)
    _ensure_no_symlink_components(destination.parent)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, destination)
    except FileExistsError as error:
        raise InferComSummaryProducerError("refusing a concurrent producer output overwrite") from error
    finally:
        temporary.unlink(missing_ok=True)


def _identity_command(args: argparse.Namespace) -> int:
    if not args.no_api:
        raise InferComSummaryProducerError("--no-api is required")
    identity = build_producer_identity(
        profile=args.profile,
        dependency_lock=args.dependency_lock,
        model_root=args.model_root,
        model_id=args.model_id,
        model_revision=args.model_revision,
        device=args.device,
        torch_dtype=args.torch_dtype,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
    )
    raw = canonical_json_bytes(identity)
    _publish_exclusive(args.output, raw)
    print(canonical_json({"identity": str(args.output.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}))
    return 0


def _produce_command(args: argparse.Namespace) -> int:
    if not args.no_api:
        raise InferComSummaryProducerError("--no-api is required")
    if any(os.getenv(name) != "1" for name in _OFFLINE_ENVIRONMENT):
        raise InferComSummaryProducerError("producer execution requires explicit offline model-hub controls")
    input_pack, input_digest = _load_strict_json(args.input)
    validate_summary_input_pack(input_pack)
    identity, _identity_digest = _load_strict_json(args.identity, expected_sha256=args.identity_sha256)
    validate_producer_identity(identity, dependency_lock=args.dependency_lock, model_root=args.model_root)
    _verify_official_checkout(args.official_checkout, input_pack)
    if identity["profile"] == FIXTURE_PROFILE:
        backend: Any = DeterministicFixtureBackend()
    else:
        if args.model_root is None:
            raise InferComSummaryProducerError("adapted producer requires --model-root")
        backend = AdaptedLocalTransformersBackend(
            args.model_root,
            _object(identity["backend"], "backend")["configuration"],
        )
    results = produce_summary_results(
        input_pack,
        input_pack_sha256=input_digest,
        identity=identity,
        summarize=backend.summarize,
    )
    raw = canonical_json_bytes(results)
    _publish_exclusive(args.raw_output, raw)
    print(canonical_json({"raw_output": str(args.raw_output.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    identity = subparsers.add_parser("identity", help="seal an explicit fixture or local-model identity")
    identity.add_argument(
        "--profile",
        required=True,
        choices=(FIXTURE_PROFILE, ADAPTED_PROFILE, UPSTREAM_PROFILE),
    )
    identity.add_argument("--dependency-lock", required=True, type=Path)
    identity.add_argument("--model-root", type=Path)
    identity.add_argument("--model-id")
    identity.add_argument("--model-revision")
    identity.add_argument("--device", default="cpu")
    identity.add_argument("--torch-dtype", default="float32", choices=("float32", "float16", "bfloat16"))
    identity.add_argument("--max-input-tokens", type=int, default=8192)
    identity.add_argument("--max-new-tokens", type=int, default=100)
    identity.add_argument("--output", required=True, type=Path)
    identity.add_argument("--no-api", action="store_true")
    identity.set_defaults(handler=_identity_command)

    produce = subparsers.add_parser("produce", help="produce strict raw summary JSON from a sealed input pack")
    produce.add_argument("--input", required=True, type=Path)
    produce.add_argument("--identity", required=True, type=Path)
    produce.add_argument("--identity-sha256", required=True)
    produce.add_argument("--dependency-lock", required=True, type=Path)
    produce.add_argument("--official-checkout", required=True, type=Path)
    produce.add_argument("--model-root", type=Path)
    produce.add_argument("--raw-output", required=True, type=Path)
    produce.add_argument("--no-api", action="store_true")
    produce.set_defaults(handler=_produce_command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except InferComSummaryProducerError as error:
        print(f"error: InferCom summary producer rejected the request ({error})", file=sys.stderr)
        return 2
    except OSError:
        print("error: InferCom summary producer encountered a filesystem error", file=sys.stderr)
        return 2


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _input_id(kind: str, identity: Mapping[str, Any]) -> str:
    return _sha256_text(canonical_json({"kind": kind, **dict(identity)}))


def _active_exact_lock_versions(path: Path) -> dict[str, str]:
    try:
        from packaging.requirements import InvalidRequirement, Requirement
        from packaging.utils import canonicalize_name
    except ImportError as error:
        raise InferComSummaryProducerError("adapted environment cannot parse its dependency lock") from error
    result: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise InferComSummaryProducerError("adapted dependency lock is not readable UTF-8") from error
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-") or "\\" in line:
            raise InferComSummaryProducerError("adapted dependency lock contains an unsupported directive")
        try:
            requirement = Requirement(line)
        except InvalidRequirement as error:
            raise InferComSummaryProducerError("adapted dependency lock contains an invalid requirement") from error
        if requirement.extras or requirement.url is not None:
            raise InferComSummaryProducerError("adapted dependency lock cannot use extras or direct URLs")
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        specifiers = tuple(requirement.specifier)
        if len(specifiers) != 1 or specifiers[0].operator != "==" or "*" in specifiers[0].version:
            raise InferComSummaryProducerError("every active adapted dependency must use one exact == version")
        name = canonicalize_name(requirement.name)
        if name in result:
            raise InferComSummaryProducerError("adapted dependency lock contains a duplicate active package")
        result[name] = specifiers[0].version
    if not result:
        raise InferComSummaryProducerError("adapted dependency lock has no active exact packages")
    return dict(sorted(result.items()))


def _distribution_version(name: str) -> str:
    try:
        return _canonical_text(importlib.metadata.version(name), f"{name} version")
    except importlib.metadata.PackageNotFoundError as error:
        raise InferComSummaryProducerError(f"required adapted package is unavailable: {name}") from error


def _safe_file(path: Path, *, label: str, suffix: str | None = None) -> Path:
    absolute = Path(os.path.abspath(path))
    if _is_environment_path(absolute):
        raise InferComSummaryProducerError(f"{label} cannot be an environment file")
    _ensure_no_symlink_components(absolute)
    if not absolute.is_file():
        raise InferComSummaryProducerError(f"{label} must be a regular file")
    if suffix is not None and absolute.suffix.lower() != suffix:
        raise InferComSummaryProducerError(f"{label} must use the {suffix} suffix")
    return absolute


def _safe_directory(path: Path, *, label: str) -> Path:
    absolute = Path(os.path.abspath(path))
    if _is_environment_path(absolute):
        raise InferComSummaryProducerError(f"{label} cannot be an environment path")
    _ensure_no_symlink_components(absolute)
    if not absolute.is_dir():
        raise InferComSummaryProducerError(f"{label} must be a directory")
    return absolute


def _ensure_no_symlink_components(path: Path) -> None:
    for component in (path, *path.parents):
        if component.is_symlink():
            raise InferComSummaryProducerError("producer paths cannot traverse symbolic links")


def _is_environment_path(path: Path) -> bool:
    return any(part.lower() == ".env" or part.lower().startswith(".env.") for part in path.parts)


def _canonical_path(value: Any, label: str) -> str:
    text = _canonical_text(value, label).replace("\\", "/")
    path = Path(text)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise InferComSummaryProducerError(f"{label} is not a canonical repository path")
    return "/".join(path.parts)


def _canonical_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip() or _CONTROL_RE.search(value):
        raise InferComSummaryProducerError(f"{label} must be non-empty canonical text")
    return value


def _nonplaceholder(value: Any, label: str) -> str:
    text = _canonical_text(value, label)
    if _PLACEHOLDER_RE.fullmatch(text):
        raise InferComSummaryProducerError(f"{label} cannot be a placeholder")
    return text


def _text(value: Any, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or _CONTROL_RE.search(value):
        raise InferComSummaryProducerError(f"{label} must be text without control characters")
    if not allow_empty and not value.strip():
        raise InferComSummaryProducerError(f"{label} cannot be empty")
    return value


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise InferComSummaryProducerError(f"{label} must be a lowercase SHA-256")
    return value


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise InferComSummaryProducerError(f"{label} must be a positive integer")
    return value


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise InferComSummaryProducerError(f"{label} must be an object")
    return value


def _array(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise InferComSummaryProducerError(f"{label} must be an array")
    return value


def _expect_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise InferComSummaryProducerError(f"{label} has missing or unknown fields")


def _literal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected or type(actual) is not type(expected):
        raise InferComSummaryProducerError(f"{label} does not match its locked value")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise InferComSummaryProducerError("strict JSON contains a duplicate object key")
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    del value
    raise InferComSummaryProducerError("strict JSON contains a non-finite number")


if __name__ == "__main__":
    raise SystemExit(main())
