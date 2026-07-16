#!/usr/bin/env python3
"""Fetch only the pinned DeepSeek V4 Pro tokenizer into the local HF cache."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# ``--verify-only`` promises a read-only check.  Prevent imports performed by
# this script from creating ``__pycache__`` entries even on a fresh checkout.
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archgen.artifacts import sha256_resolved_tree  # noqa: E402
from archgen.config import TokenizerConfig  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="use only the existing local cache")
    return parser


def _force_offline_mode() -> None:
    """Disable Hugging Face/Transformers networking and telemetry."""

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"


def _resolve_snapshot(config: TokenizerConfig, *, verify_only: bool) -> Path:
    """Return the pinned snapshot path, downloading only outside verification."""

    from huggingface_hub import snapshot_download

    if verify_only:
        raw_snapshot = snapshot_download(
            repo_id=config.model_id,
            revision=config.revision,
            local_files_only=True,
        )
    else:
        raw_snapshot = snapshot_download(
            repo_id=config.model_id,
            revision=config.revision,
            allow_patterns=["*.json", "*.py", "tokenizer*", "*.model", "*.tiktoken"],
            ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.gguf"],
        )
    snapshot = Path(raw_snapshot).resolve(strict=True)
    if not snapshot.is_dir():
        raise RuntimeError("pinned tokenizer snapshot is not a directory")
    return snapshot


def _resolve_existing_or_download(config: TokenizerConfig, *, verify_only: bool) -> Path:
    """Prefer the exact local revision and download only when it is absent."""

    try:
        return _resolve_snapshot(config, verify_only=True)
    except Exception as error:
        # A corrupt or otherwise invalid local snapshot must fail closed.  Only
        # the Hub's explicit cache-miss exception authorizes network download.
        if verify_only or type(error).__name__ != "LocalEntryNotFoundError":
            raise
    return _resolve_snapshot(config, verify_only=False)


def _load_local_tokenizer(snapshot: Path) -> Any:
    """Load only from an already verified absolute snapshot directory."""

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot),
        local_files_only=True,
        trust_remote_code=False,
    )
    tokenizer.encode("pinned tokenizer verification", add_special_tokens=False)
    return tokenizer


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.verify_only:
            # Set these before importing either library: both read their
            # offline flags during module initialization.
            _force_offline_mode()

        lock = json.loads((ROOT / "third_party.lock.json").read_text(encoding="utf-8"))
        locked_assets = lock.get("locked_local_assets")
        if not isinstance(locked_assets, list):
            raise ValueError("third-party local asset lock is invalid")
        identity = next(
            (
                item
                for item in locked_assets
                if isinstance(item, dict) and item.get("name") == "DeepSeek-V4-Pro-tokenizer-snapshot"
            ),
            None,
        )
        if not isinstance(identity, dict):
            raise ValueError("DeepSeek tokenizer lock entry is missing")
        config = TokenizerConfig(snapshot_sha256=str(identity["resolved_snapshot_checksum"]))
        if identity.get("model_id") != config.model_id or identity.get("revision") != config.revision:
            raise ValueError("DeepSeek tokenizer identity differs between config and lock")
        snapshot = _resolve_existing_or_download(config, verify_only=args.verify_only)
        observed = sha256_resolved_tree(snapshot, containment_root=snapshot.parent.parent)
        if observed != config.snapshot_sha256:
            raise RuntimeError("pinned tokenizer snapshot checksum does not match the lock")
        # Do not ask AutoTokenizer to resolve a model ID.  Even with
        # local_files_only=True, some library versions perform Hub metadata
        # lookups for model IDs.  An absolute, checksum-verified directory is
        # unambiguously local and cannot trigger that path.
        _load_local_tokenizer(snapshot)
    except Exception as error:
        print(json.dumps({"error_type": type(error).__name__, "status": "invalid"}), file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "model_id": config.model_id,
                "revision": config.revision,
                "status": "verified-local-only" if args.verify_only else "available-local-only",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
