#!/usr/bin/env python3
"""Fetch only the pinned DeepSeek V4 Pro tokenizer into the local HF cache."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from archgen.config import TokenizerConfig  # noqa: E402
from archgen.models import DeepSeekTokenCounter  # noqa: E402


def main() -> int:
    try:
        from huggingface_hub import snapshot_download

        config = TokenizerConfig()
        snapshot_download(
            repo_id=config.model_id,
            revision=config.revision,
            allow_patterns=["*.json", "*.py", "tokenizer*", "*.model", "*.tiktoken"],
            ignore_patterns=["*.safetensors", "*.bin", "*.pt", "*.gguf"],
        )
        counter = DeepSeekTokenCounter(config)
        counter.count("pinned tokenizer verification")
        if counter.approximate:
            raise RuntimeError("pinned tokenizer could not be loaded from the completed snapshot")
    except Exception as error:
        print(json.dumps({"error_type": type(error).__name__, "status": "invalid"}), file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "model_id": config.model_id,
                "revision": config.revision,
                "status": "available-local-only",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
