#!/usr/bin/env python3
"""Local no-model producer used only to exercise the isolated bridge."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", required=True, choices=("reacc", "infercom"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--dense-source", type=Path)
    parser.add_argument("--sparse-source", type=Path)
    parser.add_argument("--raw-source", type=Path)
    parser.add_argument("--dense-output", type=Path)
    parser.add_argument("--sparse-output", type=Path)
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--invalid-json", action="store_true")
    parser.add_argument("--symlink-output", action="store_true")
    return parser


def _copy_json(source: Path, destination: Path, *, invalid: bool, symlink: bool) -> None:
    if invalid:
        destination.write_text("not-json\n", encoding="utf-8")
        return
    if symlink:
        destination.symlink_to(source)
        return
    payload = json.loads(source.read_text(encoding="utf-8"))
    destination.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def main() -> int:
    args = _parser().parse_args()
    json.loads(args.input.read_text(encoding="utf-8"))
    forbidden_fragments = ("API_KEY", "AUTHORIZATION", "CREDENTIAL", "PASSWORD", "SECRET", "TOKEN")
    if any(any(fragment in name.upper() for fragment in forbidden_fragments) for name in os.environ):
        return 20
    if os.environ.get("FIXTURE_ALLOWED") != "yes":
        return 21
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        return 22
    if Path(".git").exists() or any(path.name.startswith(".env") for path in Path.cwd().iterdir()):
        return 23
    if args.family == "reacc":
        if not all((args.dense_source, args.sparse_source, args.dense_output, args.sparse_output)):
            return 24
        _copy_json(args.dense_source, args.dense_output, invalid=args.invalid_json, symlink=args.symlink_output)
        _copy_json(args.sparse_source, args.sparse_output, invalid=False, symlink=False)
    else:
        if not all((args.raw_source, args.raw_output)):
            return 25
        _copy_json(args.raw_source, args.raw_output, invalid=args.invalid_json, symlink=args.symlink_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
