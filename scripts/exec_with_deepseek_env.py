#!/usr/bin/env python3
"""Execute a command with one safely parsed DeepSeek secret.

The helper intentionally supports only a single ``DEEPSEEK_API_KEY`` entry.
It never evaluates shell syntax and never writes the value to stdout/stderr.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import NoReturn

_SAFE_SECRET = re.compile(r"[A-Za-z0-9._-]+")


def parse_deepseek_env(path: Path) -> str:
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(lines) != 1:
        raise ValueError("the env file must contain exactly one assignment")
    body = lines[0].removeprefix("export ").strip()
    key, separator, raw_value = body.partition("=")
    if separator != "=" or key.strip() != "DEEPSEEK_API_KEY":
        raise ValueError("the env file may define DEEPSEEK_API_KEY only")
    value = raw_value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    if not _SAFE_SECRET.fullmatch(value):
        raise ValueError("the DeepSeek key contains unsupported or executable syntax")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def main() -> NoReturn:
    args = build_parser().parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        raise SystemExit("a command is required after --")
    try:
        secret = parse_deepseek_env(args.env_file)
    except (OSError, UnicodeError, ValueError) as error:
        raise SystemExit(f"refusing to load DeepSeek env: {type(error).__name__}") from None
    environment = dict(os.environ)
    environment["DEEPSEEK_API_KEY"] = secret
    os.execvpe(command[0], command, environment)


if __name__ == "__main__":
    main()
