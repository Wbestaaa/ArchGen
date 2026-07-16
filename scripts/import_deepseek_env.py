#!/usr/bin/env python3
"""Safely import only DEEPSEEK_API_KEY from another local dotenv file."""

from __future__ import annotations

import argparse
import hmac
import os
import re
import stat
from pathlib import Path

_KEY = "DEEPSEEK_API_KEY"
_SAFE_SECRET = re.compile(r"[A-Za-z0-9._-]+")


def extract_deepseek_key(path: Path, *, allow_other_assignments: bool = True) -> str:
    """Read one literal DeepSeek key without evaluating dotenv syntax.

    Legacy source files may contain unrelated provider assignments, which are
    ignored.  A destination managed by this script is parsed in strict mode so
    it can contain only the one supported assignment.
    """

    if path.is_symlink() or not path.is_file():
        raise ValueError("source env must be a regular file")
    if path.stat().st_size > 64 * 1024:
        raise ValueError("source env is unexpectedly large")
    matches: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        body = line.removeprefix("export ").strip()
        name, separator, raw_value = body.partition("=")
        if separator != "=" or name.strip() != _KEY:
            if not allow_other_assignments:
                raise ValueError("destination env may define DEEPSEEK_API_KEY only")
            continue
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if not _SAFE_SECRET.fullmatch(value):
            raise ValueError("DeepSeek key contains unsupported or executable syntax")
        matches.append(value)
    if len(matches) != 1:
        raise ValueError("source env must define DEEPSEEK_API_KEY exactly once")
    return matches[0]


def write_deepseek_env(destination: Path, secret: str) -> None:
    """Create a private one-key dotenv file without overwriting anything."""

    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(f"{_KEY}={secret}\n")
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--source", type=Path)
    operation.add_argument("--verify-managed", type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--allow-existing", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.verify_managed is not None:
            if args.destination is not None or args.allow_existing:
                raise ValueError("--verify-managed cannot use destination options")
            extract_deepseek_key(args.verify_managed, allow_other_assignments=False)
            if stat.S_IMODE(args.verify_managed.stat().st_mode) != 0o600:
                raise ValueError("managed destination permissions must be 0600")
            print(f"DeepSeek env verified safely: {args.verify_managed}")
            return 0
        if args.source is None or args.destination is None:
            raise ValueError("--source requires --destination")
        secret = extract_deepseek_key(args.source)
        if args.destination.exists() or args.destination.is_symlink():
            if not args.allow_existing:
                raise FileExistsError(args.destination)
            existing = extract_deepseek_key(args.destination, allow_other_assignments=False)
            if not hmac.compare_digest(existing, secret):
                raise ValueError("existing destination contains a different DeepSeek key")
            args.destination.chmod(stat.S_IRUSR | stat.S_IWUSR)
            status = "verified"
        else:
            write_deepseek_env(args.destination, secret)
            status = "imported"
    except (OSError, UnicodeError, ValueError) as error:
        raise SystemExit(f"DeepSeek env import refused: {type(error).__name__}") from None
    print(f"DeepSeek env {status} safely: {args.destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
