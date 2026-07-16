#!/usr/bin/env python3
"""Fail closed on native parser versions used by the experiment runner."""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, version

EXPECTED = {
    "tree-sitter": "0.25.2",
    "tree-sitter-python": "0.25.0",
    "tree-sitter-java": "0.23.5",
}


def main() -> int:
    errors: list[str] = []
    for distribution, expected in EXPECTED.items():
        try:
            actual = version(distribution)
        except PackageNotFoundError:
            errors.append(f"{distribution} is not installed")
            continue
        if actual != expected:
            errors.append(f"{distribution} must be {expected}, found {actual}")

    if not errors:
        try:
            import tree_sitter_java
            import tree_sitter_python
            from tree_sitter import Language, Parser

            samples = (
                (tree_sitter_python.language(), b"def f():\n    return 1\n"),
                (tree_sitter_java.language(), b"class A { int f() { return 1; } }"),
            )
            for grammar, source in samples:
                tree = Parser(Language(grammar)).parse(source)
                tuple(tree.root_node.named_children)
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
            errors.append(f"tree-sitter parser smoke failed: {type(error).__name__}")

    if errors:
        for message in errors:
            print(message, file=sys.stderr)
        return 1
    print("runtime dependency contract is valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
