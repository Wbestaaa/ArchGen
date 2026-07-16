from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _module():
    script = Path(__file__).resolve().parents[2] / "scripts" / "check_java_runtime.py"
    spec = importlib.util.spec_from_file_location("check_java_runtime", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ('openjdk version "21.0.11" 2026-04-21', 21),
        ('openjdk version "17.0.12" 2024-07-16', 17),
        ('java version "1.8.0_402"', 8),
    ],
)
def test_parse_java_major(output: str, expected: int) -> None:
    assert _module().parse_java_major(output) == expected


def test_parse_java_major_rejects_unknown_output() -> None:
    with pytest.raises(ValueError, match="unrecognized"):
        _module().parse_java_major("not java")
