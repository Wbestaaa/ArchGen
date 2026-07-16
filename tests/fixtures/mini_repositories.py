from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from archgen.types import CompletionTask, EvaluationLabel

GROUNDTRUTH_CANARY = "GROUNDTRUTH_CANARY_81d6dca8"
RIGHT_CONTEXT_CANARY = "RIGHT_CONTEXT_CANARY_575c629f"
FULL_TARGET_CANARY = "FULL_TARGET_CANARY_7fa4b62e"


@dataclass(frozen=True, slots=True)
class MiniProject:
    project_root: Path
    repository_root: Path
    repository_name: str
    task_file: Path
    task: CompletionTask
    label: EvaluationLabel
    ordinary_paths: tuple[str, ...]


class DeterministicTestEmbedder:
    model_id = "tests/deterministic-embedding"

    def __init__(self, dimensions: int = 24) -> None:
        self.dimensions = dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for token in re.findall(r"[A-Za-z_]\w*", text.lower()):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                vector[int.from_bytes(digest[:4], "big") % self.dimensions] += -1.0 if digest[4] & 1 else 1.0
            norm = math.sqrt(sum(value * value for value in vector))
            vectors.append(vector if norm == 0 else [value / norm for value in vector])
        return vectors


class RecordingTestGenerator:
    model_id = "tests/recording-generator"

    def __init__(self, language: str) -> None:
        self.language = language
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        prompt: str,
        *,
        request_metadata: Mapping[str, Any] | None = None,
    ) -> str:
        self.calls.append({"prompt": prompt, "request_metadata": dict(request_metadata or {})})
        return "pass" if self.language == "python" else ";"


def create_mini_project(project_root: Path, language: str) -> MiniProject:
    """Create one CrossCodeEval task and a small multi-directory repository."""

    language = language.lower()
    if language not in {"python", "java"}:
        raise ValueError(language)
    repository_name = f"fixture-{language}"
    repositories_root = project_root / "data" / "repositories"
    repository_root = repositories_root / repository_name
    repository_root.mkdir(parents=True)

    if language == "python":
        target_path = "app/target.py"
        prefix = "from lib.service import Service\n\ndef compute(value):\n    return "
        groundtruth = f"Service().apply(value)  # {GROUNDTRUTH_CANARY}"
        right_context = f"\n\n# {RIGHT_CONTEXT_CANARY}\n"
        files = {
            target_path: prefix + groundtruth + right_context + f"# {FULL_TARGET_CANARY}\n",
            "app/peer.py": ("from lib.service import Service\n\ndef peer(value):\n    return Service().apply(value)\n"),
            "lib/service.py": (
                "from lib.helper import adjust\n\n"
                "class Service:\n"
                "    def apply(self, value):\n"
                "        return adjust(value)\n"
            ),
            "lib/helper.py": "def adjust(value):\n    return value + 1\n",
            "extra/noise.py": "def noise(value):\n    return value - 1\n",
            "extra/data.py": "DEFAULT_VALUE = 3\n",
        }
        ordinary_paths = tuple(path for path in files if path != target_path)
    else:
        target_path = "app/Target.java"
        prefix = (
            "package app;\n"
            "import lib.Service;\n\n"
            "public class Target {\n"
            "  public static int compute(int value) {\n"
            "    return "
        )
        groundtruth = f"Service.apply(value); /* {GROUNDTRUTH_CANARY} */"
        right_context = f"\n  }}\n}}\n// {RIGHT_CONTEXT_CANARY}\n"
        files = {
            target_path: prefix + groundtruth + right_context + f"// {FULL_TARGET_CANARY}\n",
            "app/Peer.java": (
                "package app;\n"
                "import lib.Service;\n"
                "public class Peer {\n"
                "  public static int peer(int value) { return Service.apply(value); }\n"
                "}\n"
            ),
            "lib/Service.java": (
                "package lib;\n"
                "import lib.Helper;\n"
                "public class Service {\n"
                "  public static int apply(int value) { return Helper.adjust(value); }\n"
                "}\n"
            ),
            "lib/Helper.java": (
                "package lib;\npublic class Helper {\n  public static int adjust(int value) { return value + 1; }\n}\n"
            ),
            "extra/Noise.java": (
                "package extra;\npublic class Noise { public static int noise(int value) { return value - 1; } }\n"
            ),
            "extra/Data.java": "package extra;\npublic class Data { public static final int VALUE = 3; }\n",
        }
        ordinary_paths = tuple(path for path in files if path != target_path)

    for relative, content in files.items():
        destination = repository_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")

    task_id = f"fixture-task-{language}-6d6ec3"
    task = CompletionTask(
        task_id=task_id,
        repository=repository_name,
        language=language,
        file_path=target_path,
        prefix=prefix,
        cursor_prefix=prefix,
        cursor_line=4 if language == "python" else 6,
    )
    label = EvaluationLabel(groundtruth=groundtruth, right_context=right_context)
    task_file = project_root / "data" / f"crosscodeeval-{language}.jsonl"
    task_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "prompt": prefix,
        "groundtruth": groundtruth,
        "right_context": right_context,
        "metadata": {
            "task_id": task_id,
            "repository": repository_name,
            "file": target_path,
            "context_start_lineno": 0,
            "groundtruth_start_lineno": task.cursor_line,
            "groundtruth_end_lineno": task.cursor_line,
            "right_context_start_lineno": (task.cursor_line or 0) + 1,
        },
    }
    task_file.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    return MiniProject(
        project_root=project_root,
        repository_root=repository_root,
        repository_name=repository_name,
        task_file=task_file,
        task=task,
        label=label,
        ordinary_paths=ordinary_paths,
    )


def all_canaries(task: CompletionTask) -> tuple[str, ...]:
    return (
        task.task_id,
        GROUNDTRUTH_CANARY,
        RIGHT_CONTEXT_CANARY,
        FULL_TARGET_CANARY,
    )
