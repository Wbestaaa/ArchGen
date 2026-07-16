"""CrossCodeEval dataset loaders with a hard label/task capability split."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .types import CompletionTask, EvaluationLabel

_MISSING = object()
_CROSSCODEEVAL_METADATA_KEYS = frozenset(
    {
        "task_id",
        "repository",
        "file",
        "context_start_lineno",
        "groundtruth_start_lineno",
        "right_context_start_lineno",
        "groundtruth_end_lineno",
    }
)
_METHOD_VISIBLE_METADATA_KEYS = frozenset({"context_start_lineno", "groundtruth_start_lineno"})


@dataclass(frozen=True, slots=True)
class DatasetRecord:
    """Runner-owned pair. Only ``task`` may cross the method boundary."""

    task: CompletionTask
    label: EvaluationLabel


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    path: str
    sha256: str
    language: str
    task_count: int
    task_ids: tuple[str, ...]
    repositories: tuple[str, ...]
    cursor_prefix_explicit_tasks: int
    cursor_prefix_query_equivalent_tasks: int
    cursor_prefix_missing_tasks: int


def load_crosscodeeval(
    path: str | Path,
    *,
    language: str,
    task_ids: Iterable[str] | None = None,
    limit: int | None = None,
) -> list[DatasetRecord]:
    selected = frozenset(task_ids or ())
    records: list[DatasetRecord] = []
    seen_task_ids: set[str] = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at line {line_number}") from exc
            metadata = raw.get("metadata")
            if not isinstance(metadata, dict):
                raise ValueError(f"missing metadata at line {line_number}")
            unknown_metadata = sorted(set(metadata) - _CROSSCODEEVAL_METADATA_KEYS)
            if unknown_metadata:
                raise ValueError(
                    f"unsupported CrossCodeEval metadata fields at line {line_number} "
                    f"({len(unknown_metadata)} field(s))"
                )
            task_id = str(metadata.get("task_id", ""))
            if not task_id:
                raise ValueError(f"missing task_id at line {line_number}")
            if task_id in seen_task_ids:
                raise ValueError(f"duplicate task_id {task_id!r} at line {line_number}")
            seen_task_ids.add(task_id)
            if selected and task_id not in selected:
                continue
            safe_metadata = {key: metadata[key] for key in _METHOD_VISIBLE_METADATA_KEYS if key in metadata}
            prompt = raw.get("prompt")
            if not isinstance(prompt, str):
                raise ValueError(f"prompt must be a string at line {line_number}")
            cursor_prefix, cursor_prefix_source = _cursor_prefix(
                raw.get("cursor_prefix", _MISSING), metadata, prompt, line_number
            )
            safe_metadata["archgen_query_prefix_source"] = "prompt"
            safe_metadata["archgen_cursor_prefix_source"] = cursor_prefix_source
            task = CompletionTask(
                task_id=task_id,
                repository=str(metadata.get("repository", "")),
                language=language,
                file_path=str(metadata.get("file", "")),
                prefix=prompt,
                cursor_prefix=cursor_prefix,
                cursor_line=_optional_int(metadata.get("groundtruth_start_lineno")),
                metadata=safe_metadata,
            )
            label = EvaluationLabel(
                groundtruth=str(raw.get("groundtruth", "")),
                right_context=str(raw.get("right_context", "")),
                metadata={
                    "right_context_start_lineno": metadata.get("right_context_start_lineno"),
                },
            )
            records.append(DatasetRecord(task=task, label=label))
            if limit is not None and len(records) >= limit:
                break
    return records


def dataset_manifest(path: str | Path, language: str, records: Iterable[DatasetRecord]) -> DatasetManifest:
    file_path = Path(path)
    digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
    materialized = list(records)
    cursor_sources = [
        str(record.task.metadata.get("archgen_cursor_prefix_source", "missing")) for record in materialized
    ]
    return DatasetManifest(
        path=str(file_path),
        sha256=digest,
        language=language,
        task_count=len(materialized),
        task_ids=tuple(record.task.task_id for record in materialized),
        repositories=tuple(sorted({record.task.repository for record in materialized})),
        cursor_prefix_explicit_tasks=cursor_sources.count("cursor_prefix"),
        cursor_prefix_query_equivalent_tasks=cursor_sources.count("prompt:context_start_lineno=0"),
        cursor_prefix_missing_tasks=sum(source == "missing" for source in cursor_sources),
    )


def benchmark_targets(records: Iterable[DatasetRecord]) -> dict[str, frozenset[str]]:
    targets: dict[str, set[str]] = {}
    for record in records:
        targets.setdefault(record.task.repository, set()).add(record.task.file_path)
    return {repository: frozenset(paths) for repository, paths in targets.items()}


def _optional_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    return int(str(value))


def _cursor_prefix(
    candidate: object,
    metadata: dict[str, object],
    prompt: str,
    line_number: int,
) -> tuple[str | None, str]:
    """Resolve two prefix views without reading the target file or its label."""

    if candidate is not _MISSING:
        if not isinstance(candidate, str):
            raise ValueError(f"cursor_prefix must be a string at line {line_number}")
        if not candidate.endswith(prompt):
            raise ValueError(f"cursor_prefix does not end with prompt at line {line_number}")
        return candidate, "cursor_prefix"
    if _optional_int(metadata.get("context_start_lineno")) == 0:
        # CrossCodeEval's original query already starts at the first source
        # line, so it is also the complete safe cursor prefix.  This inference
        # uses method-visible location metadata only; no target file or label is
        # opened to manufacture a wider context.
        return prompt, "prompt:context_start_lineno=0"
    return None, "missing"
