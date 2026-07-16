"""Fail-closed leakage checks for model inputs and persisted artifacts."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .types import CompletionTask, EvaluationLabel


class LeakageDetected(RuntimeError):
    pass


def _normalized(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


@dataclass(frozen=True, slots=True)
class LeakageGuard:
    """Evaluator-owned guard; never expose this object to completion methods."""

    task_id: str
    forbidden_fragments: tuple[str, ...]
    canaries: tuple[str, ...] = ()

    @classmethod
    def for_task(
        cls,
        task: CompletionTask,
        label: EvaluationLabel,
        *,
        canaries: Iterable[str] = (),
    ) -> LeakageGuard:
        fragments = [task.task_id, _normalized(label.groundtruth), _normalized(label.right_context)]
        return cls(
            task_id=task.task_id,
            forbidden_fragments=tuple(fragment for fragment in fragments if fragment),
            canaries=tuple(value for value in canaries if value),
        )

    def audit_text(self, value: str, *, location: str) -> None:
        normalized = _normalized(value)
        compact = re.sub(r"\s+", "", value)
        normalized_lines = {_normalized(line) for line in value.splitlines() if _normalized(line)}
        for fragment in self.forbidden_fragments:
            normalized_fragment = _normalized(fragment)
            if not normalized_fragment:
                continue
            # Full statement/suffix/task id checks avoid false positives from
            # ordinary one-token statements. Short unique values belong in the
            # explicit canary set below.
            if len(normalized_fragment) >= 8 and normalized_fragment in normalized:
                raise LeakageDetected(f"forbidden evaluator data found at {location} for {self.task_id}")
            if len(normalized_fragment) < 8 and normalized_fragment in normalized_lines:
                raise LeakageDetected(f"short evaluator statement found at {location} for {self.task_id}")
            fragment_compact = re.sub(r"\s+", "", fragment)
            if len(fragment_compact) >= 12 and fragment_compact in compact:
                raise LeakageDetected(f"normalized evaluator data found at {location} for {self.task_id}")
        for canary in self.canaries:
            normalized_canary = _normalized(canary)
            if len(normalized_canary) < 4:
                raise ValueError("leakage canaries must contain at least four characters")
            if normalized_canary in normalized or re.sub(r"\s+", "", canary) in compact:
                raise LeakageDetected(f"leakage canary found at {location} for {self.task_id}")

    def audit_object(self, value: Any, *, location: str) -> None:
        serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        self.audit_text(serialized, location=location)


def audit_many(guard: LeakageGuard, values: Mapping[str, Any]) -> None:
    for location, value in values.items():
        guard.audit_object(value, location=location)
