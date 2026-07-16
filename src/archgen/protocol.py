"""Locked scientific-protocol disclosures shared by runs and reports.

The Python baseline profiles replay upstream algorithms and artifacts, but the
benchmark safety contract deliberately removes information that the historical
implementations could observe after the cursor.  These changes are mandatory,
not optional tuning.  Keeping them in a machine-checked manifest prevents an
``upstream`` fidelity label from hiding the leakage-safe execution boundary.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .config import MethodSpec

SAFETY_PROTOCOL_SCHEMA = "archgen.safety-protocol.v1"

_SHARED_SAFE_VIEW = (
    "evaluation_label_is_evaluator_only",
    "all_benchmark_targets_are_path_only_in_shared_architecture_artifacts",
    "current_target_exposes_prefix_only_in_task_overlay",
    "current_target_shard_is_excluded_before_fine_index_load",
)

_FAMILY_DEVIATIONS: dict[str, tuple[str, ...]] = {
    "reacc": (
        "retrieval_corpus_excludes_current_target_content",
        "retrieval_query_uses_task_visible_prefix_only",
    ),
    "infercom": (
        "function_database_excludes_current_target_content",
        "draft_uer_and_fsr_queries_use_task_visible_prefix_only",
    ),
    "hcp": (
        "suffix_context_and_query_after_cursor_are_removed",
        "dependency_extraction_uses_task_visible_repository_only",
    ),
}


def method_safety_deviations(method_name: str) -> tuple[str, ...]:
    """Return mandatory safety changes for one configured method slug."""

    for family, deviations in _FAMILY_DEVIATIONS.items():
        if method_name == family or method_name == f"{family}_archgen":
            return deviations
    return ()


def safety_protocol_manifest(
    methods: Sequence[MethodSpec],
    *,
    language: str,
) -> dict[str, Any]:
    """Build the exact disclosure sealed into every execution contract."""

    return {
        "schema_version": SAFETY_PROTOCOL_SCHEMA,
        "language": language,
        "shared_safe_view": list(_SHARED_SAFE_VIEW),
        "methods": [
            {
                "name": method.name,
                "profile": method.profile,
                "fidelity": method.fidelity,
                "safety_deviations": list(method_safety_deviations(method.name)),
            }
            for method in methods
        ],
    }


__all__ = [
    "SAFETY_PROTOCOL_SCHEMA",
    "method_safety_deviations",
    "safety_protocol_manifest",
]
