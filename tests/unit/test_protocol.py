from __future__ import annotations

from archgen.config import MethodSpec
from archgen.protocol import SAFETY_PROTOCOL_SCHEMA, method_safety_deviations, safety_protocol_manifest


def test_safety_protocol_discloses_upstream_leakage_safe_changes() -> None:
    methods = (
        MethodSpec(name="zero_shot", profile="task_original_prefix", fidelity="native"),
        MethodSpec(name="reacc", profile="official_python", fidelity="upstream", options={
            "artifact_lock_manifest": "artifacts/lock.json",
            "dense_artifact": "artifacts/dense.json",
            "sparse_artifact": "artifacts/sparse.json",
        }),
        MethodSpec(name="infercom", profile="adapted", fidelity="adapted"),
        MethodSpec(name="hcp", profile="upstream", fidelity="upstream"),
    )
    manifest = safety_protocol_manifest(methods, language="python")

    assert manifest["schema_version"] == SAFETY_PROTOCOL_SCHEMA
    assert "evaluation_label_is_evaluator_only" in manifest["shared_safe_view"]
    by_name = {row["name"]: row for row in manifest["methods"]}
    assert by_name["zero_shot"]["safety_deviations"] == []
    assert "retrieval_query_uses_task_visible_prefix_only" in by_name["reacc"]["safety_deviations"]
    assert "draft_uer_and_fsr_queries_use_task_visible_prefix_only" in by_name["infercom"]["safety_deviations"]
    assert "suffix_context_and_query_after_cursor_are_removed" in by_name["hcp"]["safety_deviations"]


def test_archgen_pair_has_same_baseline_safety_deviations() -> None:
    assert method_safety_deviations("hcp") == method_safety_deviations("hcp_archgen")
