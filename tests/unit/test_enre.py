from __future__ import annotations

from archgen.enre import parse_enre_relations, structural_skeleton


def test_python_and_java_enre_relation_encodings_roll_up_to_files() -> None:
    entities = [
        {"id": 1, "category": "Method", "File": "repo/src/A.java"},
        {"id": 2, "category": "Variable", "File": "repo/src/B.java"},
    ]
    python_report = {
        "variables": entities,
        "cells": [{"src": 1, "dest": 2, "values": {"kind": "Use"}}],
    }
    java_report = {
        "variables": entities,
        "cells": [{"src": 1, "dest": 2, "values": {"UseVar": 2, "location": {}}}],
    }

    python = parse_enre_relations(
        python_report,
        repository_name="repo",
        allowed_paths=("src/A.java", "src/B.java"),
    )
    java = parse_enre_relations(
        java_report,
        repository_name="repo",
        allowed_paths=("src/A.java", "src/B.java"),
    )
    assert [(item.source, item.target, item.relation_type, item.count) for item in python] == [
        ("src/A.java", "src/B.java", "Use", 1.0)
    ]
    assert [(item.source, item.target, item.relation_type, item.count) for item in java] == [
        ("src/A.java", "src/B.java", "Use", 2.0)
    ]


def test_enre_relations_touching_opaque_targets_are_removed() -> None:
    report = {
        "variables": [
            {"id": 1, "File": "repo/a.py"},
            {"id": 2, "File": "repo/target.py"},
        ],
        "cells": [{"src": 1, "dest": 2, "values": {"kind": "Import"}}],
    }
    assert not parse_enre_relations(
        report,
        repository_name="repo",
        allowed_paths=("a.py", "target.py"),
        opaque_paths=("target.py",),
    )


def test_structural_skeleton_accepts_python_and_java_cell_encodings() -> None:
    report = {
        "variables": [
            {"id": 1, "qualifiedName": "repo.mod", "category": "Module", "File": "repo/mod.py"},
            {"id": 2, "qualifiedName": "repo.mod.Service", "category": "Class", "File": "repo/mod.py"},
            {
                "id": 3,
                "qualifiedName": "repo.mod.Service.run",
                "category": "Function",
                "File": "repo/mod.py",
            },
        ],
        "cells": [
            {"src": 1, "dest": 2, "values": {"kind": "Define"}},
            {"src": 3, "dest": 2, "values": {"UseVar": 2, "location": {}}},
        ],
    }
    source = """class Service:
    def run(self, value: str) -> bool:
        return value == 'METHOD_BODY_CANARY'
"""

    skeleton = structural_skeleton(
        report,
        "mod.py",
        repository_name="repo",
        language="python",
        source=source,
    )

    assert (
        skeleton
        == """Path: mod.py
Class: Service
Method: Service.run(self, value: str) -> bool
Relation: mod -[Define]-> mod.Service
Relation: mod.Service.run -[Use]-> mod.Service x2"""
    )
    assert "METHOD_BODY_CANARY" not in skeleton
