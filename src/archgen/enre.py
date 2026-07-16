"""ENRE adapters that roll entity relations up to original directed files."""

from __future__ import annotations

import ast
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .task_view import normalize_repository_path
from .types import FileRelation

DEFAULT_RELATIONS = frozenset({"Import", "Inherit", "Implement", "Contain", "Define", "Use"})
_RELATION_ALIASES = {"usevar": "Use"}
_DECLARATION_ORDER = ("Import", "Class", "Interface", "Enum", "Record", "Function", "Method", "Attribute", "Global")
_JAVA_IMPORT = re.compile(r"^\s*import\s+(?:static\s+)?([\w.*$]+)\s*;", re.MULTILINE)
_JAVA_TYPE = re.compile(
    r"\b(?P<kind>class|interface|enum|record)\s+(?P<name>[A-Za-z_$][\w$]*)"
    r"(?P<tail>\s+(?:extends|implements)\s+[^\{]+)?\s*\{"
)
_JAVA_METHOD = re.compile(
    r"^(?P<indent>[ \t]*)(?:(?:@[\w.$]+(?:\([^\n]*\))?)[ \t]*)*"
    r"(?P<modifiers>(?:(?:public|protected|private|static|final|abstract|synchronized|native|strictfp|default)\s+)*)"
    r"(?P<type_params><[^>{};]+>\s+)?"
    r"(?P<return>[A-Za-z_$][\w.$<>?\[\], &]*)\s+"
    r"(?P<name>[A-Za-z_$][\w$]*)\s*\((?P<parameters>[^)]*)\)"
    r"\s*(?:throws\s+[^\{;]+)?\s*(?:\{|;)",
    re.MULTILINE,
)
_JAVA_NON_DECLARATION_PREFIXES = frozenset(
    {
        "assert",
        "break",
        "case",
        "continue",
        "do",
        "else",
        "for",
        "if",
        "new",
        "return",
        "switch",
        "throw",
        "try",
        "while",
    }
)
DeclarationMap = dict[str, dict[str, str]]


def _path_from_entity(entity: Mapping[str, Any], repository_name: str | None) -> str | None:
    raw = entity.get("File") or entity.get("file") or entity.get("path")
    if not isinstance(raw, str) or not raw.strip():
        return None
    value = raw.replace("\\", "/").strip()
    if repository_name:
        marker = f"{repository_name}/"
        if marker in value:
            value = value.split(marker, 1)[1]
    value = value.lstrip("./")
    try:
        return normalize_repository_path(value)
    except ValueError:
        return None


def parse_enre_relations(
    report: str | Path | Mapping[str, Any],
    *,
    repository_name: str | None = None,
    allowed_paths: Iterable[str] | None = None,
    opaque_paths: Iterable[str] = (),
    relation_types: Iterable[str] = DEFAULT_RELATIONS,
) -> list[FileRelation]:
    """Parse Python or Java ENRE output without losing relation direction.

    Every entity's owning file is resolved before the relation is aggregated.
    Relations touching an opaque benchmark target are deliberately discarded.
    """

    if isinstance(report, (str, Path)):
        data = json.loads(Path(report).read_text(encoding="utf-8"))
    else:
        data = dict(report)
    entities = data.get("variables", data.get("entities", []))
    relations = data.get("cells", data.get("relations", []))
    allowed = None if allowed_paths is None else {normalize_repository_path(p) for p in allowed_paths}
    opaque = {normalize_repository_path(p) for p in opaque_paths}
    accepted = {str(kind).lower(): str(kind) for kind in relation_types}
    for alias, canonical in _RELATION_ALIASES.items():
        if canonical.lower() in accepted:
            accepted[alias] = accepted[canonical.lower()]
    owners: dict[Any, str] = {}
    for entity in entities:
        if not isinstance(entity, Mapping):
            continue
        path = _path_from_entity(entity, repository_name)
        if path is not None:
            owners[entity.get("id")] = path
    counts: Counter[tuple[str, str, str]] = Counter()
    for relation in relations:
        if not isinstance(relation, Mapping):
            continue
        source = owners.get(relation.get("src", relation.get("from")))
        target = owners.get(relation.get("dest", relation.get("to")))
        if not source or not target or source == target:
            continue
        if allowed is not None and (source not in allowed or target not in allowed):
            continue
        if source in opaque or target in opaque:
            continue
        raw_values = relation.get("values")
        values: Mapping[str, Any] = raw_values if isinstance(raw_values, Mapping) else {}

        # Python ENRE stores one kind in ``values.kind``.  Java ENRE stores
        # relation names as keys (for example ``{"Import": 1}``) and may put
        # more than one relation on a cell.  Normalize both formats while
        # retaining their original direction and multiplicity.
        raw_kind = relation.get("type") or values.get("kind") or relation.get("kind")
        if raw_kind is not None:
            canonical_kind = accepted.get(str(raw_kind).lower())
            if canonical_kind is not None:
                counts[(source, target, canonical_kind)] += 1
            continue
        for raw_name, raw_count in values.items():
            canonical_kind = accepted.get(str(raw_name).lower())
            if canonical_kind is None:
                continue
            contribution = int(raw_count) if isinstance(raw_count, (int, float)) else 1
            if contribution > 0:
                counts[(source, target, canonical_kind)] += contribution
    return [
        FileRelation(source=source, target=target, relation_type=kind, count=float(count))
        for (source, target, kind), count in sorted(counts.items())
    ]


def _short_qualified_name(entity: Mapping[str, Any], repository_name: str | None) -> str:
    value = str(entity.get("qualifiedName") or entity.get("name") or entity.get("id") or "?")
    if repository_name and value.startswith(f"{repository_name}."):
        return value[len(repository_name) + 1 :]
    return value


def _entity_name(entity: Mapping[str, Any]) -> str:
    explicit = entity.get("name")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    qualified = str(entity.get("qualifiedName") or "")
    return qualified.rsplit(".", 1)[-1]


def _relation_counts(relation: Mapping[str, Any], accepted: Mapping[str, str]) -> tuple[tuple[str, int], ...]:
    raw_values = relation.get("values")
    values: Mapping[str, Any] = raw_values if isinstance(raw_values, Mapping) else {}
    raw_kind = relation.get("type") or values.get("kind") or relation.get("kind")
    if raw_kind is not None:
        canonical = accepted.get(str(raw_kind).lower())
        return ((canonical, 1),) if canonical is not None else ()
    result: list[tuple[str, int]] = []
    for raw_name, raw_count in values.items():
        canonical = accepted.get(str(raw_name).lower())
        if canonical is None:
            continue
        count = int(raw_count) if isinstance(raw_count, (int, float)) else 1
        if count > 0:
            result.append((canonical, count))
    return tuple(result)


def _annotation(node: ast.expr | None) -> str | None:
    return ast.unparse(node) if node is not None else None


def _python_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    result = f"{prefix}{node.name}({ast.unparse(node.args)})"
    returns = _annotation(node.returns)
    return f"{result} -> {returns}" if returns else result


def _python_target_declarations(source: str) -> DeclarationMap:
    declarations: DeclarationMap = {category: {} for category in _DECLARATION_ORDER}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return declarations

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            statement = ast.unparse(node)
            declarations["Import"].setdefault(statement, statement)
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            declarations["Function"].setdefault(node.name, _python_signature(node))
            continue
        if isinstance(node, ast.ClassDef):
            bases = [ast.unparse(base) for base in node.bases]
            class_signature = node.name + (f"({', '.join(bases)})" if bases else "")
            declarations["Class"].setdefault(node.name, class_signature)
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    key = f"{node.name}.{child.name}"
                    signature = _python_signature(child)
                    declarations["Method"].setdefault(key, f"{node.name}.{signature}")
                    for nested in ast.walk(child):
                        if not isinstance(nested, (ast.Assign, ast.AnnAssign)):
                            continue
                        targets = nested.targets if isinstance(nested, ast.Assign) else [nested.target]
                        annotation = _annotation(nested.annotation) if isinstance(nested, ast.AnnAssign) else None
                        for target in targets:
                            if (
                                isinstance(target, ast.Attribute)
                                and isinstance(target.value, ast.Name)
                                and target.value.id in {"self", "cls"}
                            ):
                                attribute_key = f"{node.name}.{target.attr}"
                                rendered = attribute_key + (f": {annotation}" if annotation else "")
                                declarations["Attribute"].setdefault(attribute_key, rendered)
                elif isinstance(child, (ast.Assign, ast.AnnAssign)):
                    targets = child.targets if isinstance(child, ast.Assign) else [child.target]
                    annotation = _annotation(child.annotation) if isinstance(child, ast.AnnAssign) else None
                    for target in targets:
                        if isinstance(target, ast.Name):
                            key = f"{node.name}.{target.id}"
                            rendered = key + (f": {annotation}" if annotation else "")
                            declarations["Attribute"].setdefault(key, rendered)
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            annotation = _annotation(node.annotation) if isinstance(node, ast.AnnAssign) else None
            for target in targets:
                if isinstance(target, ast.Name):
                    rendered = target.id + (f": {annotation}" if annotation else "")
                    declarations["Global"].setdefault(target.id, rendered)
    return declarations


def _java_target_declarations(source: str) -> DeclarationMap:
    declarations: DeclarationMap = {category: {} for category in _DECLARATION_ORDER}
    for imported in _JAVA_IMPORT.findall(source):
        declarations["Import"].setdefault(imported, imported)
    for match in _JAVA_TYPE.finditer(source):
        category = match.group("kind").title()
        name = match.group("name")
        tail = " ".join((match.group("tail") or "").split())
        declarations[category].setdefault(name, f"{name}{(' ' + tail) if tail else ''}")
    for match in _JAVA_METHOD.finditer(source):
        first_token = match.group(0).lstrip().split(None, 1)[0]
        if first_token in _JAVA_NON_DECLARATION_PREFIXES:
            continue
        modifiers = " ".join(match.group("modifiers").split())
        type_parameters = (match.group("type_params") or "").strip()
        return_type = " ".join(match.group("return").split())
        name = match.group("name")
        parameters = " ".join(match.group("parameters").split())
        signature_prefix = " ".join(part for part in (modifiers, type_parameters) if part)
        rendered = f"{name}({parameters}) -> {return_type}"
        if signature_prefix:
            rendered = f"{signature_prefix} {rendered}"
        # The source offset keeps identical interface/implementation
        # signatures and overloads distinct until ENRE assigns their owner.
        declarations["Method"].setdefault(f"{name}({parameters})@{match.start()}", rendered)
    return declarations


def _source_declarations(language: str | None, source: str | None) -> DeclarationMap:
    if source is None:
        return {category: {} for category in _DECLARATION_ORDER}
    if language == "python":
        return _python_target_declarations(source)
    if language == "java":
        return _java_target_declarations(source)
    return {category: {} for category in _DECLARATION_ORDER}


def _split_parameter_field(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    if not isinstance(raw, str) or not raw.strip():
        return []
    delimiter = "," if "," in raw else None
    return [part.strip() for part in raw.split(delimiter) if part.strip()]


def _java_entity_signature(entity: Mapping[str, Any]) -> str:
    name = _entity_name(entity)
    parameter = entity.get("parameter")
    parameter_map: Mapping[str, Any] = parameter if isinstance(parameter, Mapping) else {}
    types = _split_parameter_field(parameter_map.get("types"))
    names = _split_parameter_field(parameter_map.get("names"))
    parameters = [
        " ".join(part for part in (type_name, names[index] if index < len(names) else "") if part)
        for index, type_name in enumerate(types)
    ]
    if not parameters and names:
        parameters = names
    modifiers = str(entity.get("modifiers") or "").strip()
    rendered = f"{name}({', '.join(parameters)})"
    raw_type = str(entity.get("rawType") or "").strip()
    enhancement = entity.get("enhancement")
    is_constructor = isinstance(enhancement, Mapping) and bool(enhancement.get("isConstructor"))
    if raw_type and not is_constructor:
        rendered += f" -> {raw_type}"
    return f"{modifiers} {rendered}" if modifiers else rendered


def _is_constructor(entity: Mapping[str, Any]) -> bool:
    enhancement = entity.get("enhancement")
    return isinstance(enhancement, Mapping) and bool(enhancement.get("isConstructor"))


def _merge_entity_declarations(
    declarations: DeclarationMap,
    entities: list[Mapping[str, Any]],
    target: str,
    repository_name: str | None,
) -> None:
    by_id = {entity.get("id"): entity for entity in entities}
    java_source_methods = dict(declarations["Method"])
    uses_java_method_metadata = any(
        _path_from_entity(entity, repository_name) == target
        and str(entity.get("category")) == "Method"
        and ("parameter" in entity or "rawType" in entity)
        for entity in entities
    )
    if uses_java_method_metadata:
        # Java ENRE is authoritative for methods: it preserves overloads,
        # parameter types/names, constructors, modifiers and return types.
        declarations["Method"].clear()
    module_names = {
        str(entity.get("qualifiedName") or "")
        for entity in entities
        if _path_from_entity(entity, repository_name) == target and str(entity.get("category")) in {"File", "Module"}
    }
    class_names = {
        str(entity.get("qualifiedName") or "")
        for entity in entities
        if _path_from_entity(entity, repository_name) == target
        and str(entity.get("category")) in {"Class", "Interface", "Enum", "Record"}
    }
    callable_names = {
        str(entity.get("qualifiedName") or "")
        for entity in entities
        if _path_from_entity(entity, repository_name) == target
        and str(entity.get("category")) in {"Function", "Method"}
    }
    for entity in entities:
        if _path_from_entity(entity, repository_name) != target:
            continue
        category = str(entity.get("category") or "")
        name = _entity_name(entity)
        if not name:
            continue
        qualified_name = str(entity.get("qualifiedName") or "")
        if any(
            candidate != qualified_name and qualified_name.startswith(f"{candidate}.") for candidate in callable_names
        ):
            # Nested declarations and locals are implementation details of a
            # callable, not part of the file's architectural skeleton.
            continue
        if category in {"Class", "Interface", "Enum", "Record"}:
            declarations[category].setdefault(name, name)
        elif category == "Function":
            owner_qn = next(
                (
                    candidate
                    for candidate in sorted(class_names, key=len, reverse=True)
                    if qualified_name.startswith(f"{candidate}.")
                ),
                None,
            )
            if owner_qn:
                owner = owner_qn.rsplit(".", 1)[-1]
                declarations["Method"].setdefault(f"{owner}.{name}", f"{owner}.{name}()")
            else:
                declarations["Function"].setdefault(name, f"{name}()")
        elif category == "Method":
            parent = by_id.get(entity.get("parentId"))
            owner = _entity_name(parent) if isinstance(parent, Mapping) else ""
            source_candidates = [
                (key, rendered) for key, rendered in java_source_methods.items() if key.startswith(f"{name}(")
            ]
            if source_candidates:
                source_key, rendered = source_candidates[0]
                java_source_methods.pop(source_key)
                if owner and not _is_constructor(entity):
                    rendered = rendered.replace(f"{name}(", f"{owner}.{name}(", 1)
                key = f"{owner}.{source_key}" if owner else source_key
            else:
                rendered = (
                    _java_entity_signature(entity) if "parameter" in entity or "rawType" in entity else f"{name}()"
                )
                if owner and not _is_constructor(entity):
                    rendered = rendered.replace(f"{name}(", f"{owner}.{name}(", 1)
                key = f"{owner}.{rendered}" if owner else rendered
            declarations["Method"].setdefault(key, rendered)
        elif category in {"Attribute", "Class Attribute"}:
            parent = by_id.get(entity.get("parentId"))
            owner = _entity_name(parent) if isinstance(parent, Mapping) else ""
            qualified = f"{owner}.{name}" if owner else name
            if any(key == name or key.endswith(f".{name}") for key in declarations["Attribute"]):
                continue
            raw_type = str(entity.get("rawType") or "").strip()
            declarations["Attribute"].setdefault(qualified, qualified + (f": {raw_type}" if raw_type else ""))
        elif category == "Variable":
            qualified_name = str(entity.get("qualifiedName") or "")
            parent = by_id.get(entity.get("parentId"))
            parent_qn = str(parent.get("qualifiedName") or "") if isinstance(parent, Mapping) else ""
            if parent_qn in callable_names or any(qualified_name.startswith(f"{value}.") for value in callable_names):
                continue
            if parent_qn in class_names or any(qualified_name.startswith(f"{value}.") for value in class_names):
                output_category = "Attribute"
            elif parent_qn in module_names or any(qualified_name.startswith(f"{value}.") for value in module_names):
                output_category = "Global"
            else:
                continue
            owner = _entity_name(parent) if isinstance(parent, Mapping) else ""
            qualified = f"{owner}.{name}" if output_category == "Attribute" and owner else name
            if any(key == name or key.endswith(f".{name}") for key in declarations[output_category]):
                continue
            raw_type = str(entity.get("rawType") or "").strip()
            declarations[output_category].setdefault(qualified, qualified + (f": {raw_type}" if raw_type else ""))


def _is_structural_relation_entity(
    entity: Mapping[str, Any],
    *,
    by_id: Mapping[Any, Mapping[str, Any]],
    callable_names: frozenset[str],
) -> bool:
    category = str(entity.get("category") or "")
    qualified = str(entity.get("qualifiedName") or "")
    if any(
        callable_name != qualified and qualified.startswith(f"{callable_name}.") for callable_name in callable_names
    ):
        return False
    if category in {
        "File",
        "Module",
        "Package",
        "Class",
        "Interface",
        "Enum",
        "Record",
        "Function",
        "Method",
        "Attribute",
        "Class Attribute",
        "Unresolved Attribute",
    }:
        return True
    if category != "Variable":
        return False
    parent = by_id.get(entity.get("parentId"))
    if isinstance(parent, Mapping) and str(parent.get("category")) in {"Function", "Method"}:
        return False
    return not any(qualified.startswith(f"{callable_name}.") for callable_name in callable_names)


def _truncate_skeleton(lines: list[str], token_budget: int) -> str:
    if token_budget <= 0:
        raise ValueError("token_budget must be positive")
    selected: list[str] = []
    used = 0
    for line in lines:
        line_tokens = len(line.split())
        if selected and used + line_tokens > token_budget:
            break
        if not selected and line_tokens > token_budget:
            return " ".join(line.split()[:token_budget])
        selected.append(line)
        used += line_tokens
    return "\n".join(selected)


def structural_skeleton(
    report: str | Path | Mapping[str, Any],
    file_path: str,
    *,
    repository_name: str | None = None,
    language: str | None = None,
    source: str | None = None,
    token_budget: int = 1200,
) -> str:
    """Produce a stable body-free skeleton from ENRE metadata and declarations.

    ENRE's Java schema contains signatures, while its Python schema does not.
    ``source`` therefore supplies declarations parsed without serializing any
    executable body.  Callers must never pass source for an opaque task file.
    """

    if isinstance(report, (str, Path)):
        data = json.loads(Path(report).read_text(encoding="utf-8"))
    else:
        data = dict(report)
    target = normalize_repository_path(file_path)
    raw_entities = data.get("variables", data.get("entities", []))
    entities = [entity for entity in raw_entities if isinstance(entity, Mapping)]
    declarations = _source_declarations(language, source)
    _merge_entity_declarations(declarations, entities, target, repository_name)

    accepted = {kind.lower(): kind for kind in DEFAULT_RELATIONS}
    for alias, canonical in _RELATION_ALIASES.items():
        accepted[alias] = canonical
    owners = {entity.get("id"): _path_from_entity(entity, repository_name) for entity in entities}
    by_id = {entity.get("id"): entity for entity in entities}
    callable_names = frozenset(
        str(entity.get("qualifiedName") or "")
        for entity in entities
        if str(entity.get("category") or "") in {"Function", "Method"}
    )
    imports: dict[str, str] = declarations["Import"]
    relation_rows: Counter[tuple[str, str, str]] = Counter()
    for relation in data.get("cells", data.get("relations", [])):
        if not isinstance(relation, Mapping):
            continue
        source_id = relation.get("src", relation.get("from"))
        target_id = relation.get("dest", relation.get("to"))
        source_path = owners.get(source_id)
        target_path = owners.get(target_id)
        source_entity = by_id.get(source_id)
        target_entity = by_id.get(target_id)
        if not isinstance(source_entity, Mapping) or not isinstance(target_entity, Mapping):
            continue
        for kind, count in _relation_counts(relation, accepted):
            if kind == "Import" and source_path == target and target_path != target:
                imported = _short_qualified_name(target_entity, repository_name)
                imports.setdefault(imported, imported)
            if (
                source_path == target
                and target_path == target
                and _is_structural_relation_entity(
                    source_entity,
                    by_id=by_id,
                    callable_names=callable_names,
                )
                and _is_structural_relation_entity(
                    target_entity,
                    by_id=by_id,
                    callable_names=callable_names,
                )
            ):
                source_name = _short_qualified_name(source_entity, repository_name)
                target_name = _short_qualified_name(target_entity, repository_name)
                relation_rows[(kind, source_name, target_name)] += count

    lines = [f"Path: {target}"]
    for category in _DECLARATION_ORDER:
        lines.extend(f"{category}: {rendered}" for _, rendered in sorted(declarations[category].items()))
    for (kind, source_name, target_name), count in sorted(relation_rows.items()):
        suffix = f" x{count}" if count > 1 else ""
        lines.append(f"Relation: {source_name} -[{kind}]-> {target_name}{suffix}")
    return _truncate_skeleton(lines, token_budget)
