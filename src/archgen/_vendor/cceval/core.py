# Copyright Amazon.com, Inc. or its affiliates. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License").
#
# MODIFIED for ArchGen: this file contains only the evaluation-time semantic
# subset of cceval scripts/eval_utils.py and scripts/eval_metric.py at the
# pinned commit below. Heavy generation-only dependencies were removed and
# RegexpTokenizer(r"\w+") was replaced by its equivalent ``re.findall``.
# The unmodified upstream files, LICENSE, NOTICE, and exact hashes are retained
# under vendor/cceval/.

"""Executable subset of the pinned CrossCodeEval evaluator."""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass
from typing import Any

from fuzzywuzzy import fuzz

COMMIT = "40c68d2b7ca2a8eae95d901ac80e6a540a84a53d"

IDENTIFIER_REGEX = re.compile(r"[_a-zA-Z][_a-zA-Z0-9]*")
STRING_PATTERN = r'"([^"\\]*(\\.[^"\\]*)*)"|\'([^\'\\]*(\\.[^\'\\]*)*)\''

_JAVA_KEYWORDS = frozenset(
    {
        "abstract",
        "assert",
        "boolean",
        "break",
        "byte",
        "case",
        "catch",
        "char",
        "class",
        "const",
        "continue",
        "default",
        "do",
        "double",
        "else",
        "enum",
        "extends",
        "final",
        "finally",
        "float",
        "for",
        "goto",
        "if",
        "implements",
        "import",
        "instanceof",
        "int",
        "interface",
        "long",
        "native",
        "new",
        "package",
        "private",
        "protected",
        "public",
        "return",
        "short",
        "static",
        "strictfp",
        "super",
        "switch",
        "synchronized",
        "this",
        "throw",
        "throws",
        "transient",
        "try",
        "void",
        "volatile",
        "while",
        "var",
    }
)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """One sample scored with the official statement-level formulas."""

    prediction: str
    target: str
    exact_match: int
    edit_similarity: float
    id_precision: float
    id_recall: float
    id_f1: float
    predicted_identifiers: tuple[str, ...]
    target_identifiers: tuple[str, ...]


def get_language_keywords(language: str) -> frozenset[str]:
    """Return exactly the keyword sets used by the pinned Python/Java evaluator."""

    normalized = language.lower()
    if normalized == "python":
        return frozenset(item for item in keyword.kwlist if item not in {"True", "False"})
    if normalized == "java":
        return _JAVA_KEYWORDS
    raise ValueError(f"CrossCodeEval ArchGen profile supports Python/Java, got {language!r}")


def cal_edit_sim(references: list[str], hypotheses: list[str]) -> float:
    """Pinned ``cal_edit_sim`` implementation using FuzzyWuzzy ``fuzz.ratio``."""

    total = len(references)
    edit_sim = 0.0
    for prediction, groundtruth in zip(hypotheses, references, strict=False):
        edit_sim += fuzz.ratio(prediction.strip(), groundtruth.strip())
    return edit_sim / total


def extract_identifiers(source_code: str, language: str) -> list[str]:
    """Pinned identifier extraction, preserving duplicates and regex semantics."""

    source_code_without_strings = re.sub(STRING_PATTERN, "", source_code)
    tokens = re.findall(r"\w+", source_code_without_strings)
    keywords = get_language_keywords(language)
    return [token for token in tokens if IDENTIFIER_REGEX.match(token) and token not in keywords]


def get_bracket_lang_statement(completion: str) -> str:
    """Pinned raw first-delimiter scan, including its index-zero truthiness quirk."""

    end_index = None
    for index in range(len(completion)):
        if completion[index] in [";", "}", "{"]:
            end_index = index
            break
    return completion[: end_index + 1] if end_index else completion


def _get_ast(parser: Any, code: str | bytes) -> Any | None:
    if isinstance(code, str):
        code = bytes(code, "utf8")
    try:
        return parser.parse(code)
    except Exception:
        return None


def _is_parse_valid(parser: Any, code: str) -> bool:
    def syntax_error(node: Any) -> bool:
        if node.type == "ERROR":
            return True
        try:
            for child in node.children:
                if syntax_error(child):
                    return True
        except RecursionError:
            return True
        return False

    tree = _get_ast(parser, code)
    return tree is not None and not syntax_error(tree.root_node)


def get_python_one_statement(prompt: str, completion: str, parser: Any) -> str:
    """Pinned incremental parse algorithm, including its EOF behavior."""

    for index in range(len(completion)):
        code = prompt + completion[: index + 1]
        if not _is_parse_valid(parser, code):
            continue
        if completion[index + 1] == "\n":
            return completion[: index + 1].rstrip()
    return completion


def postprocess_code_lines(prompt: str, completion: str, parser: Any, language: str) -> str:
    """Pinned statement post-processing control flow."""

    try:
        if language in ["java", "csharp", "typescript"]:
            return get_bracket_lang_statement(completion)
        if language == "python":
            return get_python_one_statement(prompt, completion, parser)
    except Exception:
        return completion
    raise ValueError(f"CrossCodeEval language is unsupported: {language!r}")


def remove_comments(code: str) -> str:
    """Pinned language-agnostic regex comment removal."""

    code = re.sub(r"#.*", "", code)
    return re.sub(r"//.*", "", code)


def compute_id_match(predicted_ids: list[str], target_ids: list[str]) -> tuple[int, int, int]:
    """Pinned set-based true-positive/false-positive/false-negative counts."""

    predicted = list(set(predicted_ids))
    target = list(set(target_ids))
    true_positives = sum(item in target for item in predicted)
    false_positives = sum(item not in target for item in predicted)
    false_negatives = sum(item not in predicted for item in target)
    return true_positives, false_positives, false_negatives


def score_sample(
    *,
    prompt: str,
    completion: str,
    target: str,
    parser: Any,
    language: str,
    postprocess_prediction: bool = True,
) -> EvaluationResult:
    """Apply the pinned ``process_examples`` and detailed metric formulas."""

    prediction = (
        postprocess_code_lines(prompt, completion, parser, language) if postprocess_prediction else completion.strip()
    )
    prediction = remove_comments(prediction)
    cleaned_target = remove_comments(target)

    predicted_lines = [line.strip() for line in prediction.split("\n") if line.strip()]
    target_lines = [line.strip() for line in cleaned_target.split("\n") if line.strip()]
    exact_match = int(predicted_lines == target_lines)

    predicted_ids = extract_identifiers(prediction, language)
    target_ids = extract_identifiers(cleaned_target, language)
    true_positives, false_positives, false_negatives = compute_id_match(predicted_ids, target_ids)
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    f1_denominator = 2 * true_positives + false_positives + false_negatives

    return EvaluationResult(
        prediction=prediction,
        target=cleaned_target,
        exact_match=exact_match,
        edit_similarity=cal_edit_sim([cleaned_target], [prediction]),
        id_precision=true_positives / precision_denominator if precision_denominator else 0.0,
        id_recall=true_positives / recall_denominator if recall_denominator else 0.0,
        id_f1=2 * true_positives / f1_denominator if f1_denominator else 0.0,
        predicted_identifiers=tuple(predicted_ids),
        target_identifiers=tuple(target_ids),
    )
