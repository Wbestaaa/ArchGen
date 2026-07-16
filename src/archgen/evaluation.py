"""Pinned CrossCodeEval statement-level evaluation.

The formal profile delegates every semantic transformation and score formula
to the Apache-2.0 vendored runtime subset from amazon-science/cceval commit
``40c68d2b7ca2a8eae95d901ac80e6a540a84a53d``.  The unmodified upstream
sources, license, notice, and provenance are retained under ``vendor/cceval``.

Formal Python statement post-processing requires a working Tree-sitter parser;
formal edit similarity requires FuzzyWuzzy.  Missing or incompatible evaluator
dependencies fail closed instead of changing algorithms.  ``legacy_v0`` is an
explicitly separate compatibility profile for historical local output.
"""

from __future__ import annotations

import hashlib
import importlib
import re
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from typing import Any

from ._vendor import cceval as _official
from ._vendor.cceval import core as _official_core

CCEVAL_COMMIT = _official.COMMIT
CCEVAL_ARCHIVE_SHA256 = "a035c7ad374a2a32e7fb1bc59b3fc8b0e0726b2e82924a71bb8751a7eb787cd0"
CCEVAL_RUNTIME_SHA256 = "54b273bc35b6bcd54b6bc4404776611dfd833a2bc59b859d8af8e9e3e6f15df7"
OFFICIAL_PROFILE = "official_cceval"
LEGACY_PROFILE = "legacy_v0"

_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PARSER_LOCAL = threading.local()


class OfficialEvaluatorUnavailable(RuntimeError):
    """Raised when the pinned evaluator cannot run without changing semantics."""


_VENDORED_HASHES = {
    "LICENSE": "09e8a9bcec8067104652c168685ab0931e7868f9c8284b66f5ae6edae5f1130b",
    "NOTICE": "d4290ed64c2edd0fce1d84e3f9dfb2881240fe534def76b8cd29ed6af683e287",
    "upstream/scripts/eval_utils.py": "d0df8b896fa488daff7ae95a95c9a9ceadeabd2657c246d3c204c3ebfc3d36fe",
    "upstream/scripts/eval_metric.py": "fe1f6ad4fa11a10f062fad4bd97f372909ea2c12a8f2d016c0bb03684b8e3492",
    "upstream/scripts/keywords/keywordlist.py": "5a43ad85db7b7e5476a3bac6ae6d3b6e22d60076b3f37899aa125d254982679d",
    "upstream/scripts/keywords/java.txt": "0a5a99917932b19036c7cc1916018df545da849adde6397a3117e7a2d384d982",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def verify_vendored_evaluator() -> None:
    """Verify exact sources and executable subset before formal scoring."""

    expected_commit = "40c68d2b7ca2a8eae95d901ac80e6a540a84a53d"
    if CCEVAL_COMMIT != expected_commit:
        raise OfficialEvaluatorUnavailable(
            f"vendored CrossCodeEval runtime commit mismatch: {CCEVAL_COMMIT} != {expected_commit}"
        )
    repository_root = Path(__file__).resolve().parents[2]
    vendor_root = repository_root / "vendor" / "cceval"
    for relative_path, expected_hash in _VENDORED_HASHES.items():
        path = vendor_root / relative_path
        if not path.is_file():
            raise OfficialEvaluatorUnavailable(f"vendored CrossCodeEval source is missing: {path}")
        actual_hash = _sha256(path)
        if actual_hash != expected_hash:
            raise OfficialEvaluatorUnavailable(
                f"vendored CrossCodeEval source checksum mismatch for {relative_path}: {actual_hash} != {expected_hash}"
            )
    runtime_path = Path(__file__).resolve().parent / "_vendor" / "cceval" / "core.py"
    actual_runtime_hash = _sha256(runtime_path)
    if actual_runtime_hash != CCEVAL_RUNTIME_SHA256:
        raise OfficialEvaluatorUnavailable(
            f"vendored CrossCodeEval runtime checksum mismatch: {actual_runtime_hash} != {CCEVAL_RUNTIME_SHA256}"
        )


@dataclass(frozen=True, slots=True)
class IdentifierScores:
    """Set-based identifier scores used by the pinned evaluator."""

    precision: float
    recall: float
    f1: float
    predicted: frozenset[str]
    reference: frozenset[str]


@dataclass(frozen=True, slots=True)
class CompletionScores:
    """Metrics for one completion after pinned evaluator normalization."""

    exact_match: float
    edit_similarity: float
    identifier_precision: float
    identifier_recall: float
    identifier_f1: float
    processed_prediction: str
    processed_reference: str
    profile: str = OFFICIAL_PROFILE
    evaluator_commit: str = CCEVAL_COMMIT

    def metrics(self) -> dict[str, float]:
        return {
            "EM": self.exact_match,
            "ES": self.edit_similarity,
            "ID-Precision": self.identifier_precision,
            "ID-Recall": self.identifier_recall,
            "ID-F1": self.identifier_f1,
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            **self.metrics(),
            "processed_prediction": self.processed_prediction,
            "processed_reference": self.processed_reference,
            "metric_profile": self.profile,
            "evaluator_commit": self.evaluator_commit,
            "evaluator_archive_sha256": CCEVAL_ARCHIVE_SHA256,
            "evaluator_runtime_sha256": CCEVAL_RUNTIME_SHA256,
        }


def _language(value: str) -> str:
    normalized = value.strip().lower()
    if normalized in {"py", "python"}:
        return "python"
    if normalized == "java":
        return "java"
    raise ValueError(f"CrossCodeEval ArchGen profile supports Python/Java, got {value!r}")


def _load_tree_sitter_parser(language: str) -> Any:
    """Load the installed grammar or fail closed with an actionable error."""

    grammar_module = "tree_sitter_python" if language == "python" else "tree_sitter_java"
    try:
        from tree_sitter import Language, Parser

        grammar = importlib.import_module(grammar_module)
        language_object = Language(grammar.language())
        try:
            parser = Parser(language_object)
        except TypeError:
            parser = Parser()
            try:
                parser.language = language_object
            except AttributeError as error:
                legacy_setter = getattr(parser, "set_language", None)
                if not callable(legacy_setter):
                    raise TypeError(
                        "Tree-sitter Parser exposes neither language assignment nor set_language"
                    ) from error
                legacy_setter(language_object)
        # Verify the parser now.  A package ABI mismatch must be detected before
        # scoring rather than looking like a valid but unprocessed completion.
        tree = parser.parse(b"pass\n" if language == "python" else b"class A {}")
        if tree is None or getattr(tree, "root_node", None) is None:
            raise RuntimeError("Tree-sitter returned no syntax tree")
        return parser
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise OfficialEvaluatorUnavailable(
            "official_cceval requires compatible tree-sitter, "
            f"{grammar_module}, and their native grammar ABI for {language}: {error}"
        ) from error


def _default_tree_sitter_parser(language: str) -> Any:
    parsers = getattr(_PARSER_LOCAL, "parsers", None)
    if parsers is None:
        parsers = {}
        _PARSER_LOCAL.parsers = parsers
    if language not in parsers:
        parsers[language] = _load_tree_sitter_parser(language)
    return parsers[language]


def postprocess_statement(
    prediction: str,
    language: str,
    *,
    prefix: str = "",
    parser: Any | None = None,
    use_tree_sitter: bool = True,
) -> str:
    """Call the pinned statement post-processor.

    ``use_tree_sitter=False`` remains accepted for Java because the upstream
    Java path is a raw delimiter scan.  Python has no official lexical
    substitute: explicitly disabling Tree-sitter therefore fails closed.
    """

    verify_vendored_evaluator()
    normalized = _language(language)
    completion = str(prediction or "")
    if normalized == "python":
        if parser is None and not use_tree_sitter:
            raise OfficialEvaluatorUnavailable(
                "official_cceval Python post-processing cannot disable Tree-sitter; "
                "set postprocess_prediction=False only for an already-truncated prediction"
            )
        parser = parser if parser is not None else _default_tree_sitter_parser(normalized)
    return _official.postprocess_code_lines(str(prefix or ""), completion, parser, normalized)


def remove_comments(code: str, language: str | None = None) -> str:
    """Call the pinned evaluator's language-agnostic comment regexes."""

    verify_vendored_evaluator()
    if language is not None:
        _language(language)
    return _official.remove_comments(str(code or ""))


def remove_string_literals(code: str, language: str) -> str:
    """Expose the pinned identifier extractor's string-removal transformation."""

    verify_vendored_evaluator()
    _language(language)
    return re.sub(_official_core.STRING_PATTERN, "", str(code or ""))


def normalized_lines(code: str, language: str) -> tuple[str, ...]:
    """Return the exact-match representation from pinned ``process_examples``."""

    cleaned = remove_comments(code, language)
    return tuple(line.strip() for line in cleaned.split("\n") if line.strip())


def fuzzy_ratio(left: str, right: str) -> float:
    """Call pinned FuzzyWuzzy edit similarity on its 0--100 scale."""

    verify_vendored_evaluator()
    return _official.cal_edit_sim([str(right or "")], [str(left or "")])


def extract_identifiers(code: str, language: str) -> frozenset[str]:
    """Call pinned identifier extraction and apply the evaluator's set semantics."""

    verify_vendored_evaluator()
    normalized = _language(language)
    return frozenset(_official.extract_identifiers(str(code or ""), normalized))


def identifier_metrics(prediction: str, reference: str, language: str) -> IdentifierScores:
    """Compute the pinned set-based identifier precision, recall, and F1."""

    normalized = _language(language)
    predicted_list = _official.extract_identifiers(remove_comments(prediction, normalized), normalized)
    reference_list = _official.extract_identifiers(remove_comments(reference, normalized), normalized)
    true_positives, false_positives, false_negatives = _official.compute_id_match(
        predicted_list,
        reference_list,
    )
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    f1_denominator = 2 * true_positives + false_positives + false_negatives
    return IdentifierScores(
        precision=true_positives / precision_denominator if precision_denominator else 0.0,
        recall=true_positives / recall_denominator if recall_denominator else 0.0,
        f1=2 * true_positives / f1_denominator if f1_denominator else 0.0,
        predicted=frozenset(predicted_list),
        reference=frozenset(reference_list),
    )


def score_completion(
    prediction: str,
    reference: str,
    language: str,
    *,
    prefix: str = "",
    postprocess_prediction: bool = True,
    parser: Any | None = None,
    use_tree_sitter: bool = True,
) -> CompletionScores:
    """Evaluate one completion by delegating to the pinned evaluator subset."""

    verify_vendored_evaluator()
    normalized = _language(language)
    selected_parser = parser
    if postprocess_prediction and normalized == "python":
        if selected_parser is None and not use_tree_sitter:
            raise OfficialEvaluatorUnavailable("official_cceval Python post-processing cannot disable Tree-sitter")
        selected_parser = selected_parser if selected_parser is not None else _default_tree_sitter_parser(normalized)
    result = _official.score_sample(
        prompt=str(prefix or ""),
        completion=str(prediction or ""),
        target=str(reference or ""),
        parser=selected_parser,
        language=normalized,
        postprocess_prediction=postprocess_prediction,
    )
    return CompletionScores(
        exact_match=float(result.exact_match),
        edit_similarity=result.edit_similarity,
        identifier_precision=result.id_precision,
        identifier_recall=result.id_recall,
        identifier_f1=result.id_f1,
        processed_prediction=result.prediction,
        processed_reference=result.target,
    )


def evaluate_completion(
    prediction: str,
    reference: str,
    language: str,
    *,
    prefix: str = "",
    postprocess_prediction: bool = True,
    parser: Any | None = None,
    use_tree_sitter: bool = True,
) -> dict[str, float]:
    """Return the pinned evaluator's numeric fields for one completion."""

    return score_completion(
        prediction,
        reference,
        language,
        prefix=prefix,
        postprocess_prediction=postprocess_prediction,
        parser=parser,
        use_tree_sitter=use_tree_sitter,
    ).metrics()


def evaluate_batch(
    samples: Iterable[Mapping[str, Any] | Sequence[str]],
    *,
    language: str | None = None,
    postprocess_prediction: bool = True,
    use_tree_sitter: bool = True,
) -> dict[str, Any]:
    """Score samples and aggregate exactly as pinned ``results.json`` does."""

    rows: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        if isinstance(sample, Mapping):
            prediction = str(sample.get("prediction", ""))
            reference = str(sample.get("reference", sample.get("groundtruth", "")))
            sample_language = str(sample.get("language", language or ""))
            prefix = str(sample.get("prefix", ""))
            task_id = str(sample.get("task_id", index))
        else:
            values = list(sample)
            if len(values) < 2:
                raise ValueError("batch tuple records require prediction and reference")
            prediction, reference = str(values[0]), str(values[1])
            sample_language = str(values[2]) if len(values) > 2 else str(language or "")
            prefix = str(values[3]) if len(values) > 3 else ""
            task_id = str(index)
        metrics = evaluate_completion(
            prediction,
            reference,
            sample_language,
            prefix=prefix,
            postprocess_prediction=postprocess_prediction,
            use_tree_sitter=use_tree_sitter,
        )
        rows.append({"task_id": task_id, **metrics})

    metric_names = ("EM", "ES", "ID-Precision", "ID-Recall", "ID-F1")
    means = {name: fmean(float(row[name]) for row in rows) if rows else 0.0 for name in metric_names}
    aggregate = {name: round(value if name == "ES" else value * 100, 2) for name, value in means.items()}
    return {
        "metric_profile": OFFICIAL_PROFILE,
        "evaluator_commit": CCEVAL_COMMIT,
        "evaluator_archive_sha256": CCEVAL_ARCHIVE_SHA256,
        "evaluator_runtime_sha256": CCEVAL_RUNTIME_SHA256,
        "count": len(rows),
        "metrics": aggregate,
        "sample_means": means,
        "samples": rows,
    }


def _levenshtein_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, lhs in enumerate(left, start=1):
        current = [row]
        for column, rhs in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (lhs != rhs),
                )
            )
        previous = current
    return previous[-1]


def evaluate_completion_legacy_v0(prediction: str, reference: str) -> dict[str, float]:
    """Historical local metric implementation, isolated from formal results."""

    predicted, expected = str(prediction or "").strip(), str(reference or "").strip()
    exact = float(predicted.replace(" ", "") == expected.replace(" ", ""))
    max_length = max(len(predicted), len(expected))
    edit = 1.0 - _levenshtein_distance(predicted, expected) / max_length if max_length else 1.0
    predicted_ids = set(_IDENTIFIER_RE.findall(predicted))
    expected_ids = set(_IDENTIFIER_RE.findall(expected))
    if not predicted_ids and not expected_ids:
        identifier_f1 = 1.0
    elif not predicted_ids or not expected_ids:
        identifier_f1 = 0.0
    else:
        common = predicted_ids & expected_ids
        precision = len(common) / len(predicted_ids)
        recall = len(common) / len(expected_ids)
        identifier_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"EM": exact, "ES": edit, "ID-F1": identifier_f1}


EVALUATION_PROFILES: Mapping[str, Callable[..., dict[str, float]]] = {
    OFFICIAL_PROFILE: evaluate_completion,
    LEGACY_PROFILE: evaluate_completion_legacy_v0,
}

__all__ = [
    "CCEVAL_ARCHIVE_SHA256",
    "CCEVAL_COMMIT",
    "CCEVAL_RUNTIME_SHA256",
    "CompletionScores",
    "EVALUATION_PROFILES",
    "IdentifierScores",
    "LEGACY_PROFILE",
    "OFFICIAL_PROFILE",
    "OfficialEvaluatorUnavailable",
    "evaluate_batch",
    "evaluate_completion",
    "evaluate_completion_legacy_v0",
    "extract_identifiers",
    "fuzzy_ratio",
    "identifier_metrics",
    "normalized_lines",
    "postprocess_statement",
    "remove_comments",
    "remove_string_literals",
    "score_completion",
    "verify_vendored_evaluator",
]
