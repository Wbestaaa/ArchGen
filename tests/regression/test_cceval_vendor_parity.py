from __future__ import annotations

import hashlib
import importlib.util
import json
import keyword
import re
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from archgen.evaluation import CCEVAL_COMMIT, score_completion

pytestmark = pytest.mark.regression

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "vendor" / "cceval" / "upstream" / "scripts"


class _RegexpTokenizer:
    """Dependency shim equivalent to NLTK's word-pattern tokenizer."""

    def __init__(self, pattern: str) -> None:
        self.pattern = re.compile(pattern)

    def tokenize(self, value: str) -> list[str]:
        return self.pattern.findall(value)


class _InternationalTokenizer:
    def __call__(self, value: str) -> str:
        return value


def _identity_decorator(*_args: Any, **_kwargs: Any) -> Any:
    def decorate(function: Any) -> Any:
        return function

    return decorate


def _load_module(name: str, path: Path) -> types.ModuleType:
    specification = importlib.util.spec_from_file_location(name, path)
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _load_unmodified_upstream() -> tuple[types.ModuleType, types.ModuleType]:
    """Import the exact snapshot without installing generation-only packages."""

    keyword_module = _load_module(
        "_cceval_keywordlist_exact",
        UPSTREAM / "keywords" / "keywordlist.py",
    )
    keywords_package = types.ModuleType("keywords")

    timeout_module = types.ModuleType("timeout_decorator")
    timeout_module.timeout = _identity_decorator  # type: ignore[attr-defined]

    torch_module = types.ModuleType("torch")
    torch_module.no_grad = _identity_decorator  # type: ignore[attr-defined]
    multiprocessing_module = types.ModuleType("torch.multiprocessing")
    torch_module.multiprocessing = multiprocessing_module  # type: ignore[attr-defined]

    nltk_module = types.ModuleType("nltk")
    nltk_tokenize_module = types.ModuleType("nltk.tokenize")
    nltk_tokenize_module.RegexpTokenizer = _RegexpTokenizer  # type: ignore[attr-defined]
    nltk_module.tokenize = nltk_tokenize_module  # type: ignore[attr-defined]

    sacrebleu_module = types.ModuleType("sacrebleu")
    sacrebleu_tokenizers_module = types.ModuleType("sacrebleu.tokenizers")
    sacrebleu_intl_module = types.ModuleType("sacrebleu.tokenizers.tokenizer_intl")
    sacrebleu_intl_module.TokenizerV14International = _InternationalTokenizer  # type: ignore[attr-defined]

    stubs = {
        "keywords": keywords_package,
        "keywords.keywordlist": keyword_module,
        "timeout_decorator": timeout_module,
        "torch": torch_module,
        "torch.multiprocessing": multiprocessing_module,
        "nltk": nltk_module,
        "nltk.tokenize": nltk_tokenize_module,
        "sacrebleu": sacrebleu_module,
        "sacrebleu.tokenizers": sacrebleu_tokenizers_module,
        "sacrebleu.tokenizers.tokenizer_intl": sacrebleu_intl_module,
    }
    with patch.dict(sys.modules, stubs):
        eval_utils = _load_module("_cceval_eval_utils_exact", UPSTREAM / "eval_utils.py")
        with patch.dict(sys.modules, {**stubs, "eval_utils": eval_utils}):
            eval_metric = _load_module("_cceval_eval_metric_exact", UPSTREAM / "eval_metric.py")
    return eval_utils, eval_metric


def _python_parser() -> Any:
    import tree_sitter_python
    from tree_sitter import Language, Parser

    parser = Parser(Language(tree_sitter_python.language()))
    # Prove this is the real parser path, not a fake or fallback parser.
    tree = parser.parse(b"def f():\n    return value\n")
    assert tree.root_node.type == "module"
    assert not tree.root_node.has_error
    return parser


def _upstream_score(
    eval_utils: types.ModuleType,
    eval_metric: types.ModuleType,
    *,
    language: str,
    prompt: str,
    prediction: str,
    reference: str,
    parser: Any,
) -> tuple[dict[str, float], str, str]:
    eval_metric.parser = parser
    truncated, exact_match = eval_metric.process_examples(
        language,
        (
            {"task_id": "parity", "pred": prediction},
            {"prompt": prompt, "groundtruth": reference},
        ),
    )
    true_positives, false_positives, false_negatives = eval_metric.compute_id_match(
        truncated["pred_ids"],
        truncated["target_ids"],
    )
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    f1_denominator = 2 * true_positives + false_positives + false_negatives
    metrics = {
        "EM": float(exact_match),
        "ES": float(eval_utils.cal_edit_sim([truncated["target"]], [truncated["pred"]])),
        "ID-Precision": true_positives / precision_denominator if precision_denominator else 0.0,
        "ID-Recall": true_positives / recall_denominator if recall_denominator else 0.0,
        "ID-F1": 2 * true_positives / f1_denominator if f1_denominator else 0.0,
    }
    return metrics, truncated["pred"], truncated["target"]


def test_vendored_snapshot_is_the_requested_commit() -> None:
    provenance = (ROOT / "vendor" / "cceval" / "PROVENANCE.md").read_text(encoding="utf-8")
    lock = json.loads((ROOT / "third_party.lock.json").read_text(encoding="utf-8"))
    source = next(item for item in lock["sources"] if item["name"] == "CrossCodeEval-evaluator")
    assert CCEVAL_COMMIT == "40c68d2b7ca2a8eae95d901ac80e6a540a84a53d"
    assert CCEVAL_COMMIT in provenance
    assert source["commit"] == CCEVAL_COMMIT
    assert source["local_path"] is None
    assert source["vendor_path"] == "vendor/cceval"
    for relative_path, expected_hash in source["vendored_files"].items():
        actual_hash = hashlib.sha256((ROOT / "vendor" / "cceval" / relative_path).read_bytes()).hexdigest()
        assert actual_hash == expected_hash
    assert keyword.kwlist  # Ensure the exact keyword helper imported a real stdlib table.


def test_formal_wrapper_loads_real_tree_sitter_without_fallback() -> None:
    result = score_completion(
        "return compute(value)\nignored()\n",
        "return compute(value)",
        "python",
        prefix="def build(value):\n    ",
    )
    assert result.processed_prediction == "return compute(value)"
    assert result.exact_match == 1.0


@pytest.mark.parametrize(
    ("language", "prompt", "prediction", "reference"),
    [
        (
            "python",
            "def build(value):\n    ",
            "return service.compute(value)\nnext_call()\n",
            "return service.compute(value)",
        ),
        (
            "python",
            "def url():\n    ",
            'return "http://host"  # generated\nignored()\n',
            'return "http://host"  # expected',
        ),
        (
            "java",
            "class Demo { int f() { ",
            "return service.compute(value); trailing();",
            "return service.compute(value);",
        ),
        (
            "java",
            "class Demo { int f() { ",
            'call(";"); trailing();',
            'call(";',
        ),
    ],
)
def test_archgen_wrapper_matches_unmodified_official_evaluator_per_sample(
    language: str,
    prompt: str,
    prediction: str,
    reference: str,
) -> None:
    eval_utils, eval_metric = _load_unmodified_upstream()
    parser = _python_parser() if language == "python" else None
    expected, expected_prediction, expected_target = _upstream_score(
        eval_utils,
        eval_metric,
        language=language,
        prompt=prompt,
        prediction=prediction,
        reference=reference,
        parser=parser,
    )
    actual = score_completion(
        prediction,
        reference,
        language,
        prefix=prompt,
        parser=parser,
    )
    assert actual.metrics() == expected
    assert actual.processed_prediction == expected_prediction
    assert actual.processed_reference == expected_target
