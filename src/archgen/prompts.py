"""Prompt construction with an explicit ArchGen intervention boundary."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .types import ArchGenMode, CandidateScope, CompletionTask, EvidenceFragment

_LANGUAGE_FENCE = re.compile(
    r"```(?:python|py|java|code)?[ \t]*\r?\n(?P<code>.*?)(?:\r?\n```|```)",
    re.IGNORECASE | re.DOTALL,
)


def _language_name(language: str) -> str:
    return "Python" if language == "python" else "Java"


def _output_contract(language: str) -> str:
    return (
        f"Return only the {_language_name(language)} code that continues at <CURSOR>. "
        "Do not use Markdown fences, explanations, or repeat the prefix."
    )


def build_zero_shot_prompt(task: CompletionTask) -> str:
    """The raw task prefix is the only repository content in this prompt."""

    return (
        f"Complete the following {_language_name(task.language)} code at <CURSOR>.\n"
        f"{_output_contract(task.language)}\n\n"
        f'<PREFIX path="{task.file_path}">\n{task.prefix}\n<CURSOR>\n</PREFIX>'
    )


def build_draft_prompt(task: CompletionTask) -> str:
    """InferCom's draft request; intentionally architecture-agnostic."""

    return (
        "Produce a short draft completion to help retrieve relevant APIs.\n"
        f"{_output_contract(task.language)}\n\n"
        f'<PREFIX path="{task.file_path}">\n{task.prefix}\n<CURSOR>\n</PREFIX>'
    )


def _architecture_section(scope: CandidateScope | None) -> str:
    # Scope-only and scope-intent are scientific intervention boundaries: even
    # when intent affected retrieval, no architecture/intent text reaches the
    # final generator.
    if scope is None or scope.mode is not ArchGenMode.FULL_ARCHGEN:
        return ""
    lines = ["<ARCHGEN>"]
    if scope.current_module_id:
        lines.append(f"current_module: {scope.current_module_id}")
    if scope.intent:
        lines.append(f"intent: {scope.intent}")
    current = next(
        (module for module in scope.modules if module.module_id == scope.current_module_id or module.is_current),
        None,
    )
    if current is not None and current.summary.strip():
        lines.append(f"current_module_summary: {current.summary.strip()}")
    lines.append("</ARCHGEN>")
    return "\n".join(lines)


def _evidence_section(evidence: Sequence[EvidenceFragment]) -> str:
    if not evidence:
        return ""
    blocks: list[str] = ["<RETRIEVED_CONTEXT>"]
    for rank, fragment in enumerate(evidence, start=1):
        blocks.extend(
            (
                f'<EVIDENCE rank="{rank}" path="{fragment.path}" '
                f'lines="{fragment.start_line}-{fragment.end_line or fragment.start_line}">',
                fragment.content,
                "</EVIDENCE>",
            )
        )
    blocks.append("</RETRIEVED_CONTEXT>")
    return "\n".join(blocks)


def build_completion_prompt(
    task: CompletionTask,
    evidence: Sequence[EvidenceFragment],
    *,
    scope: CandidateScope | None = None,
) -> str:
    """Build a final prompt without evaluator-only fields.

    Callers pass ``scope`` only for an ``+ArchGen`` method.  This keeps baseline
    prompts architecture-agnostic even if a runner carries a scope alongside
    every task.
    """

    sections = [
        f"Complete the following {_language_name(task.language)} code at <CURSOR>.",
        _output_contract(task.language),
    ]
    architecture = _architecture_section(scope)
    if architecture:
        sections.append(architecture)
    context = _evidence_section(evidence)
    if context:
        sections.append(context)
    sections.append(f'<PREFIX path="{task.file_path}">\n{task.prefix}\n<CURSOR>\n</PREFIX>')
    return "\n\n".join(sections)


def postprocess_code_only(response: str) -> str:
    """Normalize common model wrappers while preserving code indentation."""

    if not response:
        return ""
    fenced = _LANGUAGE_FENCE.search(response)
    if fenced:
        return fenced.group("code").strip("\r\n")
    text = response.strip("\r\n")
    # Some providers prepend a terse label despite the output contract.  Only
    # remove an unambiguous label; free-form text could itself be valid code.
    first, separator, rest = text.partition("\n")
    if separator and first.strip().lower().rstrip(":") in {
        "answer",
        "completion",
        "code",
        "here is the code",
        "here's the code",
    }:
        text = rest
    if text.endswith("```"):
        text = text[:-3].rstrip("\r\n")
    return text
