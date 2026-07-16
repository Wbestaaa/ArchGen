"""Paper-aligned prompts for offline summaries and task intent."""

from __future__ import annotations

from .types import CompletionTask, ModuleRecord


def file_responsibility_prompt(path: str, skeleton: str) -> str:
    return f"""Role: You are an Expert Software Architect. Analyze a source file's structural skeleton and synthesize its core responsibility.

Structural Context:
- File Path: {path}
- Target Code Skeleton:
{skeleton}

Output EXACTLY ONE comprehensive paragraph in precise English. Focus strictly on WHAT the file does. Do not describe HOW it works and do not mention algorithms or specific entity identifiers."""


def module_responsibility_prompt(summary_input: str) -> str:
    return f"""You are a software architect. Summarize the architectural responsibility of a recovered module in a large code repository.

Module Evidence:
{summary_input}

Write exactly one concise English sentence describing what this module provides. Do not list file names, module IDs, or low-level implementation details."""


def intent_prompt(
    task: CompletionTask,
    current_module: ModuleRecord | None,
    related_modules: tuple[ModuleRecord, ...],
) -> str:
    module_summary = current_module.summary if current_module else "Unavailable"
    dependencies = "\n".join(f"- {module.summary}" for module in related_modules if module.summary) or "- None"
    return f"""You are an expert AI code assistant. Infer the developer's immediate task intent from architectural context and incomplete code.

Project Name: {task.repository}
Module Responsibility: {module_summary}
File Path: {task.file_path}
Most Relevant Structurally Related Modules:
{dependencies}

Incomplete Code:
{task.prefix}

Output one concise task-intent description in English. Do not output code, Markdown, explanations, or backticks. Start directly with an action verb."""


def deterministic_file_responsibility(path: str, skeleton: str) -> str:
    categories: list[str] = []
    for line in skeleton.splitlines():
        if ":" in line and not line.startswith("Path:"):
            category = line.split(":", 1)[0].lower()
            if category not in categories:
                categories.append(category)
    noun = ", ".join(categories[:4]) or "source declarations"
    return f"Provides the {noun} responsibilities associated with {path}."


def deterministic_intent(task: CompletionTask) -> str:
    tail = next((line.strip() for line in reversed(task.prefix.splitlines()) if line.strip()), "the incomplete code")
    tail = tail[:120]
    return f"Complete the behavior implied by {tail}."
