"""Safe ENRE execution and source skeleton fallbacks."""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .enre import parse_enre_relations, structural_skeleton
from .task_view import SharedSafeRepository
from .types import FileRelation


@dataclass(frozen=True, slots=True)
class EnreExecution:
    report_path: Path
    command: tuple[str, ...]
    returncode: int
    stdout_tail: str


def materialize_masked_source(repository: SharedSafeRepository, destination: Path) -> Path:
    """Create an ENRE input tree where every benchmark target is empty."""

    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    for rel in repository.paths():
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if repository.is_opaque(rel):
            target.write_text("", encoding="utf-8")
        else:
            source = repository.root / rel
            shutil.copyfile(source, target, follow_symlinks=False)
    return destination


def run_enre(
    repository: SharedSafeRepository,
    *,
    project_root: Path,
    output_dir: Path,
    python_command: Iterable[str] = ("python", "-m", "enre"),
    java_jar: str = "utils/ENRE-java/enre_java.jar",
    timeout_seconds: float = 1800.0,
) -> EnreExecution:
    """Run ENRE only on a masked source mirror and persist its raw report."""

    output_dir.mkdir(parents=True, exist_ok=False)
    project_name = repository.repository
    if Path(project_name).name != project_name or project_name in {"", ".", ".."}:
        raise ValueError(f"ENRE project name must be one safe path component: {project_name!r}")
    # ENRE-java derives relative file ownership by locating the project name in
    # the input path.  The trailing separator is also required by its path
    # utility.  Python ENRE accepts the same nested layout.
    source = materialize_masked_source(repository, output_dir / "masked-source" / project_name)
    report_dir = output_dir / "report"
    report_dir.mkdir()
    env = os.environ.copy()
    if repository.language == "python":
        tool_root = (project_root / "utils/ENRE-py").resolve()
        env["PYTHONPATH"] = str(tool_root) + os.pathsep + env.get("PYTHONPATH", "")
        command_template = list(python_command)
        if command_template and command_template[0] == "python":
            command_template[0] = sys.executable
        command = [*command_template, str(source), "--cfg", "--cg"]
    else:
        jar = (project_root / java_jar).resolve()
        if not jar.is_file():
            raise FileNotFoundError(jar)
        command = [
            "java",
            "-Xmx8G",
            "-jar",
            str(jar),
            "java",
            str(source) + os.sep,
            project_name,
            "--output",
            "enre_out",
        ]
    completed = subprocess.run(
        command,
        cwd=report_dir,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_seconds,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ENRE failed with exit code {completed.returncode}")
    if repository.language == "java":
        java_candidates = (
            report_dir / f"{project_name}-enre-out" / "enre_out.json",
            report_dir / "enre_out.json",
        )
        report = next((path for path in java_candidates if path.is_file()), java_candidates[0])
        if not report.is_file():
            discovered = sorted(report_dir.rglob("*.json"))
            if not discovered:
                raise FileNotFoundError("Java ENRE did not produce a report")
            report = discovered[0]
    else:
        python_candidates = sorted(report_dir.glob("*-report-enre.json"))
        if not python_candidates:
            python_candidates = sorted(report_dir.rglob("*-report-enre.json"))
        if not python_candidates:
            raise FileNotFoundError("Python ENRE did not produce a report")
        report = python_candidates[0]
    return EnreExecution(
        report_path=report,
        command=tuple(command),
        returncode=completed.returncode,
        stdout_tail="\n".join(completed.stdout.splitlines()[-20:]),
    )


def parse_safe_enre(
    execution: EnreExecution,
    repository: SharedSafeRepository,
) -> tuple[list[FileRelation], dict[str, str]]:
    relations = parse_enre_relations(
        execution.report_path,
        repository_name=repository.repository,
        allowed_paths=repository.paths(),
        opaque_paths=repository.opaque_paths,
    )
    skeletons: dict[str, str] = {}
    for path in repository.paths():
        if repository.is_opaque(path):
            skeletons[path] = repository.path_only_description(path)
        else:
            skeletons[path] = structural_skeleton(
                execution.report_path,
                path,
                repository_name=repository.repository,
                language=repository.language,
                source=repository.read_text(path),
            )
    return relations, skeletons


def safe_source_skeleton(language: str, path: str, source: str) -> str:
    """Body-free deterministic fallback when ENRE is unavailable."""

    return structural_skeleton(
        {"variables": [], "cells": []},
        path,
        language=language,
        source=source,
    )


_JAVA_IMPORT = re.compile(r"^\s*import\s+(?:static\s+)?([\w.*$]+)\s*;", re.MULTILINE)
_JAVA_TYPE = re.compile(r"\b(class|interface|enum|record)\s+([A-Za-z_$][\w$]*)")
_JAVA_METHOD = re.compile(
    r"^(?:\s*(?:public|protected|private|static|final|abstract|synchronized|native)\s+)*"
    r"[\w.$<>\[\], ?]+\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)\s*(?:throws\s+[^\{;]+)?[\{;]",
    re.MULTILINE,
)


def lexical_relations(repository: SharedSafeRepository) -> list[FileRelation]:
    """Safe fallback for smoke fixtures; formal runs should use ENRE."""

    paths = repository.paths()
    by_stem = {Path(path).stem: path for path in paths}
    by_module = {path.rsplit(".", 1)[0].replace("/", "."): path for path in paths}
    counts: dict[tuple[str, str], int] = {}
    for source_path in paths:
        if repository.is_opaque(source_path):
            continue
        source = repository.read_text(source_path)
        targets: set[str] = set()
        if repository.language == "python":
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            names: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names.append(node.module)
            for name in names:
                target = by_module.get(name) or by_stem.get(name.rsplit(".", 1)[-1])
                if target:
                    targets.add(target)
        else:
            for name in _JAVA_IMPORT.findall(source):
                target = by_module.get(name) or by_stem.get(name.rsplit(".", 1)[-1])
                if target:
                    targets.add(target)
        for target in targets:
            if target == source_path or repository.is_opaque(target):
                continue
            counts[(source_path, target)] = counts.get((source_path, target), 0) + 1
    return [FileRelation(source, target, "Import", float(count)) for (source, target), count in sorted(counts.items())]
