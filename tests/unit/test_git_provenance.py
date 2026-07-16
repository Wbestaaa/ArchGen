from __future__ import annotations

import subprocess
from pathlib import Path

from archgen.runner import _verify_formal_git_state


def _git(root: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return completed.stdout.strip()


def _committed_repository(tmp_path: Path) -> Path:
    root = tmp_path / "repository"
    root.mkdir()
    _git(root, "init", "--quiet")
    _git(root, "config", "user.email", "fixture@example.invalid")
    _git(root, "config", "user.name", "Fixture")
    (root / "README.md").write_text("fixture\n", encoding="utf-8")
    _git(root, "add", "README.md")
    _git(root, "commit", "--quiet", "-m", "fixture")
    return root


def test_formal_git_gate_requires_a_real_head_and_exact_repository_root(tmp_path: Path) -> None:
    unborn = tmp_path / "unborn"
    unborn.mkdir()
    _git(unborn, "init", "--quiet")
    assert _verify_formal_git_state(unborn) == [
        "formal execution requires a valid 40-character Git HEAD commit"
    ]

    root = _committed_repository(tmp_path)
    child = root / "child"
    child.mkdir()
    assert _verify_formal_git_state(child) == [
        "formal execution project root must be the committed Git top-level"
    ]


def test_formal_git_gate_rejects_dirty_and_ignored_execution_sources(tmp_path: Path) -> None:
    root = _committed_repository(tmp_path)
    (root / "untracked.txt").write_text("dirty\n", encoding="utf-8")
    assert "formal execution requires a clean, committed Git worktree" in _verify_formal_git_state(root)
    (root / "untracked.txt").unlink()

    (root / ".git" / "info" / "exclude").write_text("src/hidden.py\n", encoding="utf-8")
    hidden = root / "src" / "hidden.py"
    hidden.parent.mkdir()
    hidden.write_text("raise RuntimeError('shadowed source')\n", encoding="utf-8")
    errors = _verify_formal_git_state(root)
    assert any("ignored files that can affect execution" in error for error in errors)
    assert any("src/hidden.py" in error for error in errors)


def test_formal_git_gate_allows_separately_managed_resources_and_caches(tmp_path: Path) -> None:
    root = _committed_repository(tmp_path)
    (root / ".git" / "info" / "exclude").write_text(
        "data/\nutils/\nsrc/package/__pycache__/\nsrc/example.egg-info/\n",
        encoding="utf-8",
    )
    repository = root / "data" / "repositories" / "fixture"
    repository.mkdir(parents=True)
    (repository / "source.py").write_text("external dataset source\n", encoding="utf-8")
    checkpoint = root / "utils" / "checkpoint"
    checkpoint.mkdir(parents=True)
    (checkpoint / "weights.safetensors").write_bytes(b"separately checksum-locked")
    cache = root / "src" / "package" / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "module.cpython-312.pyc").write_bytes(b"ordinary cache")
    metadata = root / "src" / "example.egg-info"
    metadata.mkdir(parents=True)
    (metadata / "PKG-INFO").write_text("generated metadata\n", encoding="utf-8")

    assert _verify_formal_git_state(root) == []
