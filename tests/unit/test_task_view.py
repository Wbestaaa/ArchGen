from __future__ import annotations

import os
from pathlib import Path

import pytest

from archgen.task_view import SharedSafeRepository, TaskVisibleRepository, repository_revision
from archgen.types import CompletionTask, EvidenceFragment


def _task() -> CompletionTask:
    return CompletionTask(
        task_id="fixture/task",
        repository="fixture",
        language="python",
        file_path="target.py",
        prefix="result = ",
        cursor_prefix="from helper import value\nresult = ",
    )


def test_repository_capability_cannot_read_non_source_or_symlink(tmp_path: Path) -> None:
    (tmp_path / "target.py").write_text("result = forbidden_suffix\n", encoding="utf-8")
    (tmp_path / "helper.py").write_text("value = 1\n", encoding="utf-8")
    (tmp_path / ".env").write_text("PRIVATE_FIXTURE_VALUE\n", encoding="utf-8")
    (tmp_path / "linked.py").symlink_to(tmp_path / ".env")
    base = SharedSafeRepository(
        tmp_path,
        repository="fixture",
        language="python",
        opaque_paths=("target.py",),
    )
    view = TaskVisibleRepository(base, _task())

    assert base.paths() == ("helper.py", "target.py")
    assert view.read_text("target.py") == _task().cursor_prefix
    for repository in (base, view):
        with pytest.raises(FileNotFoundError):
            repository.read_text(".env")
        with pytest.raises(FileNotFoundError):
            repository.read_text("linked.py")


def test_repository_root_symlink_is_rejected(tmp_path: Path) -> None:
    actual = tmp_path / "actual"
    actual.mkdir()
    (actual / "target.py").write_text("result = 1\n", encoding="utf-8")
    linked = tmp_path / "linked-repository"
    linked.symlink_to(actual, target_is_directory=True)

    with pytest.raises(ValueError, match="repository root"):
        SharedSafeRepository(
            linked,
            repository="fixture",
            language="python",
            opaque_paths=("target.py",),
        )


def test_revision_fingerprint_tracks_same_size_source_edit(tmp_path: Path) -> None:
    source = tmp_path / "module.py"
    source.write_text("value = 1\n", encoding="utf-8")
    before_stat = source.stat()
    before = repository_revision(tmp_path, "fixture")
    source.write_text("value = 2\n", encoding="utf-8")
    os.utime(source, ns=(before_stat.st_atime_ns, before_stat.st_mtime_ns))
    after = repository_revision(tmp_path, "fixture")
    assert before.revision != after.revision


def test_shared_revision_never_hashes_opaque_target_content(tmp_path: Path) -> None:
    target = tmp_path / "target.py"
    target.write_text("SECRET_SUFFIX_ONE\n", encoding="utf-8")
    (tmp_path / "helper.py").write_text("value = 1\n", encoding="utf-8")
    base = SharedSafeRepository(
        tmp_path,
        repository="fixture",
        language="python",
        opaque_paths=("target.py",),
    )
    before = base.revision().revision
    target.write_text("DIFFERENT_SECRET_SUFFIX\n", encoding="utf-8")
    after = base.revision().revision
    assert before == after


def test_task_revision_hashes_other_targets_but_not_current_suffix(tmp_path: Path) -> None:
    current = tmp_path / "target.py"
    other = tmp_path / "other_target.py"
    current.write_text("SECRET_CURRENT_ONE\n", encoding="utf-8")
    other.write_text("ordinary = 1\n", encoding="utf-8")
    base = SharedSafeRepository(
        tmp_path,
        repository="fixture",
        language="python",
        opaque_paths=("target.py", "other_target.py"),
    )
    before = TaskVisibleRepository(base, _task()).revision().revision

    current.write_text("SECRET_CURRENT_TWO\n", encoding="utf-8")
    without_current = TaskVisibleRepository(base, _task()).revision().revision
    assert without_current == before

    other.write_text("ordinary = 2\n", encoding="utf-8")
    with_other = TaskVisibleRepository(base, _task()).revision().revision
    assert with_other != before


@pytest.mark.parametrize("repository", ["..", ".", "a/b", "C:", "bad\nname"])
def test_task_repository_must_be_one_safe_component(repository: str) -> None:
    with pytest.raises(ValueError, match="safe path component"):
        CompletionTask(
            task_id="unsafe",
            repository=repository,
            language="python",
            file_path="target.py",
            prefix="",
        )


@pytest.mark.parametrize("path", ["../escape.py", "/absolute.py", "a//b.py", "a/./b.py", "bad\x00.py"])
def test_domain_paths_reject_traversal_and_noncanonical_spellings(path: str) -> None:
    with pytest.raises(ValueError, match="relative and normalized"):
        EvidenceFragment(path=path, content="")
