from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "fetch_external_assets.py"


def _load_script():  # type: ignore[no-untyped-def]
    specification = importlib.util.spec_from_file_location("archgen_fetch_external_assets_test", SCRIPT)
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _git(root: Path, *arguments: str, capture: bool = False) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=True,
        capture_output=capture,
        text=True,
        encoding="utf-8",
    )
    return completed.stdout.strip() if capture else ""


def _source_fixture(tmp_path: Path, module, *, name: str = "ReACC"):  # type: ignore[no-untyped-def]
    project = tmp_path / "project"
    target = project / "utils" / "source"
    target.mkdir(parents=True)
    _git(target, "init", "--quiet")
    _git(target, "config", "user.email", "fixture@example.invalid")
    _git(target, "config", "user.name", "Fixture")
    (target / "tracked.txt").write_text("locked\n", encoding="utf-8")
    _git(target, "add", "tracked.txt")
    _git(target, "commit", "--quiet", "-m", "fixture")
    origin = "https://example.invalid/upstream.git"
    _git(target, "remote", "add", "origin", origin)
    commit = _git(target, "rev-parse", "HEAD", capture=True)
    archive = subprocess.run(
        ["git", "-C", str(target), "archive", "--format=tar", commit],
        check=True,
        capture_output=True,
    ).stdout
    module.ROOT = project
    return (
        {
            "name": name,
            "local_path": "utils/source",
            "repo": origin,
            "commit": commit,
            "checksum": hashlib.sha256(archive).hexdigest(),
        },
        target,
    )


def _git_identity(target: Path) -> tuple[tuple[str, int, int, str], ...]:
    rows: list[tuple[str, int, int, str]] = []
    for path in sorted((target / ".git").rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        stat = path.stat()
        rows.append(
            (
                path.relative_to(target).as_posix(),
                stat.st_mode,
                stat.st_mtime_ns,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    return tuple(rows)


def test_lock_rejects_duplicate_entry_names_and_json_keys() -> None:
    module = _load_script()
    payload = {"sources": [{"name": "ReACC"}, {"name": "ReACC"}]}
    with pytest.raises(module.BootstrapError, match="duplicate name"):
        module._locked_entries(payload, "sources", ("ReACC",))

    with pytest.raises(module.BootstrapError, match="duplicate key"):
        module._unique_json_object([("sources", []), ("sources", [])])


def test_subprocess_environment_removes_provider_credentials(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    module = _load_script()
    for name in (
        "DEEPSEEK_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "GITHUB_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
    ):
        monkeypatch.setenv(name, "test")
    monkeypatch.setenv("SAFE_SETTING", "kept")

    environment = module._subprocess_environment()

    assert environment["SAFE_SETTING"] == "kept"
    assert all(name not in environment for name in (
        "DEEPSEEK_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "GITHUB_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
    ))


@pytest.mark.parametrize(
    "raw",
    ("", "/absolute", "../outside", "utils/../../outside", "utils//source", "utils\\source"),
)
def test_lock_paths_must_be_normalized_and_contained(tmp_path: Path, raw: str) -> None:
    module = _load_script()
    module.ROOT = tmp_path / "project"
    module.ROOT.mkdir()
    with pytest.raises(module.BootstrapError, match="normalized project-relative"):
        module._project_path(raw, label="fixture path")


def test_lock_paths_reject_symlink_components_before_external_access(tmp_path: Path) -> None:
    module = _load_script()
    project = tmp_path / "project"
    outside = tmp_path / "outside"
    project.mkdir()
    outside.mkdir()
    (project / "utils").symlink_to(outside, target_is_directory=True)
    module.ROOT = project

    with pytest.raises(module.BootstrapError, match="symbolic links"):
        module._project_path("utils/source", label="source local_path")
    with pytest.raises(module.BootstrapError, match="symbolic links"):
        module._model_root({"name": "model", "path": "utils/model/pytorch_model.bin"})


@pytest.mark.parametrize("state", ("worktree", "index", "untracked"))
def test_source_rejects_dirty_checkout(tmp_path: Path, state: str) -> None:
    module = _load_script()
    spec, target = _source_fixture(tmp_path, module)
    if state == "worktree":
        (target / "tracked.txt").write_text("changed\n", encoding="utf-8")
    elif state == "index":
        (target / "tracked.txt").write_text("staged\n", encoding="utf-8")
        _git(target, "add", "tracked.txt")
    else:
        (target / "untracked.txt").write_text("unexpected\n", encoding="utf-8")

    with pytest.raises(module.BootstrapError, match="tracked, index, or unexpected untracked"):
        module._verify_source(spec, verify_only=True)


def test_enre_java_allows_only_the_separately_locked_untracked_jar(tmp_path: Path) -> None:
    module = _load_script()
    spec, target = _source_fixture(tmp_path, module, name="ENRE-Java")
    (target / "enre_java.jar").write_bytes(b"separately checksum-locked release")

    module._verify_source(spec, verify_only=True)

    (target / "other.bin").write_bytes(b"not locked")
    with pytest.raises(module.BootstrapError, match="unexpected untracked"):
        module._verify_source(spec, verify_only=True)


@pytest.mark.parametrize(
    ("relative", "content"),
    (
        ("shadow.py", b"raise RuntimeError('injected')\n"),
        ("native.so", b"not-a-real-extension-module"),
        ("launcher", b"#!/bin/sh\nexit 1\n"),
    ),
)
def test_source_rejects_ignored_executable_pollution(
    tmp_path: Path,
    relative: str,
    content: bytes,
) -> None:
    module = _load_script()
    spec, target = _source_fixture(tmp_path, module)
    (target / ".git" / "info" / "exclude").write_text(relative + "\n", encoding="utf-8")
    polluted = target / relative
    polluted.write_bytes(content)
    if relative == "launcher":
        polluted.chmod(0o755)

    with pytest.raises(module.BootstrapError, match="ignored executable pollution"):
        module._verify_source(spec, verify_only=True)


def test_source_allows_ignored_model_resources_and_interpreter_caches(tmp_path: Path) -> None:
    module = _load_script()
    spec, target = _source_fixture(tmp_path, module)
    (target / ".git" / "info" / "exclude").write_text(
        "checkpoints/\n__pycache__/\n",
        encoding="utf-8",
    )
    checkpoint = target / "checkpoints"
    checkpoint.mkdir()
    (checkpoint / "weights.safetensors").write_bytes(b"locked elsewhere")
    (checkpoint / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    cache = target / "__pycache__"
    cache.mkdir()
    (cache / "tracked.cpython-312.pyc").write_bytes(b"ordinary interpreter cache")

    module._verify_source(spec, verify_only=True)


def test_source_rejects_ignored_checkout_escaping_symlink(tmp_path: Path) -> None:
    module = _load_script()
    spec, target = _source_fixture(tmp_path, module)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")
    (target / ".git" / "info" / "exclude").write_text("escape\n", encoding="utf-8")
    (target / "escape").symlink_to(outside)

    with pytest.raises(module.BootstrapError, match="escaping symbolic link"):
        module._verify_source(spec, verify_only=True)


def test_verify_only_git_commands_are_offline_and_do_not_refresh_index(
    tmp_path: Path,
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    module = _load_script()
    spec, target = _source_fixture(tmp_path, module)
    before = _git_identity(target)
    real_popen = subprocess.Popen
    commands: list[list[str]] = []

    def guarded_popen(arguments, *args, **kwargs):  # type: ignore[no-untyped-def]
        command = [str(value) for value in arguments]
        if command and command[0] == "git":
            commands.append(command)
            environment = kwargs["env"]
            assert environment["GIT_NO_LAZY_FETCH"] == "1"
            assert environment["GIT_OPTIONAL_LOCKS"] == "0"
            assert environment["GIT_TERMINAL_PROMPT"] == "0"
            assert environment["GIT_ALLOW_PROTOCOL"] == ""
            assert "protocol.allow=never" in command
        return real_popen(arguments, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", guarded_popen)
    module._verify_source(spec, verify_only=True)

    assert commands
    assert any("archive" in command for command in commands)
    assert _git_identity(target) == before


def test_verify_only_fails_closed_on_missing_partial_clone_objects(tmp_path: Path) -> None:
    module = _load_script()
    author = tmp_path / "author"
    author.mkdir()
    _git(author, "init", "--quiet")
    _git(author, "config", "user.email", "fixture@example.invalid")
    _git(author, "config", "user.name", "Fixture")
    (author / "kept").mkdir()
    (author / "omitted").mkdir()
    (author / "kept" / "readme.txt").write_text("kept\n", encoding="utf-8")
    (author / "omitted" / "blob.bin").write_bytes(os.urandom(256 * 1024))
    _git(author, "add", ".")
    _git(author, "commit", "--quiet", "-m", "partial fixture")
    commit = _git(author, "rev-parse", "HEAD", capture=True)
    archive = subprocess.run(
        ["git", "-C", str(author), "archive", "--format=tar", commit],
        check=True,
        capture_output=True,
    ).stdout

    remote = tmp_path / "remote.git"
    subprocess.run(["git", "clone", "--quiet", "--bare", str(author), str(remote)], check=True)
    _git(remote, "config", "uploadpack.allowFilter", "true")
    project = tmp_path / "project"
    target = project / "utils" / "source"
    target.parent.mkdir(parents=True)
    origin = remote.resolve().as_uri()
    subprocess.run(
        [
            "git",
            "-c",
            "protocol.file.allow=always",
            "clone",
            "--quiet",
            "--filter=blob:none",
            "--sparse",
            origin,
            str(target),
        ],
        check=True,
    )
    _git(target, "sparse-checkout", "set", "kept")
    offline_environment = os.environ.copy()
    offline_environment["GIT_NO_LAZY_FETCH"] = "1"
    missing_before = subprocess.run(
        ["git", "-C", str(target), "rev-list", "--objects", "--missing=print", commit],
        check=True,
        capture_output=True,
        text=True,
        env=offline_environment,
    ).stdout
    if "?" not in missing_before:
        pytest.skip("local Git did not retain a missing promisor object")

    module.ROOT = project
    spec = {
        "name": "ReACC",
        "local_path": "utils/source",
        "repo": origin,
        "commit": commit,
        "checksum": hashlib.sha256(archive).hexdigest(),
    }
    objects_before = _git_identity(target)
    with pytest.raises(module.BootstrapError, match="git archive failed"):
        module._verify_source(spec, verify_only=True)
    missing_after = subprocess.run(
        ["git", "-C", str(target), "rev-list", "--objects", "--missing=print", commit],
        check=True,
        capture_output=True,
        text=True,
        env=offline_environment,
    ).stdout

    assert missing_after == missing_before
    assert _git_identity(target) == objects_before


def test_model_allowlist_rejects_traversal_and_duplicates() -> None:
    module = _load_script()
    for files in (["../outside"], ["pytorch_model.bin", "pytorch_model.bin"]):
        with pytest.raises(module.BootstrapError):
            module._model_files({"name": "fixture", "files": files})
