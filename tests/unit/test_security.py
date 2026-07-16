from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCANNER_PATH = ROOT / "scripts" / "scan_secrets.py"


def _scanner_module():
    spec = importlib.util.spec_from_file_location("archgen_secret_scanner", SCANNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _fixture_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repository"
    root.mkdir()
    _git(root, "init")
    return root


def test_scanner_detects_categories_without_disclosing_values(tmp_path: Path) -> None:
    root = _fixture_repo(tmp_path)
    # Split sensitive-looking fixtures so this test file does not become a
    # finding when the real repository is scanned.
    literal_value = "super" + "-private-value"
    sk_value = "s" + "k-" + ("a" * 24)
    gh_value = "g" + "hp_" + ("b" * 24)
    remote_value = "https://account:" + "password@example.invalid/repository.git"

    (root / "settings.py").write_text(
        "api_" + 'key = "' + literal_value + '"\n' + sk_value + "\n" + gh_value + "\n",
        encoding="utf-8",
    )
    nested_config = root / "vendor" / "component" / ".git" / "config"
    nested_config.parent.mkdir(parents=True)
    nested_config.write_text('[remote "origin"]\n\turl = ' + remote_value + "\n", encoding="utf-8")
    _git(root, "add", "settings.py")

    completed = subprocess.run(
        [sys.executable, str(SCANNER_PATH), "--root", str(root)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 1
    output = completed.stdout.splitlines()
    assert "settings.py:1:literal-api-key" in output
    assert "settings.py:2:token-sk" in output
    assert "settings.py:3:token-github" in output
    assert "vendor/component/.git/config:2:credentialed-remote" in output
    assert completed.stderr == ""
    for secret in (literal_value, sk_value, gh_value, remote_value, "password"):
        assert secret not in completed.stdout
        assert secret not in completed.stderr


def test_scanner_excludes_env_data_models_results_and_runs(tmp_path: Path) -> None:
    scanner = _scanner_module()
    root = _fixture_repo(tmp_path)
    secret_line = "api_" + 'key = "private-fixture-value"\n'
    excluded_files = [
        root / ".env",
        root / "data" / "tasks.jsonl",
        root / "models" / "configuration.json",
        root / "results" / "legacy.json",
        root / "runs" / "request.json",
        root / "checkpoint.pt",
    ]
    for path in excluded_files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secret_line, encoding="utf-8")

    # Force-add ignored paths so the test proves exclusions take priority over
    # the tracked-file list.
    _git(root, "add", "-f", *(str(path.relative_to(root)) for path in excluded_files))

    assert scanner.scan(root) == []


def test_scanner_reports_clean_repo_and_operational_errors(tmp_path: Path) -> None:
    root = _fixture_repo(tmp_path)
    (root / "safe.py").write_text("api_" + 'key = os.environ["DEEPSEEK_API_KEY"]\n', encoding="utf-8")
    _git(root, "add", "safe.py")

    clean = subprocess.run(
        [sys.executable, str(SCANNER_PATH), "--root", str(root)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert clean.returncode == 0
    assert clean.stdout == ""
    assert clean.stderr == ""

    missing = subprocess.run(
        [sys.executable, str(SCANNER_PATH), "--root", str(root / "missing")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert missing.returncode == 2
    assert missing.stdout == ".:0:scan-error\n"
    assert missing.stderr == ""


def test_scanner_includes_untracked_non_ignored_source(tmp_path: Path) -> None:
    scanner = _scanner_module()
    root = _fixture_repo(tmp_path)
    value = "untracked" + "-private-value"
    (root / "new_source.py").write_text("api_" + f'key = "{value}"\n', encoding="utf-8")

    findings = scanner.scan(root)
    assert findings == [("new_source.py", 1, "literal-api-key")]
