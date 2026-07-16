from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "stage_archgen_scopes.py"


def _module():
    specification = importlib.util.spec_from_file_location("archgen_scope_staging", SCRIPT)
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_scope_replay_publication_repairs_only_exact_resume_window(tmp_path: Path) -> None:
    module = _module()
    output = tmp_path / "scope.json"
    module._publish_exclusive(output, b"sealed\n")
    module._publish_exclusive(output, b"sealed\n")
    assert output.read_bytes() == b"sealed\n"

    with pytest.raises(FileExistsError, match="different"):
        module._publish_exclusive(output, b"changed\n")
    assert output.read_bytes() == b"sealed\n"


def test_scope_replay_publication_rejects_symlink(tmp_path: Path) -> None:
    module = _module()
    real = tmp_path / "real.json"
    real.write_bytes(b"sealed\n")
    link = tmp_path / "scope.json"
    link.symlink_to(real)
    with pytest.raises(FileExistsError, match="different"):
        module._publish_exclusive(link, b"sealed\n")
