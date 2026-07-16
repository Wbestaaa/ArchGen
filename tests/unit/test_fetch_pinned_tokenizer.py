from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from archgen.artifacts import sha256_resolved_tree


def _load_script():  # type: ignore[no-untyped-def]
    script = Path(__file__).resolve().parents[2] / "scripts" / "fetch_pinned_tokenizer.py"
    spec = importlib.util.spec_from_file_location("fetch_pinned_tokenizer", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixture(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "project"
    snapshot = (
        tmp_path
        / "cache"
        / "models--deepseek-ai--DeepSeek-V4-Pro"
        / "snapshots"
        / "b5968e9190ef611bbf34a7229255be88a0e937c1"
    )
    snapshot.mkdir(parents=True)
    (snapshot / "tokenizer.json").write_text('{"locked":true}\n', encoding="utf-8")
    checksum = sha256_resolved_tree(snapshot, containment_root=snapshot.parent.parent)
    assert checksum is not None
    root.mkdir()
    (root / "third_party.lock.json").write_text(
        json.dumps(
            {
                "locked_local_assets": [
                    {
                        "name": "DeepSeek-V4-Pro-tokenizer-snapshot",
                        "model_id": "deepseek-ai/DeepSeek-V4-Pro",
                        "revision": "b5968e9190ef611bbf34a7229255be88a0e937c1",
                        "resolved_snapshot_checksum": checksum,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return snapshot, checksum


def _tree_identity(root: Path) -> tuple[tuple[str, int, int, str], ...]:
    return tuple(
        (
            path.relative_to(root).as_posix(),
            path.stat().st_mode,
            path.stat().st_mtime_ns,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in sorted(root.rglob("*"))
        if path.is_file()
    )


def test_verify_only_forces_offline_and_loads_absolute_snapshot_without_writes(
    tmp_path: Path,
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    module = _load_script()
    snapshot, _checksum = _fixture(tmp_path)
    module.ROOT = tmp_path / "project"
    calls: dict[str, object] = {}

    def snapshot_download(**kwargs):  # type: ignore[no-untyped-def]
        calls["snapshot"] = kwargs
        assert kwargs["local_files_only"] is True
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
        return snapshot

    class FakeTokenizer:
        @staticmethod
        def from_pretrained(path: str, **kwargs):  # type: ignore[no-untyped-def]
            calls["tokenizer"] = (path, kwargs)
            assert Path(path).is_absolute()
            assert Path(path) == snapshot.resolve()
            assert kwargs == {"local_files_only": True, "trust_remote_code": False}
            return SimpleNamespace(encode=lambda *_args, **_kwargs: [1])

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=FakeTokenizer))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    before = _tree_identity(tmp_path)

    assert module.main(["--verify-only"]) == 0

    assert _tree_identity(tmp_path) == before
    assert calls["snapshot"] == {
        "repo_id": "deepseek-ai/DeepSeek-V4-Pro",
        "revision": "b5968e9190ef611bbf34a7229255be88a0e937c1",
        "local_files_only": True,
    }
    assert "tokenizer" in calls


def test_checksum_is_verified_before_local_tokenizer_load(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    module = _load_script()
    snapshot, _checksum = _fixture(tmp_path)
    module.ROOT = tmp_path / "project"
    lock_path = module.ROOT / "third_party.lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    lock["locked_local_assets"][0]["resolved_snapshot_checksum"] = "0" * 64
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    loaded = False

    def snapshot_download(**kwargs):  # type: ignore[no-untyped-def]
        assert kwargs["local_files_only"] is True
        return snapshot

    class ForbiddenTokenizer:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):  # type: ignore[no-untyped-def]
            nonlocal loaded
            loaded = True
            raise AssertionError("checksum-mismatched content must not be loaded")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=ForbiddenTokenizer))

    assert module.main(["--verify-only"]) == 1
    assert loaded is False


def test_normal_mode_skips_download_when_exact_snapshot_is_local(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    module = _load_script()
    snapshot, _checksum = _fixture(tmp_path)
    module.ROOT = tmp_path / "project"
    calls: list[dict[str, object]] = []

    def snapshot_download(**kwargs):  # type: ignore[no-untyped-def]
        calls.append(kwargs)
        assert kwargs["local_files_only"] is True
        return snapshot

    class FakeTokenizer:
        @staticmethod
        def from_pretrained(*_args, **_kwargs):  # type: ignore[no-untyped-def]
            return SimpleNamespace(encode=lambda *_args, **_kwargs: [1])

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=FakeTokenizer))

    assert module.main([]) == 0
    assert len(calls) == 1
