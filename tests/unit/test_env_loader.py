from __future__ import annotations

import importlib.util
import stat
import tempfile
import unittest
from pathlib import Path


def _load_parser():
    script = Path(__file__).resolve().parents[2] / "scripts" / "exec_with_deepseek_env.py"
    spec = importlib.util.spec_from_file_location("exec_with_deepseek_env", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.parse_deepseek_env


def _load_importer():
    script = Path(__file__).resolve().parents[2] / "scripts" / "import_deepseek_env.py"
    spec = importlib.util.spec_from_file_location("import_deepseek_env", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EnvLoaderTests(unittest.TestCase):
    def test_parses_one_literal_key_without_shell_evaluation(self) -> None:
        parse = _load_parser()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / ".env"
            path.write_text(
                "# local secret\nexport DEEPSEEK_API_" + "KEY='sk-safe_123'\n",
                encoding="utf-8",
            )
            self.assertEqual(parse(path), "sk-safe_123")

    def test_rejects_extra_keys_and_executable_syntax(self) -> None:
        parse = _load_parser()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / ".env"
            for content in (
                "DEEPSEEK_API_KEY=sk-safe\nOTHER=value\n",
                "DEEPSEEK_API_KEY=$(touch should-not-exist)\n",
                "DEEPSEEK_API_KEY=`touch should-not-exist`\n",
                "DEEPSEEK_API_KEY=\n",
            ):
                with self.subTest(content=content), self.assertRaises(ValueError):
                    path.write_text(content, encoding="utf-8")
                    parse(path)

    def test_imports_only_deepseek_from_legacy_env_with_private_permissions(self) -> None:
        importer = _load_importer()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "legacy.env"
            destination = root / ".env"
            source.write_text(
                "ARK_API_KEY=old-ark\n"
                "ARK_BASE_URL=https://unused.invalid\n"
                "DEEPSEEK_API_KEY='test'\n",
                encoding="utf-8",
            )
            secret = importer.extract_deepseek_key(source)
            importer.write_deepseek_env(destination, secret)
            self.assertEqual(destination.read_text(encoding="utf-8"), "DEEPSEEK_API_KEY=test\n")
            self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o600)

    def test_importer_rejects_duplicate_or_executable_deepseek_values(self) -> None:
        importer = _load_importer()
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "legacy.env"
            for content in (
                "DEEPSEEK_API_KEY=one\nDEEPSEEK_API_KEY=two\n",
                "DEEPSEEK_API_KEY=$(touch nope)\n",
                "ARK_API_KEY=only-old-provider\n",
            ):
                with self.subTest(content=content), self.assertRaises(ValueError):
                    source.write_text(content, encoding="utf-8")
                    importer.extract_deepseek_key(source)

    def test_importer_rejects_extra_assignment_in_managed_destination(self) -> None:
        importer = _load_importer()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / ".env"
            path.write_text("DEEPSEEK_API_KEY=test\nOTHER=value\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "may define"):
                importer.extract_deepseek_key(path, allow_other_assignments=False)


if __name__ == "__main__":
    unittest.main()
