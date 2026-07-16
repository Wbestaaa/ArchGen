from __future__ import annotations

import importlib.util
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


if __name__ == "__main__":
    unittest.main()
