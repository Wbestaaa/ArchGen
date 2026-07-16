from __future__ import annotations

from archgen.config import TokenizerConfig
from archgen.models import DeepSeekTokenCounter


class _TokenizerWithoutTemplate:
    chat_template = None

    @staticmethod
    def encode(text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return list(range(len(text)))

    @staticmethod
    def apply_chat_template(*args: object, **kwargs: object) -> list[int]:
        raise AssertionError("a missing chat template must not be called")


class _TokenizerWithTemplate(_TokenizerWithoutTemplate):
    chat_template = "usable"

    @staticmethod
    def apply_chat_template(*args: object, **kwargs: object) -> list[int]:
        return [1, 2, 3, 4]


def _counter(tokenizer: object) -> DeepSeekTokenCounter:
    counter = DeepSeekTokenCounter(TokenizerConfig())
    counter._tokenizer = tokenizer
    return counter


def test_chat_counter_uses_exact_body_tokens_when_snapshot_has_no_template() -> None:
    assert _counter(_TokenizerWithoutTemplate()).count_chat_prompt("abc") == 19


def test_chat_counter_prefers_a_usable_pinned_template() -> None:
    assert _counter(_TokenizerWithTemplate()).count_chat_prompt("abc") == 4
