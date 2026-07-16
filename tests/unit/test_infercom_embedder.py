from __future__ import annotations

from archgen.config import EmbeddingConfig
from archgen.models import InferComUniXcoderEmbedder


class _Tokenizer:
    cls_token = "<s>"
    sep_token = "</s>"

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return text.split()

    @staticmethod
    def convert_tokens_to_ids(tokens: list[str]) -> list[int]:
        vocabulary = {"<s>": 0, "</s>": 2, "<encoder-only>": 6}
        return [vocabulary.get(token, 10 + index) for index, token in enumerate(tokens)]


def test_infercom_unixcoder_uses_locked_framing_and_identity() -> None:
    embedder = InferComUniXcoderEmbedder(EmbeddingConfig())
    assert embedder.model_id == "microsoft/unixcoder-base:infercom-encoder-only-masked-mean"
    assert embedder._framed_token_ids(_Tokenizer(), "one two three", 6) == [0, 6, 2, 13, 14, 2]
