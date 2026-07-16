"""Golden protocol details transcribed from the three locked baseline trees."""

from __future__ import annotations

from archgen.fine_retrieval import (
    _infercom_queries,
    _java_function_records,
    _python_function_records,
    _quantile,
    chunk_whitespace,
    hybrid_rank,
)


def test_reacc_5d998ff_whitespace_split_and_serialization_golden() -> None:
    # ReACC utils/split_codes.py uses strip().split(), groups 300 tokens, and
    # writes each block with " ".join(...).
    tokens = [f"token_{index}" for index in range(601)]
    text = " \n\t".join(tokens)
    chunks = chunk_whitespace("src/api.py", text, chunk_size=300)
    assert [chunk.normalized_content for chunk in chunks] == [
        " ".join(tokens[:300]),
        " ".join(tokens[300:600]),
        tokens[600],
    ]


def test_reacc_5d998ff_hybrid_uses_returned_union_and_missing_channel_floor() -> None:
    chunks = tuple(
        chunk_whitespace(f"src/{name}.py", f"value = '{name}'", chunk_size=300)[0]
        for name in ("a", "b", "c")
    )
    ranked = hybrid_rank(
        "query",
        chunks,
        dense_scorer=lambda _query, _chunks: (10.0, 1.0, 0.0),
        sparse_scorer=lambda _query, _chunks: (0.0, 9.0, 1.0),
        dense_candidate_limit=1,
        sparse_candidate_limit=1,
    )
    # Each top-only list contributes its minimum returned value to the item
    # missing from the other channel, matching upstream utils/get_res.py.
    assert tuple(chunk.path for chunk, _score in ranked) == ("src/a.py", "src/b.py")
    assert tuple(score for _chunk, score in ranked) == (1009.9, 1009.9)


def test_reacc_upstream_sparse_selector_replays_returned_set_without_resorting_scores() -> None:
    chunks = tuple(
        chunk_whitespace(f"src/{name}.py", f"value = '{name}'", chunk_size=300)[0]
        for name in ("a", "b", "c")
    )
    ranked = hybrid_rank(
        "query",
        chunks,
        dense_scorer=lambda _query, _chunks: (10.0, 1.0, 0.0),
        dense_selector=lambda _query, _chunks, _depth: (0,),
        sparse_scorer=lambda _query, _chunks: (0.0, 9.0, 1.0),
        # The sealed upstream result is c.  A fictional full-score sort would
        # incorrectly choose b and this test would fail.
        sparse_selector=lambda _query, _chunks, _depth: (2,),
        dense_candidate_limit=100,
        sparse_candidate_limit=1000,
    )
    assert tuple(chunk.path for chunk, _score in ranked) == ("src/a.py", "src/c.py")


def test_reacc_upstream_hybrid_tie_preserves_dense_then_sparse_insertion_order() -> None:
    # Official get_res.py inserts dense candidates first, appends sparse-only
    # candidates, then uses Python's stable score-only sort.  Path order must
    # not replace that observable tie rule.
    chunks = tuple(
        chunk_whitespace(path, "value = 1", chunk_size=300)[0]
        for path in ("src/z_dense.py", "src/a_sparse.py")
    )
    ranked = hybrid_rank(
        "query",
        chunks,
        dense_scorer=lambda _query, _chunks: (10.0, 0.0),
        dense_selector=lambda _query, _chunks, _depth: (0,),
        sparse_scorer=lambda _query, _chunks: (0.0, 10.0),
        sparse_selector=lambda _query, _chunks, _depth: (1,),
        dense_candidate_limit=100,
        sparse_candidate_limit=1000,
    )

    assert tuple(chunk.path for chunk, _score in ranked) == (
        "src/z_dense.py",
        "src/a_sparse.py",
    )


def test_infercom_423e8c6_last_line_query_golden() -> None:
    # FuncPromptBuilder concatenates the first nonblank draft line directly to
    # the prompt, then uses that last line for UER and appends later draft lines
    # for FSR.
    assert _infercom_queries("header\nvalue = api(", "\nitem)\n.next()\n") == (
        "value = api(item)",
        "value = api(item)\n.next()",
    )


def test_infercom_423e8c6_python_usage_expression_golden() -> None:
    records = _python_function_records(
        "client.py",
        "class HTTPClient:\n    @staticmethod\n    def request(url: str):\n        return url\n",
    )
    assert len(records) == 1
    assert records[0].usage_examples == (
        "http_client.request(url)",
        "http_client.request()",
        "HTTPClient.request(url)",
        "HTTPClient.request()",
    )
    assert "return url" not in records[0].api_evidence
    assert records[0].body.startswith("def request")
    assert "@staticmethod" not in records[0].body
    assert records[0].start_line == 3
    assert records[0].api_evidence == "class HTTPClient:\n    @staticmethod\n    def request(url: str)"


def test_infercom_decorated_top_level_summary_body_matches_function_node() -> None:
    records = _python_function_records(
        "client.py",
        "@cache\ndef request(url: str):\n    return url\n",
    )
    assert len(records) == 1
    assert records[0].body == "def request(url: str):\n    return url"
    assert records[0].start_line == 2
    assert records[0].end_line == 3
    assert records[0].api_evidence == "def request(url: str)"


def test_infercom_class_evidence_preserves_upstream_empty_decorator_line() -> None:
    records = _python_function_records(
        "client.py",
        "class Client:\n    def request(self, url):\n        return url\n",
    )
    assert len(records) == 1
    assert records[0].api_evidence == "class Client:\n    \n    def request(self, url)"


def test_infercom_423e8c6_java_usage_expression_golden() -> None:
    records = _java_function_records(
        "Client.java",
        "class Client { static String request(String url) { return url; } }",
    )
    assert len(records) == 1
    assert records[0].usage_examples == (
        "client.request(url)",
        "Client.request(url)",
        "String string = client.request(url)",
        "String string = Client.request(url)",
    )
    assert "return url" not in records[0].api_evidence


def test_hcp_b267a7c_top_p_uses_linear_score_quantile() -> None:
    # HCP-Coder AutoRetriever uses np.quantile(scores, 1 - p).
    assert _quantile((0.0, 1.0, 2.0, 3.0), 0.75) == 2.25
