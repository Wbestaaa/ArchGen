from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

import archgen.fine_retrieval as fine_retrieval
from archgen.fine_retrieval import FineIndex, FunctionRecord, FunctionShardKey, WhitespaceChunk
from archgen.methods import HCPMethod, InferComMethod, build_method_registry, get_method
from archgen.models import CachingTextEmbedder, ResponseValidationError
from archgen.task_view import SharedSafeRepository, TaskVisibleRepository
from archgen.types import CompletionTask


class _CountingEmbedder:
    model_id = "counting"

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(tuple(texts))
        return [[float(len(text))] for text in texts]


class _InvalidEmbedder:
    model_id = "invalid"

    def __init__(self, vectors: list[list[float]]) -> None:
        self.vectors = vectors

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self.vectors[: len(texts)]


class _MemoryRepository:
    def __init__(self, root: Path, files: dict[str, str], *, target_path: str) -> None:
        self.root = root
        self.files = files
        self.target_path = target_path
        self.reads: list[str] = []

    def paths(self) -> tuple[str, ...]:
        return tuple(sorted(self.files))

    def read_text(self, path: str) -> str:
        self.reads.append(path)
        return self.files[path]


class _AccessTrackingFunctionCache(dict[FunctionShardKey, tuple[FunctionRecord, ...]]):
    def __init__(self) -> None:
        super().__init__()
        self.accesses: list[FunctionShardKey] = []

    def __contains__(self, key: object) -> bool:
        if isinstance(key, tuple) and len(key) == 2:
            self.accesses.append((str(key[0]), str(key[1])))
        return super().__contains__(key)

    def __getitem__(self, key: FunctionShardKey) -> tuple[FunctionRecord, ...]:
        self.accesses.append(key)
        return super().__getitem__(key)


def _task(task_id: str, path: str, prefix: str) -> CompletionTask:
    return CompletionTask(
        task_id=task_id,
        repository="demo",
        file_path=path,
        language="python",
        prefix=prefix,
    )


def test_shared_shards_never_store_current_prefix(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("FULL_A_CANARY\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("FULL_B_CANARY\n", encoding="utf-8")
    base = SharedSafeRepository(
        tmp_path,
        repository="demo",
        language="python",
        opaque_paths=("a.py", "b.py"),
    )
    shared: dict[tuple[str, int], tuple[WhitespaceChunk, ...]] = {}

    first = FineIndex(
        TaskVisibleRepository(base, _task("a", "a.py", "PREFIX_A")),
        shared_shards=shared,
    )
    first.chunks_for(excluded_paths=("a.py",))
    assert ("b.py", 300) in shared
    assert ("a.py", 300) not in shared

    # The prefix overlay is a prompt capability, never a fine-index shard.
    with pytest.raises(ValueError, match="current target source"):
        first.chunks_for(allowed_paths=("a.py",))
    assert ("a.py", 300) not in shared
    assert "a.py" not in first.loaded_paths

    second = FineIndex(
        TaskVisibleRepository(base, _task("b", "b.py", "PREFIX_B")),
        shared_shards=shared,
    )
    second.chunks_for(excluded_paths=("b.py",))
    assert shared[("a.py", 300)][0].content == "FULL_A_CANARY"


def test_caching_embedder_batches_unique_misses() -> None:
    delegate = _CountingEmbedder()
    embedder = CachingTextEmbedder(delegate, batch_size=2)

    assert embedder.embed(("a", "bb", "a")) == [[1.0], [2.0], [1.0]]
    assert delegate.calls == [("a", "bb")]
    assert embedder.embed(("bb", "ccc")) == [[2.0], [3.0]]
    assert delegate.calls == [("a", "bb"), ("ccc",)]
    assert embedder.cached_texts == 3


@pytest.mark.parametrize("vectors", ([[]], [[float("nan")]], [[1.0], [1.0, 2.0]]))
def test_caching_embedder_rejects_invalid_vectors(vectors: list[list[float]]) -> None:
    embedder = CachingTextEmbedder(_InvalidEmbedder(vectors), batch_size=2)
    texts = ("a", "b") if len(vectors) == 2 else ("a",)
    with pytest.raises(ResponseValidationError, match="vector"):
        embedder.embed(texts)


@pytest.mark.parametrize(
    ("language", "target_path", "library_path", "library_source", "qualified_name", "parser_backend"),
    (
        (
            "python",
            "src/target.py",
            "src/api.py",
            "class API:\n    @staticmethod\n    def useful(value: int):\n        return value\n",
            "API.useful",
            "tree-sitter-python",
        ),
        (
            "java",
            "src/Target.java",
            "src/API.java",
            "class API { static int useful(int value) { return value; } }",
            "API.useful",
            "tree-sitter-java",
        ),
    ),
)
def test_function_shards_reuse_parser_results_for_python_and_java(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    language: str,
    target_path: str,
    library_path: str,
    library_source: str,
    qualified_name: str,
    parser_backend: str,
) -> None:
    shared: dict[FunctionShardKey, tuple[FunctionRecord, ...]] = {}
    files = {target_path: "TARGET_CANARY", library_path: library_source}
    parser_name = "_python_function_records" if language == "python" else "_java_function_records"
    original_parser = getattr(fine_retrieval, parser_name)
    parse_calls: list[str] = []

    def counting_parser(path: str, source: str) -> tuple[FunctionRecord, ...]:
        parse_calls.append(path)
        return original_parser(path, source)

    monkeypatch.setattr(fine_retrieval, parser_name, counting_parser)
    first_repository = _MemoryRepository(tmp_path, files, target_path=target_path)
    first = FineIndex.from_repository(first_repository, shared_function_shards=shared)
    warmed = first.prewarm_functions(language=language, target_path=target_path)
    first_records = first.function_records(language=language, target_path=target_path)

    assert warmed == (library_path,)
    assert [record.qualified_name for record in first_records] == [qualified_name]
    assert first_records[0].parser_backend == parser_backend
    assert parse_calls == [library_path]
    assert first_repository.reads == [library_path]

    second_repository = _MemoryRepository(tmp_path, files, target_path=target_path)
    second = FineIndex.from_repository(second_repository, shared_function_shards=shared)
    second_records = second.function_records(language=language, target_path=target_path)

    assert second_records == first_records
    assert parse_calls == [library_path]
    assert second_repository.reads == []


def test_function_prewarm_never_reads_or_cache_hits_target(tmp_path: Path) -> None:
    target_path = "src/target.py"
    library_path = "src/api.py"
    repository = _MemoryRepository(
        tmp_path,
        {
            target_path: "TARGET_BODY_CANARY",
            library_path: "def useful(value):\n    return value\n",
        },
        target_path=target_path,
    )
    shared = _AccessTrackingFunctionCache()
    # Simulate a reusable shard produced when this file was non-target for a
    # different task.  The current task must not even query this key.
    dict.__setitem__(shared, ("python", target_path), ())
    index = FineIndex.from_repository(repository, shared_function_shards=shared)

    assert index.prewarm_functions(
        language="python",
        target_path=target_path,
        allowed_paths=(target_path,),
    ) == ()
    assert shared.accesses == []

    assert index.prewarm_functions(
        language="python",
        target_path=target_path,
        allowed_paths=(target_path, library_path),
    ) == (library_path,)
    assert ("python", target_path) not in shared.accesses
    assert target_path not in repository.reads
    assert index.loaded_function_shards == (("python", library_path),)


def test_infercom_and_hcp_share_function_records_across_trials(tmp_path: Path) -> None:
    target_path = "src/target.py"
    current_task = CompletionTask(
        task_id="cache-task",
        repository="demo",
        file_path=target_path,
        language="python",
        prefix="result = useful(",
        cursor_prefix="result = useful(",
    )
    repository = _MemoryRepository(
        tmp_path,
        {
            target_path: "TARGET_BODY_CANARY",
            "src/api.py": "def useful(value):\n    return value\n",
        },
        target_path=target_path,
    )
    shared: dict[FunctionShardKey, tuple[FunctionRecord, ...]] = {}

    assert InferComMethod(shared_function_shards=shared).retrieve(current_task, repository)
    reads_after_infercom = tuple(repository.reads)
    assert HCPMethod(
        shared_function_shards=shared,
        top_k=1,
        top_p=1.0,
    ).retrieve(current_task, repository)

    assert reads_after_infercom == ("src/api.py",)
    assert tuple(repository.reads) == reads_after_infercom
    assert target_path not in repository.reads


def test_method_factories_forward_shared_function_shards() -> None:
    shared: dict[FunctionShardKey, tuple[FunctionRecord, ...]] = {}
    registry = build_method_registry(shared_function_shards=shared)

    assert all(method.shared_function_shards is shared for method in registry.values())
    assert get_method("hcp", shared_function_shards=shared).shared_function_shards is shared
