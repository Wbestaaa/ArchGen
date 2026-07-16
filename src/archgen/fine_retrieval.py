"""Leakage-safe fine-grained retrieval primitives used by all baselines.

The index is deliberately *lazy*: constructing it records repository paths but
does not read file contents.  Every retrieval function removes the current
target path before asking the index for shards.  Consequently a benchmark
target shard is not merely filtered from results; it is never loaded.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Any

from .protocols import TaskVisibleRepositoryProtocol, TextEmbedder
from .types import EvidenceFragment, MethodFidelity

_TOKEN_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*|\d+(?:\.\d+)?|[^\s]")
_WORD_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*|\d+")
_SIGNATURE_RE = re.compile(
    r"^\s*(?:"
    r"(?:async\s+)?def\s+|class\s+|from\s+\S+\s+import\s+|import\s+|"
    r"(?:public|protected|private|static|final|abstract|synchronized|native|default)\s+|"
    r"package\s+"
    r")"
)

FunctionShardKey = tuple[str, str]


def lexical_tokens(text: str) -> tuple[str, ...]:
    """Return stable, language-agnostic code tokens for retrieval."""

    return tuple(token.lower() for token in _TOKEN_RE.findall(text))


@dataclass(frozen=True, slots=True)
class WhitespaceChunk:
    path: str
    index: int
    content: str
    start_line: int
    end_line: int
    tokens: tuple[str, ...]

    @property
    def normalized_content(self) -> str:
        """Return ReACC's serialized block representation.

        The official splitter writes each 300-token block as one
        whitespace-normalized line.  Other methods retain ``content`` so code
        formatting is not destroyed merely because they share ``FineIndex``.
        """

        return " ".join(re.findall(r"\S+", self.content))

    def as_evidence(
        self,
        *,
        provider: str,
        score: float | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> EvidenceFragment:
        details = {"chunk_index": self.index, **dict(metadata or {})}
        return EvidenceFragment(
            path=self.path,
            content=self.content,
            start_line=self.start_line,
            end_line=self.end_line,
            score=score,
            provider=provider,
            metadata=details,
        )


def chunk_whitespace(path: str, text: str, chunk_size: int = 300) -> tuple[WhitespaceChunk, ...]:
    """Split a file into the 300-whitespace-token blocks used by ReACC.

    Character slices are retained instead of joining tokens, so indentation and
    line breaks remain suitable as model evidence.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    matches = tuple(re.finditer(r"\S+", text))
    chunks: list[WhitespaceChunk] = []
    for chunk_index, offset in enumerate(range(0, len(matches), chunk_size)):
        block = matches[offset : offset + chunk_size]
        start = block[0].start()
        end = block[-1].end()
        content = text[start:end]
        start_line = text.count("\n", 0, start) + 1
        end_line = text.count("\n", 0, end) + 1
        chunks.append(
            WhitespaceChunk(
                path=path,
                index=chunk_index,
                content=content,
                start_line=start_line,
                end_line=end_line,
                tokens=lexical_tokens(content),
            )
        )
    return tuple(chunks)


class FineIndex:
    """A deterministic per-file lazy shard index."""

    def __init__(
        self,
        repository: TaskVisibleRepositoryProtocol,
        *,
        chunk_size: int = 300,
        shared_shards: MutableMapping[tuple[str, int], tuple[WhitespaceChunk, ...]] | None = None,
        shared_function_shards: (
            MutableMapping[FunctionShardKey, tuple[FunctionRecord, ...]] | None
        ) = None,
    ) -> None:
        self.repository = repository
        self.chunk_size = chunk_size
        self.files = tuple(sorted(repository.paths()))
        self._shards: dict[str, tuple[WhitespaceChunk, ...]] = {}
        self._sources: dict[str, str] = {}
        self._shared_shards = shared_shards
        # Function records intentionally remain an in-memory, repository-local
        # cache.  Bodies must never be serialized as an ArchGen artifact.
        self._function_shards: dict[FunctionShardKey, tuple[FunctionRecord, ...]] = {}
        self._shared_function_shards = shared_function_shards

    @classmethod
    def from_repository(
        cls,
        repository: TaskVisibleRepositoryProtocol,
        *,
        chunk_size: int = 300,
        shared_shards: MutableMapping[tuple[str, int], tuple[WhitespaceChunk, ...]] | None = None,
        shared_function_shards: (
            MutableMapping[FunctionShardKey, tuple[FunctionRecord, ...]] | None
        ) = None,
    ) -> FineIndex:
        return cls(
            repository,
            chunk_size=chunk_size,
            shared_shards=shared_shards,
            shared_function_shards=shared_function_shards,
        )

    @property
    def loaded_paths(self) -> tuple[str, ...]:
        """Expose loaded shard names for leakage tests and provenance."""

        return tuple(sorted(self._shards))

    @property
    def loaded_function_shards(self) -> tuple[FunctionShardKey, ...]:
        """Expose task-local function cache keys for safety/provenance tests."""

        return tuple(sorted(self._function_shards))

    def _load(self, path: str) -> tuple[WhitespaceChunk, ...]:
        if path not in self.files:
            return ()
        if path not in self._shards:
            # Fine-grained indexes categorically reject the current target.
            # The prefix overlay is a prompt capability, not an index shard;
            # this prevents both task-local parsing and shared-cache leakage.
            target_path = getattr(self.repository, "target_path", None)
            key = (path, self.chunk_size)
            if path != target_path and self._shared_shards is not None and key in self._shared_shards:
                self._shards[path] = self._shared_shards[key]
            else:
                shard = chunk_whitespace(
                    path,
                    self.source_for(path),
                    self.chunk_size,
                )
                self._shards[path] = shard
                if path != target_path and self._shared_shards is not None:
                    self._shared_shards[key] = shard
        return self._shards[path]

    def source_for(self, path: str) -> str:
        """Load one non-target source file for function-level retrieval.

        This is intentionally stricter than ``repository.read_text``: even an
        accidental caller cannot parse the current benchmark target into an
        InferCom or HCP function database.
        """

        if path not in self.files:
            raise KeyError(path)
        target_path = getattr(self.repository, "target_path", None)
        if path == target_path:
            raise ValueError("the current target source cannot enter a fine-grained index")
        if path not in self._sources:
            self._sources[path] = self.repository.read_text(path)
        return self._sources[path]

    def chunks_for(
        self,
        *,
        allowed_paths: Iterable[str] | None = None,
        excluded_paths: Iterable[str] = (),
    ) -> tuple[WhitespaceChunk, ...]:
        allowed = None if allowed_paths is None else frozenset(allowed_paths)
        excluded = frozenset(excluded_paths)
        selected = (path for path in self.files if path not in excluded and (allowed is None or path in allowed))
        return tuple(chunk for path in selected for chunk in self._load(path))

    def _function_paths(
        self,
        *,
        language: str,
        target_path: str,
        allowed_paths: Iterable[str] | None,
    ) -> tuple[str, ...]:
        language = language.lower()
        if language not in {"python", "java"}:
            raise ValueError(f"unsupported function parser language: {language}")
        repository_target = getattr(self.repository, "target_path", None)
        if repository_target is not None and target_path != repository_target:
            raise ValueError("function prewarm target does not match the task-visible repository")
        allowed = None if allowed_paths is None else frozenset(allowed_paths)
        extensions = (".py", ".pyi") if language == "python" else (".java",)
        # This filtering is deliberately completed before _load_function_shard
        # can inspect either the task-local or shared cache.
        return tuple(
            path
            for path in self.files
            if path != target_path and path.endswith(extensions) and (allowed is None or path in allowed)
        )

    def _load_function_shard(
        self,
        *,
        language: str,
        path: str,
        target_path: str,
    ) -> tuple[FunctionRecord, ...]:
        language = language.lower()
        repository_target = getattr(self.repository, "target_path", None)
        # Reject before constructing or looking up the shared-cache key.  This
        # makes target exclusion a capability boundary, not a result filter.
        if path == target_path or path == repository_target:
            raise ValueError("the current target cannot enter a function index")
        if path not in self.files:
            raise KeyError(path)
        key = (language, path)
        if key in self._function_shards:
            return self._function_shards[key]
        if self._shared_function_shards is not None and key in self._shared_function_shards:
            shard = self._shared_function_shards[key]
        else:
            parser = _python_function_records if language == "python" else _java_function_records
            shard = parser(path, self.source_for(path))
            if self._shared_function_shards is not None:
                self._shared_function_shards[key] = shard
        self._function_shards[key] = shard
        return shard

    def prewarm_functions(
        self,
        *,
        language: str,
        target_path: str,
        allowed_paths: Iterable[str] | None = None,
    ) -> tuple[str, ...]:
        """Parse every eligible non-target function shard into memory.

        The returned paths are stable and contain no source text.  Parsed
        records live only in the supplied repository-local mapping and this
        index instance; callers must not persist that mapping as an artifact.
        """

        paths = self._function_paths(
            language=language,
            target_path=target_path,
            allowed_paths=allowed_paths,
        )
        for path in paths:
            self._load_function_shard(language=language, path=path, target_path=target_path)
        return paths

    def function_records(
        self,
        *,
        language: str,
        target_path: str,
        allowed_paths: Iterable[str] | None = None,
    ) -> tuple[FunctionRecord, ...]:
        """Return cached function records from eligible non-target files."""

        paths = self._function_paths(
            language=language,
            target_path=target_path,
            allowed_paths=allowed_paths,
        )
        return tuple(
            record
            for path in paths
            for record in self._load_function_shard(
                language=language,
                path=path,
                target_path=target_path,
            )
        )


def _deterministic_vector(text: str, dimensions: int = 256) -> list[float]:
    """Local no-API lexical surrogate for dense retrieval smoke tests."""

    vector = [0.0] * dimensions
    for token in lexical_tokens(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dimensions
        sign = -1.0 if digest[4] & 1 else 1.0
        vector[bucket] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    return vector if norm == 0 else [value / norm for value in vector]


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("embedding dimensions do not match")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / (left_norm * right_norm)


def dense_scores(
    query: str,
    chunks: Sequence[WhitespaceChunk],
    embedder: TextEmbedder | None = None,
    *,
    normalize_whitespace: bool = False,
) -> list[float]:
    if not chunks:
        return []
    if embedder is None:
        query_vector = _deterministic_vector(query)
        return [
            _cosine(
                query_vector,
                _deterministic_vector(chunk.normalized_content if normalize_whitespace else chunk.content),
            )
            for chunk in chunks
        ]
    documents = tuple(chunk.normalized_content if normalize_whitespace else chunk.content for chunk in chunks)
    vectors = embedder.embed([query, *documents])
    if len(vectors) != len(chunks) + 1:
        raise ValueError("embedder returned an unexpected vector count")
    return [_cosine(vectors[0], vector) for vector in vectors[1:]]


def bm25_scores(query: str, chunks: Sequence[WhitespaceChunk], *, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Compute standard Okapi BM25 without external service dependencies."""

    if not chunks:
        return []
    query_tokens = lexical_tokens(query)
    documents = [Counter(chunk.tokens) for chunk in chunks]
    lengths = [sum(document.values()) for document in documents]
    average_length = sum(lengths) / len(lengths) if lengths else 0.0
    document_frequency = Counter(token for document in documents for token in document.keys())
    scores: list[float] = []
    for document, length in zip(documents, lengths, strict=True):
        score = 0.0
        for token in query_tokens:
            frequency = document[token]
            if frequency == 0:
                continue
            inverse_frequency = math.log(
                1.0 + (len(documents) - document_frequency[token] + 0.5) / (document_frequency[token] + 0.5)
            )
            denominator = frequency + k1 * (1.0 - b + b * (length / average_length if average_length else 0.0))
            score += inverse_frequency * frequency * (k1 + 1.0) / denominator
        scores.append(score)
    return scores


def hybrid_rank(
    query: str,
    chunks: Sequence[WhitespaceChunk],
    *,
    embedder: TextEmbedder | None = None,
    dense_weight: float = 100.0,
    bm25_weight: float = 1.1,
    normalize_whitespace: bool = False,
    dense_scorer: Callable[[str, Sequence[WhitespaceChunk]], Sequence[float]] | None = None,
    dense_selector: Callable[[str, Sequence[WhitespaceChunk], int], Sequence[int]] | None = None,
    sparse_scorer: Callable[[str, Sequence[WhitespaceChunk]], Sequence[float]] | None = None,
    sparse_selector: Callable[[str, Sequence[WhitespaceChunk], int], Sequence[int]] | None = None,
    dense_candidate_limit: int | None = None,
    sparse_candidate_limit: int | None = None,
) -> tuple[tuple[WhitespaceChunk, float], ...]:
    """Rank chunks with ReACC's returned-list union and weighted formula.

    The upstream dense search returns at most 100 document candidates while
    BEIR returns its own (normally larger) list.  A document missing from one
    list receives that list's minimum returned score, exactly as upstream
    ``utils/get_res.py`` does.  Official selectors replay sealed returned lists;
    when a selector is absent the local adapted/faithful port ranks its own
    complete score vector.
    """

    dense = (
        list(dense_scorer(query, chunks))
        if dense_scorer is not None
        else dense_scores(query, chunks, embedder, normalize_whitespace=normalize_whitespace)
    )
    sparse = list(sparse_scorer(query, chunks)) if sparse_scorer is not None else bm25_scores(query, chunks)
    if len(dense) != len(chunks):
        raise ValueError("dense scorer returned an unexpected score count")
    if len(sparse) != len(chunks):
        raise ValueError("sparse scorer returned an unexpected score count")
    if any(not math.isfinite(value) for value in (*dense, *sparse)):
        raise ValueError("ReACC scorers must return finite values")
    if not chunks:
        return ()

    def returned_indices(scores: Sequence[float], limit: int | None) -> tuple[int, ...]:
        if limit is not None and limit <= 0:
            raise ValueError("candidate limits must be positive")
        ranked_indices = sorted(
            range(len(chunks)),
            key=lambda index: (-scores[index], chunks[index].path, chunks[index].index),
        )
        return tuple(ranked_indices if limit is None else ranked_indices[:limit])

    def selected_indices(
        selector: Callable[[str, Sequence[WhitespaceChunk], int], Sequence[int]],
        limit: int | None,
        channel: str,
    ) -> tuple[int, ...]:
        if limit is None:
            raise ValueError(f"an official {channel} selector requires a candidate limit")
        selected = tuple(selector(query, chunks, limit))
        if (
            not selected
            or len(set(selected)) != len(selected)
            or any(
                isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(chunks)
                for index in selected
            )
        ):
            raise ValueError(f"{channel} selector returned invalid candidate indices")
        return selected

    if dense_selector is not None:
        dense_indices = selected_indices(dense_selector, dense_candidate_limit, "dense")
    else:
        dense_indices = returned_indices(dense, dense_candidate_limit)
    if sparse_selector is not None:
        sparse_indices = selected_indices(sparse_selector, sparse_candidate_limit, "sparse")
    else:
        sparse_indices = returned_indices(sparse, sparse_candidate_limit)
    dense_set = frozenset(dense_indices)
    sparse_set = frozenset(sparse_indices)
    dense_min = min(dense[index] for index in dense_indices)
    sparse_min = min(sparse[index] for index in sparse_indices)
    # Upstream ``get_res.py`` builds an insertion-ordered mapping from dense
    # results first, then appends sparse-only results.  Its score-only Python
    # sort is stable, so a hybrid-score tie retains that channel insertion
    # order.  Never turn the union into an unordered set at this boundary.
    candidate_indices = tuple(dict.fromkeys((*dense_indices, *sparse_indices)))
    ranked = [
        (
            chunks[index],
            dense_weight * (dense[index] if index in dense_set else dense_min)
            + bm25_weight * (sparse[index] if index in sparse_set else sparse_min),
        )
        for index in candidate_indices
    ]
    if dense_selector is not None or sparse_selector is not None:
        ranked.sort(key=lambda item: -item[1])
    else:
        ranked.sort(key=lambda item: (-item[1], item[0].path, item[0].index))
    return tuple(ranked)


def random_all_retrieve(
    index: FineIndex,
    *,
    target_path: str,
    task_id: str,
    seed: int,
    token_budget: int,
    token_counter: Callable[[str], int],
) -> tuple[EvidenceFragment, ...]:
    """Pack a seeded permutation of non-target blocks into a token budget.

    Sampling is without replacement.  Blocks that do not fit are skipped while
    preserving the relative order of every accepted block; the current target
    is excluded before the lazy index loads any shard.
    """

    if token_budget < 0:
        raise ValueError("Random-All token budget cannot be negative")
    chunks = index.chunks_for(excluded_paths=(target_path,))
    if not chunks or token_budget == 0:
        return ()
    # A text seed avoids Python's process-randomized hash and remains stable.
    rng = random.Random(f"archgen-random-all:{seed}:{task_id}")
    permutation = list(chunks)
    rng.shuffle(permutation)
    remaining = token_budget
    selected: list[EvidenceFragment] = []
    for permutation_rank, chunk in enumerate(permutation, start=1):
        block_tokens = token_counter(chunk.content)
        if block_tokens < 0:
            raise ValueError("token counter returned a negative value")
        if block_tokens > remaining:
            continue
        selected.append(
            chunk.as_evidence(
                provider="random_all",
                metadata={
                    "sample_rank": len(selected) + 1,
                    "permutation_rank": permutation_rank,
                    "seed": seed,
                    "block_tokens": block_tokens,
                    "token_budget": token_budget,
                },
            )
        )
        remaining -= block_tokens
        if remaining == 0:
            break
    return tuple(selected)


def reacc_retrieve(
    index: FineIndex,
    *,
    target_path: str,
    query: str,
    allowed_paths: Iterable[str] | None = None,
    embedder: TextEmbedder | None = None,
    dense_scorer: Callable[[str, Sequence[WhitespaceChunk]], Sequence[float]] | None = None,
    dense_selector: Callable[[str, Sequence[WhitespaceChunk], int], Sequence[int]] | None = None,
    sparse_scorer: Callable[[str, Sequence[WhitespaceChunk]], Sequence[float]] | None = None,
    sparse_selector: Callable[[str, Sequence[WhitespaceChunk], int], Sequence[int]] | None = None,
    dense_candidate_limit: int | None = None,
    sparse_candidate_limit: int | None = None,
) -> tuple[EvidenceFragment, ...]:
    """Retrieve ReACC's best block and its same-file continuation block."""

    chunks = index.chunks_for(allowed_paths=allowed_paths, excluded_paths=(target_path,))
    ranked = hybrid_rank(
        query,
        chunks,
        embedder=embedder,
        normalize_whitespace=True,
        dense_scorer=dense_scorer,
        dense_selector=dense_selector,
        sparse_scorer=sparse_scorer,
        sparse_selector=sparse_selector,
        dense_candidate_limit=dense_candidate_limit,
        sparse_candidate_limit=sparse_candidate_limit,
    )
    if not ranked:
        return ()
    best, score = ranked[0]
    evidence = [
        EvidenceFragment(
            path=best.path,
            content=best.normalized_content,
            start_line=best.start_line,
            end_line=best.end_line,
            score=score,
            provider="reacc",
            metadata={
                "chunk_index": best.index,
                "role": "primary",
                "formula": "100*dense+1.1*BM25",
                "chunk_serialization": "official_whitespace_join",
            },
        )
    ]
    continuation = next(
        (chunk for chunk in chunks if chunk.path == best.path and chunk.index == best.index + 1),
        None,
    )
    if continuation is not None:
        evidence.append(
            EvidenceFragment(
                path=continuation.path,
                content=continuation.normalized_content,
                start_line=continuation.start_line,
                end_line=continuation.end_line,
                score=score,
                provider="reacc",
                metadata={
                    "chunk_index": continuation.index,
                    "role": "continuation",
                    "primary_chunk": best.index,
                    "chunk_serialization": "official_whitespace_join",
                },
            )
        )
    return tuple(evidence)


@dataclass(frozen=True, slots=True)
class FunctionRecord:
    """One leakage-safe function/API record parsed from a non-target file."""

    path: str
    language: str
    qualified_name: str
    name: str
    signature: str
    api_evidence: str
    body: str
    start_line: int
    end_line: int
    usage_examples: tuple[str, ...]
    container_headers: tuple[str, ...]
    parser_backend: str
    hcp_candidate: bool

    @property
    def function_id(self) -> str:
        raw = f"{self.path}:{self.start_line}:{self.end_line}:{self.qualified_name}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _node_text(node: Any, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _row(point: Any) -> int:
    value = getattr(point, "row", None)
    return int(value if value is not None else point[0]) + 1


def _first_identifier(node: Any | None, source: bytes) -> str:
    if node is None:
        return ""
    if getattr(node, "type", "") == "identifier":
        return _node_text(node, source)
    for child in getattr(node, "named_children", ()):
        value = _first_identifier(child, source)
        if value:
            return value
    return ""


def _parameter_names(parameters: Any | None, source: bytes) -> tuple[str, ...]:
    if parameters is None:
        return ()
    names: list[str] = []
    for child in getattr(parameters, "named_children", ()):
        if getattr(child, "type", "") == "identifier":
            name = _node_text(child, source)
        else:
            name_node = child.child_by_field_name("name")
            name = _first_identifier(name_node, source) or _first_identifier(child, source)
        if name and name not in {"self", "cls"} and name not in names:
            names.append(name)
    return tuple(names)


def _tree_sitter_parser(language: str) -> Any:
    from tree_sitter import Language, Parser

    if language == "python":
        grammar = importlib.import_module("tree_sitter_python")
    elif language == "java":
        grammar = importlib.import_module("tree_sitter_java")
    else:  # pragma: no cover - guarded by CompletionTask
        raise ValueError(f"unsupported function parser language: {language}")
    language_object = Language(grammar.language())
    try:
        return Parser(language_object)
    except TypeError:  # tree-sitter < 0.25 compatibility
        parser = Parser()
        parser.language = language_object
        return parser


def _camel_to_snake(name: str) -> str:
    value = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value).lower()


def _lower_camel(name: str) -> str:
    return name[:1].lower() + name[1:] if name else name


def _python_function_records(path: str, text: str) -> tuple[FunctionRecord, ...]:
    source = text.encode("utf-8")
    parser = _tree_sitter_parser("python")
    # Keep the native TSTree alive while any Node derived from it is used.
    # Some py-tree-sitter releases do not make Node retain its Tree owner.
    tree = parser.parse(source)
    root = tree.root_node
    records: list[FunctionRecord] = []

    def visit(
        node: Any,
        *,
        containers: tuple[tuple[str, str], ...] = (),
        function_depth: int = 0,
        direct_scope: str = "module",
        decorators: tuple[str, ...] = (),
    ) -> None:
        node_type = getattr(node, "type", "")
        if node_type == "decorated_definition":
            named = tuple(getattr(node, "named_children", ()))
            definition = next(
                (child for child in named if getattr(child, "type", "") in {"function_definition", "class_definition"}),
                None,
            )
            if definition is None:
                return
            decoration = tuple(
                _node_text(child, source) for child in named if getattr(child, "type", "") == "decorator"
            )
            visit(
                definition,
                containers=containers,
                function_depth=function_depth,
                direct_scope=direct_scope,
                decorators=decoration,
            )
            return
        if node_type == "class_definition":
            name = _node_text(node.child_by_field_name("name"), source)
            body_node = node.child_by_field_name("body")
            header = source[node.start_byte : body_node.start_byte].decode("utf-8", errors="replace").strip()
            if decorators:
                header = "\n".join((*decorators, header))
            next_containers = (*containers, (name, header))
            if body_node is not None:
                for child in body_node.named_children:
                    visit(
                        child,
                        containers=next_containers,
                        function_depth=function_depth,
                        direct_scope="class",
                    )
            return
        if node_type == "function_definition":
            name = _node_text(node.child_by_field_name("name"), source)
            parameters = node.child_by_field_name("parameters")
            parameter_names = _parameter_names(parameters, source)
            body_node = node.child_by_field_name("body")
            signature = source[node.start_byte : body_node.start_byte].decode("utf-8", errors="replace").strip()
            upstream_signature = signature.removesuffix(":").rstrip()
            # InferCom's database stores ``func_def.text`` and its line number,
            # not the surrounding ``decorated_definition`` wrapper.
            function_text = _node_text(node, source)
            class_name = containers[-1][0] if containers else ""
            qualified = ".".join((*[name for name, _ in containers], name))
            arguments = f"({', '.join(parameter_names)})"
            empty_arguments = "()"
            usage: list[str] = []
            if class_name:
                if name == "__init__":
                    for prefix in (class_name, f"{_camel_to_snake(class_name)} = {class_name}"):
                        usage.extend((prefix + arguments, prefix + empty_arguments))
                elif any(value in {"@staticmethod", "@classmethod"} for value in decorators):
                    for prefix in (
                        f"{_camel_to_snake(class_name)}.{name}",
                        f"{class_name}.{name}",
                    ):
                        usage.extend((prefix + arguments, prefix + empty_arguments))
                else:
                    prefix = f"{_camel_to_snake(class_name)}.{name}"
                    usage.extend((prefix + arguments, prefix + empty_arguments))
                class_header = containers[-1][1].splitlines()[-1]
                # Preserve the pinned builder's observable formatting,
                # including its indented blank line when no decorator exists.
                api_evidence = (
                    class_header
                    + "\n    "
                    + "\n    ".join(decorators)
                    + "\n    "
                    + upstream_signature
                )
            else:
                stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                for prefix in (name, f"{stem}.{name}"):
                    usage.extend((prefix + arguments, prefix + empty_arguments))
                # Upstream top-level ``info`` is the function signature only;
                # decorators are included only in class API evidence.
                api_evidence = upstream_signature
            records.append(
                FunctionRecord(
                    path=path,
                    language="python",
                    qualified_name=qualified,
                    name=name,
                    signature=signature,
                    api_evidence=api_evidence,
                    body=function_text,
                    start_line=_row(node.start_point),
                    end_line=_row(node.end_point),
                    usage_examples=tuple(dict.fromkeys(usage)),
                    container_headers=tuple(header for _, header in containers),
                    parser_backend="tree-sitter-python",
                    hcp_candidate=(
                        function_depth == 0
                        and (direct_scope == "module" or (direct_scope == "class" and len(containers) == 1))
                    ),
                )
            )
            if body_node is not None:
                for child in body_node.named_children:
                    visit(
                        child,
                        containers=containers,
                        function_depth=function_depth + 1,
                        direct_scope="function",
                    )
            return
        for child in getattr(node, "named_children", ()):
            visit(
                child,
                containers=containers,
                function_depth=function_depth,
                direct_scope=direct_scope,
            )

    visit(root)
    records.sort(key=lambda item: (item.start_line, item.end_line, item.qualified_name))
    return tuple(records)


def _java_function_records(path: str, text: str) -> tuple[FunctionRecord, ...]:
    source = text.encode("utf-8")
    parser = _tree_sitter_parser("java")
    tree = parser.parse(source)
    root = tree.root_node
    records: list[FunctionRecord] = []
    class_types = {"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}

    def visit_class(node: Any, containers: tuple[tuple[str, str], ...] = ()) -> None:
        name_node = node.child_by_field_name("name")
        name = _node_text(name_node, source)
        body_node = node.child_by_field_name("body")
        if body_node is None:
            return
        header = source[node.start_byte : body_node.start_byte].decode("utf-8", errors="replace").strip()
        next_containers = (*containers, (name, header))
        for child in body_node.named_children:
            child_type = child.type
            if child_type in class_types:
                visit_class(child, next_containers)
                continue
            if child_type not in {"method_declaration", "constructor_declaration"}:
                continue
            method_name = _node_text(child.child_by_field_name("name"), source)
            parameters = child.child_by_field_name("parameters")
            parameter_names = _parameter_names(parameters, source)
            method_body = child.child_by_field_name("body")
            if method_body is None:
                signature = _node_text(child, source).rstrip(";").strip()
            else:
                signature = source[child.start_byte : method_body.start_byte].decode("utf-8", errors="replace").strip()
            method_text = _node_text(child, source)
            modifiers_node = child.child_by_field_name("modifiers")
            modifiers = _node_text(modifiers_node, source) if modifiers_node is not None else signature
            type_node = child.child_by_field_name("type")
            return_type = _node_text(type_node, source) if type_node is not None else ""
            arguments = f"({', '.join(parameter_names)})"
            instance_name = _lower_camel(name)
            usage: list[str] = []
            if child_type == "constructor_declaration":
                usage.extend(
                    (
                        f"{name} {instance_name} = new {method_name}{arguments}",
                        f"new {method_name}{arguments}",
                    )
                )
            else:
                calls = [f"{instance_name}.{method_name}{arguments}"]
                if re.search(r"\bstatic\b", modifiers):
                    calls.append(f"{name}.{method_name}{arguments}")
                prefixes = [""]
                if return_type:
                    prefixes.append(f"{return_type} {_lower_camel(return_type.rsplit('.', 1)[-1])} = ")
                usage.extend(prefix + call for prefix in prefixes for call in calls)
            info = f"{header} {{\n    {signature};\n}}"
            if containers:
                for _, outer_header in reversed(containers):
                    info = f"{outer_header} {{\n" + "\n".join(f"    {line}" for line in info.splitlines()) + "\n}"
                usage.extend(f"{_lower_camel(containers[-1][0])}.{value}" for value in tuple(usage))
            records.append(
                FunctionRecord(
                    path=path,
                    language="java",
                    qualified_name=".".join((*[value for value, _ in next_containers], method_name)),
                    name=method_name,
                    signature=signature,
                    api_evidence=info,
                    body=method_text,
                    start_line=_row(child.start_point),
                    end_line=_row(child.end_point),
                    usage_examples=tuple(dict.fromkeys(usage)),
                    container_headers=tuple(value for _, value in next_containers),
                    parser_backend="tree-sitter-java",
                    hcp_candidate=True,
                )
            )

    for child in root.named_children:
        if child.type in class_types:
            visit_class(child)
    records.sort(key=lambda item: (item.start_line, item.end_line, item.qualified_name))
    return tuple(records)


def function_records(
    index: FineIndex,
    *,
    language: str,
    target_path: str,
    allowed_paths: Iterable[str] | None = None,
) -> tuple[FunctionRecord, ...]:
    """Return cached records without ever reading or cache-hitting the target."""

    return index.function_records(
        language=language,
        target_path=target_path,
        allowed_paths=allowed_paths,
    )


def _document_scores(
    query: str,
    documents: Sequence[str],
    embedder: TextEmbedder | None,
) -> list[float]:
    if not documents:
        return []
    if embedder is None:
        query_vector = _deterministic_vector(query)
        return [_cosine(query_vector, _deterministic_vector(document)) for document in documents]
    vectors = embedder.embed([query, *documents])
    if len(vectors) != len(documents) + 1:
        raise ValueError("embedder returned an unexpected vector count")
    return [_cosine(vectors[0], vector) for vector in vectors[1:]]


def _infercom_queries(query: str, draft: str) -> tuple[str, str]:
    """Mirror InferCom's last-line UER/FSR query construction."""

    draft_lines = [line for line in draft.splitlines() if line.strip()]
    code = query + draft_lines[0] if draft_lines else query
    lines = code.splitlines()
    uer_query = lines[-1].strip() if lines else ""
    fsr_query = "\n".join((uer_query, *draft_lines[1:])).strip()
    return uer_query, fsr_query


def infercom_retrieve(
    index: FineIndex,
    *,
    target_path: str,
    query: str,
    draft: str,
    allowed_paths: Iterable[str] | None = None,
    embedder: TextEmbedder | None = None,
    per_channel: int = 4,
    function_summary: Callable[[FunctionRecord], str] | None = None,
    query_summary: Callable[[str], str] | None = None,
) -> tuple[EvidenceFragment, ...]:
    """Run function-level InferCom UER/FSR and emit API declarations.

    The formal upstream implementation embeds generated usage expressions for
    UER and separately generated Llama summaries for FSR.  This safe port uses
    the same function database/query/channel shape; callers must label raw-body
    FSR as adapted/faithful-port unless an exact summary database is supplied.
    """

    if per_channel <= 0:
        return ()
    records = function_records(
        index,
        language="python" if target_path.endswith((".py", ".pyi")) else "java",
        target_path=target_path,
        allowed_paths=allowed_paths,
    )
    if not records:
        return ()
    uer_query, fsr_query = _infercom_queries(query, draft)
    if not uer_query:
        return ()

    usage_rows = tuple(
        (record, usage_index, usage) for record in records for usage_index, usage in enumerate(record.usage_examples)
    )
    usage_scores = _document_scores(uer_query, tuple(row[2] for row in usage_rows), embedder)
    ranked_usage = sorted(
        ((*row[:2], score) for row, score in zip(usage_rows, usage_scores, strict=True)),
        key=lambda item: (-item[2], item[0].path, item[0].start_line, item[1]),
    )[: per_channel * 4]
    uer: list[tuple[FunctionRecord, float]] = []
    seen: set[str] = set()
    for record, _usage_index, score in ranked_usage:
        if record.function_id in seen:
            continue
        seen.add(record.function_id)
        uer.append((record, score))
        if len(uer) == per_channel:
            break

    fsr_query_document = query_summary(fsr_query) if query_summary is not None else fsr_query
    fsr_documents = tuple(
        function_summary(record) if function_summary is not None else record.body for record in records
    )
    if any(not document.strip() for document in fsr_documents):
        raise ValueError("InferCom function summary adapter returned an empty summary")
    if query_summary is not None and not fsr_query_document.strip():
        raise ValueError("InferCom query summary adapter returned an empty summary")
    fsr_scores = _document_scores(fsr_query_document, fsr_documents, embedder)
    fsr = sorted(
        zip(records, fsr_scores, strict=True),
        key=lambda item: (-item[1], item[0].path, item[0].start_line, item[0].qualified_name),
    )[: per_channel * 4][:per_channel]

    evidence: list[EvidenceFragment] = []
    for channel, ranked in (("uer", uer), ("fsr", fsr)):
        for rank, (record, score) in enumerate(ranked, start=1):
            evidence.append(
                EvidenceFragment(
                    path=record.path,
                    content=record.api_evidence,
                    start_line=record.start_line,
                    end_line=record.end_line,
                    score=score,
                    provider=f"infercom_{channel}",
                    metadata={
                        "channel": channel,
                        "rank": rank,
                        "function_id": record.function_id,
                        "qualified_name": record.qualified_name,
                        "parser_backend": record.parser_backend,
                        "retrieval_unit": "function_api_record",
                        "api_evidence": True,
                        "uer_query_transform": "official_last_line",
                        "fsr_query_transform": (
                            "official_summary_adapter" if query_summary is not None else "raw_code_surrogate"
                        ),
                        "fsr_record_representation": (
                            "official_function_summary_adapter"
                            if function_summary is not None
                            else "raw_function_body_surrogate"
                        ),
                    },
                )
            )
    return tuple(evidence)


def _dependency_candidates(
    query: str,
    language: str,
    available_paths: Sequence[str],
    target_path: str,
) -> frozenset[str]:
    """Resolve imports parsed from the visible prefix to repository paths."""

    source = query.encode("utf-8")
    parser = _tree_sitter_parser(language)
    tree = parser.parse(source)
    root = tree.root_node
    import_nodes: list[Any] = []
    wanted = {"import_statement", "import_from_statement"} if language == "python" else {"import_declaration"}

    def collect(node: Any) -> None:
        if node.type in wanted:
            import_nodes.append(node)
            return
        for child in node.named_children:
            collect(child)

    collect(root)
    path_set = frozenset(available_paths)
    candidates: set[str] = set()
    if language == "python":
        target_parent = target_path.rpartition("/")[0]
        parent_parts = tuple(part for part in target_parent.split("/") if part)

        def add_module(module: str, imported: Sequence[str] = ()) -> None:
            dots = len(module) - len(module.lstrip("."))
            module_name = module.lstrip(".")
            base = parent_parts[: max(0, len(parent_parts) - max(0, dots - 1))] if dots else ()
            module_parts = tuple(part for part in module_name.split(".") if part)
            root_parts = (*base, *module_parts)
            roots = ["/".join(root_parts)] if root_parts else ["/".join(base)]
            for imported_name in imported:
                if imported_name != "*":
                    roots.append("/".join((*root_parts, imported_name)))
            for stem in roots:
                if not stem:
                    continue
                for candidate in (f"{stem}.py", f"{stem}/__init__.py"):
                    if candidate in path_set:
                        candidates.add(candidate)

        for node in import_nodes:
            statement = _node_text(node, source).strip()
            if node.type == "import_statement":
                payload = re.sub(r"^import\s+", "", statement)
                for item in payload.split(","):
                    module = re.split(r"\s+as\s+", item.strip(), maxsplit=1)[0]
                    if module:
                        add_module(module)
            else:
                match = re.match(r"from\s+([.A-Za-z_][\w.]*)\s+import\s+(.+)", statement, re.DOTALL)
                if match:
                    imported = tuple(
                        re.split(r"\s+as\s+", item.strip().strip("()"), maxsplit=1)[0]
                        for item in match.group(2).split(",")
                        if item.strip().strip("()")
                    )
                    add_module(match.group(1), imported)
    else:
        for node in import_nodes:
            statement = _node_text(node, source).strip()
            match = re.match(r"import\s+(?:static\s+)?([A-Za-z_$][\w.$]*)(\.\*)?\s*;", statement)
            if not match:
                continue
            dotted = match.group(1)
            parts = dotted.split(".")
            stems = ["/".join(parts)]
            if " static " in f" {statement} " and len(parts) > 1:
                stems.append("/".join(parts[:-1]))
            for stem in stems:
                candidate = f"{stem}.java"
                exact = tuple(path for path in available_paths if path == candidate or path.endswith(f"/{candidate}"))
                candidates.update(exact)
    return frozenset(candidates)


def _indent(text: str, spaces: int = 4) -> str:
    prefix = " " * spaces
    return "\n".join(prefix + line if line else line for line in text.splitlines())


def _hcp_function_context(record: FunctionRecord, *, full: bool) -> str:
    if full:
        content = record.body
    elif record.language == "python":
        content = f"{record.signature}# Omitting the implementation details\n    pass"
    else:
        content = f"{record.signature} {{\n    /* Omitting the implementation details */\n}}"
    for header in reversed(record.container_headers):
        if record.language == "python":
            content = f"{header}\n{_indent(content)}"
        else:
            content = f"{header} {{\n{_indent(content)}\n}}"
    return content


def _quantile(values: Sequence[float], probability: float) -> float:
    """NumPy-compatible linear quantile for HCP's top-p threshold."""

    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def hcp_retrieve(
    index: FineIndex,
    *,
    target_path: str,
    query: str,
    language: str,
    allowed_paths: Iterable[str] | None = None,
    top_k: int = 5,
    top_p: float = 0.1,
    fidelity: MethodFidelity = MethodFidelity.ADAPTED,
    embedder: TextEmbedder | None = None,
    dependency_paths: Iterable[str] | None = None,
) -> tuple[EvidenceFragment, ...]:
    """Function-level HCP selection and hierarchical context compression.

    As in HCP-Coder, direct dependency files are removed from semantic
    candidates and appended as dependency context.  ``top_p`` is a global
    function-score quantile; ``top_k`` keeps the strongest functions inside
    that set at full detail while the remaining top-p functions become API
    stubs.  Both controls therefore act on functions, never files or chunks.
    """

    if top_k < 0:
        raise ValueError("top_k cannot be negative")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")
    records = function_records(
        index,
        language=language,
        target_path=target_path,
        allowed_paths=allowed_paths,
    )
    if not records:
        return ()
    available_paths = tuple(sorted({record.path for record in records}))
    if dependency_paths is None:
        direct_dependencies_ordered = tuple(
            sorted(_dependency_candidates(query, language, available_paths, target_path))
        )
    else:
        direct_dependencies_ordered = tuple(dict.fromkeys(path for path in dependency_paths if path in available_paths))
    direct_dependencies = frozenset(direct_dependencies_ordered)

    dependency_records = tuple(
        record for record in records if record.path in direct_dependencies and record.hcp_candidate
    )
    candidates = tuple(record for record in records if record.path not in direct_dependencies and record.hcp_candidate)
    # Upstream used ten lines on each side of the cursor.  The suffix half is
    # forbidden here, so the safety-preserving query is the last ten visible
    # prefix lines only.
    query_window = "\n".join(query.splitlines()[-10:])
    candidate_scores = _document_scores(query_window, tuple(record.body for record in candidates), embedder)
    selected_by_file: dict[str, list[tuple[FunctionRecord, float, str]]] = {}
    threshold: float | None = None
    if candidates:
        threshold = _quantile(candidate_scores, 1.0 - top_p)
        top_p_rows = sorted(
            ((record, score) for record, score in zip(candidates, candidate_scores, strict=True) if score >= threshold),
            key=lambda item: (-item[1], item[0].path, item[0].start_line, item[0].qualified_name),
        )
        high_ids = {record.function_id for record, _ in top_p_rows[:top_k]}
        for record, score in top_p_rows:
            selected_by_file.setdefault(record.path, []).append(
                (record, score, "high" if record.function_id in high_ids else "medium")
            )

    evidence: list[EvidenceFragment] = []
    candidate_files = sorted(
        selected_by_file.items(),
        key=lambda item: (
            sum(score * (1.0 if role == "high" else 0.5) for _, score, role in item[1]),
            item[0],
        ),
    )
    for file_rank, (path, selected) in enumerate(candidate_files, start=1):
        selected.sort(key=lambda item: (item[0].start_line, item[0].qualified_name))
        score = sum(value * (1.0 if role == "high" else 0.5) for _, value, role in selected)
        evidence.append(
            EvidenceFragment(
                path=path,
                content="\n\n".join(_hcp_function_context(record, full=role == "high") for record, _, role in selected),
                start_line=min(record.start_line for record, _, _ in selected),
                end_line=max(record.end_line for record, _, _ in selected),
                score=score,
                provider="hcp",
                metadata={
                    "file_rank": file_rank,
                    "top_k": top_k,
                    "top_p": top_p,
                    "selection_unit": "function",
                    "top_p_threshold": threshold,
                    "selected_functions": tuple(
                        {
                            "function_id": record.function_id,
                            "qualified_name": record.qualified_name,
                            "role": role,
                            "score": function_score,
                        }
                        for record, function_score, role in selected
                    ),
                    "parser_backends": tuple(sorted({record.parser_backend for record, _, _ in selected})),
                    "direct_dependency": False,
                    "dependency_context": False,
                    "hierarchically_compressed": True,
                    "safe_query_window": "prefix_last_10_lines",
                    "fidelity": fidelity.value,
                },
            )
        )
    dependency_by_file: dict[str, list[FunctionRecord]] = {}
    for record in dependency_records:
        dependency_by_file.setdefault(record.path, []).append(record)
    for path in direct_dependencies_ordered:
        selected_dependencies = dependency_by_file.get(path, [])
        if not selected_dependencies:
            continue
        selected_dependencies.sort(key=lambda record: (record.start_line, record.qualified_name))
        evidence.append(
            EvidenceFragment(
                path=path,
                content="\n\n".join(_hcp_function_context(record, full=True) for record in selected_dependencies),
                start_line=min(record.start_line for record in selected_dependencies),
                end_line=max(record.end_line for record in selected_dependencies),
                score=None,
                provider="hcp_dependency",
                metadata={
                    "top_k": top_k,
                    "top_p": top_p,
                    "selection_unit": "function",
                    "selected_functions": tuple(record.function_id for record in selected_dependencies),
                    "parser_backends": tuple(sorted({record.parser_backend for record in selected_dependencies})),
                    "direct_dependency": True,
                    "dependency_context": True,
                    "hierarchically_compressed": True,
                    "safe_query_window": "prefix_last_10_lines",
                    "fidelity": fidelity.value,
                },
            )
        )
    return tuple(evidence)
