"""Nine completion methods used by the ArchGen experiment matrix.

All implementations consume only ``CompletionTask`` and a
``TaskVisibleRepositoryProtocol``.  Evaluator labels are intentionally absent
from every method signature.  Generators and embedders are injected, and the
defaults are deterministic no-network smoke implementations.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import replace
from typing import Any, Protocol

from .fine_retrieval import (
    FineIndex,
    FunctionRecord,
    FunctionShardKey,
    WhitespaceChunk,
    hcp_retrieve,
    infercom_retrieve,
    random_all_retrieve,
    reacc_retrieve,
)
from .prompts import (
    build_completion_prompt,
    build_draft_prompt,
    build_zero_shot_prompt,
    postprocess_code_only,
)
from .protocols import CodeGenerator, EvaluationCapability, TaskVisibleRepositoryProtocol, TextEmbedder
from .types import (
    ArchGenMode,
    CandidateScope,
    CompletionTask,
    EvidenceFragment,
    MethodFidelity,
    Prediction,
)

METHOD_ORDER = (
    "Zero-Shot",
    "InFile-Only",
    "Random-All",
    "ReACC",
    "InferCom",
    "HCP",
    "ReACC+ArchGen",
    "InferCom+ArchGen",
    "HCP+ArchGen",
)
METHOD_SLUG_TO_NAME = {
    "zero_shot": "Zero-Shot",
    "infile_only": "InFile-Only",
    "random_all": "Random-All",
    "reacc": "ReACC",
    "infercom": "InferCom",
    "hcp": "HCP",
    "reacc_archgen": "ReACC+ArchGen",
    "infercom_archgen": "InferCom+ArchGen",
    "hcp_archgen": "HCP+ArchGen",
}


class NoApiGenerator:
    """Safe default: a generator that performs no external operation."""

    model_id = "no-api/empty"

    def generate(
        self,
        prompt: str,
        *,
        request_metadata: Mapping[str, Any] | None = None,
    ) -> str:
        del prompt, request_metadata
        return ""


class ReACCSparseAdapter(Protocol):
    """Official BEIR/Elasticsearch scores and exact returned order."""

    @property
    def backend_id(self) -> str: ...

    @property
    def source_revision(self) -> str: ...

    def score(self, query: str, chunks: Sequence[WhitespaceChunk]) -> Sequence[float]: ...

    def returned_indices(
        self,
        query: str,
        chunks: Sequence[WhitespaceChunk],
        candidate_depth: int,
    ) -> Sequence[int]: ...


class ReACCDenseAdapter(Protocol):
    """Official ReACC max-over-eight dense scores for an exact task scope."""

    @property
    def backend_id(self) -> str: ...

    @property
    def model_id(self) -> str: ...

    @property
    def source_revision(self) -> str: ...

    @property
    def vector_count(self) -> int: ...

    def score(self, query: str, chunks: Sequence[WhitespaceChunk]) -> Sequence[float]: ...

    def returned_indices(
        self,
        query: str,
        chunks: Sequence[WhitespaceChunk],
        vector_limit: int,
    ) -> Sequence[int]: ...


class InferComSummaryAdapter(Protocol):
    """Pinned InferCom function-summary and query-summary artifact provider."""

    @property
    def model_id(self) -> str: ...

    @property
    def source_revision(self) -> str: ...

    def function_summary(self, record: FunctionRecord) -> str: ...

    def summarize_query(self, task_id: str, code: str) -> str: ...


def _call_generator(
    generator: CodeGenerator,
    prompt: str,
    metadata: Mapping[str, Any],
) -> str:
    result = generator.generate(prompt, request_metadata=metadata)
    if not isinstance(result, str):
        raise TypeError("generator must return a string")
    return result


def _annotate_fidelity(
    evidence: Sequence[EvidenceFragment],
    fidelity: MethodFidelity,
) -> tuple[EvidenceFragment, ...]:
    return tuple(
        replace(fragment, metadata={**dict(fragment.metadata), "fidelity": fidelity.value}) for fragment in evidence
    )


class BaseCompletionMethod:
    """Shared protocol implementation and leakage-safe index lifecycle."""

    name = "base"
    use_archgen = False
    native_fidelity = MethodFidelity.NATIVE

    def __init__(
        self,
        *,
        generator: CodeGenerator | None = None,
        embedder: TextEmbedder | None = None,
        seed: int = 0,
        chunk_size: int = 300,
        shared_shards: MutableMapping[tuple[str, int], tuple[WhitespaceChunk, ...]] | None = None,
        shared_function_shards: (
            MutableMapping[FunctionShardKey, tuple[FunctionRecord, ...]] | None
        ) = None,
        request_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.generator = generator or NoApiGenerator()
        self.embedder = embedder
        self.seed = seed
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size
        self.shared_shards = shared_shards
        self.shared_function_shards = shared_function_shards
        self.request_metadata = dict(request_metadata or {})
        self._repository: TaskVisibleRepositoryProtocol | None = None
        self._index: FineIndex | None = None
        self.retrieval_metadata: dict[str, Mapping[str, Any]] = {}

    def fidelity_for(self, language: str) -> MethodFidelity:
        del language
        return self.native_fidelity

    def prepare_repository(self, repository: TaskVisibleRepositoryProtocol) -> Mapping[str, Any]:
        """Record path-only repository provenance; do not read any shard."""

        return {"paths": tuple(sorted(repository.paths())), "file_count": len(repository.paths())}

    def build_index(self, repository: TaskVisibleRepositoryProtocol) -> FineIndex:
        self._repository = repository
        self._index = FineIndex.from_repository(
            repository,
            chunk_size=self.chunk_size,
            shared_shards=self.shared_shards,
            shared_function_shards=self.shared_function_shards,
        )
        return self._index

    def _get_index(self, repository: TaskVisibleRepositoryProtocol) -> FineIndex:
        if self._index is None or self._repository is not repository:
            return self.build_index(repository)
        return self._index

    def prewarm_functions(
        self,
        repository: TaskVisibleRepositoryProtocol,
        *,
        language: str,
        target_path: str,
        allowed_paths: Sequence[str] | None = None,
    ) -> tuple[str, ...]:
        """Populate reusable function shards during the Fine Offline span."""

        return self._get_index(repository).prewarm_functions(
            language=language,
            target_path=target_path,
            allowed_paths=allowed_paths,
        )

    def _allowed_paths(
        self,
        task: CompletionTask,
        scope: CandidateScope | None,
    ) -> tuple[str, ...] | None:
        if not self.use_archgen:
            return None
        if scope is None:
            raise ValueError(f"{self.name} requires a CandidateScope")
        if scope.task_id != task.task_id:
            raise ValueError("candidate scope belongs to a different task")
        return tuple(path for path in scope.allowed_files if path != task.file_path)

    def _retrieval_query(self, task: CompletionTask, scope: CandidateScope | None) -> str:
        query = task.prefix
        if (
            self.use_archgen
            and scope is not None
            and scope.mode in {ArchGenMode.SCOPE_INTENT, ArchGenMode.FULL_ARCHGEN}
            and scope.intent
        ):
            query = f"{query}\n{scope.intent}"
        return query

    def retrieve(
        self,
        task: CompletionTask,
        repository: TaskVisibleRepositoryProtocol,
        scope: CandidateScope | None = None,
    ) -> Sequence[EvidenceFragment]:
        del task, repository, scope
        return ()

    def construct_prompt(
        self,
        task: CompletionTask,
        evidence: Sequence[EvidenceFragment],
        scope: CandidateScope | None = None,
    ) -> str:
        if self.use_archgen:
            # Validate even when retrieval produced no evidence; silently
            # degrading an +ArchGen method to its baseline invalidates a run.
            self._allowed_paths(task, scope)
        architecture_scope = scope if self.use_archgen else None
        return build_completion_prompt(task, evidence, scope=architecture_scope)

    def generate(
        self,
        task: CompletionTask,
        prompt: str,
        evidence: Sequence[EvidenceFragment],
    ) -> Prediction:
        fidelity = self.fidelity_for(task.language)
        raw = _call_generator(
            self.generator,
            prompt,
            {
                "task_id": task.task_id,
                "method": self.name,
                "language": task.language,
                **self.request_metadata,
            },
        )
        return Prediction(
            task_id=task.task_id,
            method=self.name,
            text=postprocess_code_only(raw),
            prompt=prompt,
            evidence=tuple(evidence),
            metadata={
                "model_id": self.generator.model_id,
                "fidelity": fidelity.value,
                **dict(self.retrieval_metadata.get(task.task_id, {})),
            },
        )

    def evaluate(
        self,
        prediction: Prediction,
        evaluator: EvaluationCapability,
    ) -> Mapping[str, float]:
        """Submit a prediction to an evaluator-owned capability.

        The completion method never receives an ``EvaluationLabel`` or raw
        reference string.  The capability resolves the task ID internally.
        """

        return evaluator.score(prediction)

    def run(
        self,
        task: CompletionTask,
        repository: TaskVisibleRepositoryProtocol,
        scope: CandidateScope | None = None,
    ) -> Prediction:
        """Convenience entry point used by smoke tests and the unified runner."""

        evidence = tuple(self.retrieve(task, repository, scope))
        prompt = self.construct_prompt(task, evidence, scope)
        return self.generate(task, prompt, evidence)


class ZeroShotMethod(BaseCompletionMethod):
    name = "Zero-Shot"

    def construct_prompt(
        self,
        task: CompletionTask,
        evidence: Sequence[EvidenceFragment],
        scope: CandidateScope | None = None,
    ) -> str:
        del evidence, scope
        self.retrieval_metadata[task.task_id] = {
            "prefix_view": "query_prefix",
            "prefix_source": task.metadata.get("archgen_query_prefix_source", "task.prefix"),
        }
        return build_zero_shot_prompt(task)


class InFileOnlyMethod(BaseCompletionMethod):
    name = "InFile-Only"

    def retrieve(
        self,
        task: CompletionTask,
        repository: TaskVisibleRepositoryProtocol,
        scope: CandidateScope | None = None,
    ) -> Sequence[EvidenceFragment]:
        # Do not call repository.read_text(target): cursor_prefix is an
        # independently validated capability and contains no suffix.
        del repository, scope
        cursor_prefix = task.require_cursor_prefix()
        prefix_source = task.metadata.get("archgen_cursor_prefix_source", "task.cursor_prefix")
        self.retrieval_metadata[task.task_id] = {
            "prefix_view": "cursor_prefix",
            "prefix_source": prefix_source,
        }
        return (
            EvidenceFragment(
                path=task.file_path,
                content=cursor_prefix,
                start_line=1,
                end_line=max(1, cursor_prefix.count("\n") + 1),
                provider="infile_prefix",
                metadata={
                    "prefix_only": True,
                    "prefix_view": "cursor_prefix",
                    "prefix_source": prefix_source,
                },
            ),
        )

    def construct_prompt(
        self,
        task: CompletionTask,
        evidence: Sequence[EvidenceFragment],
        scope: CandidateScope | None = None,
    ) -> str:
        del evidence, scope
        # The prefix occupies the canonical prompt position rather than being
        # duplicated as retrieved evidence.
        return build_completion_prompt(replace(task, prefix=task.require_cursor_prefix()), ())


class RandomAllMethod(BaseCompletionMethod):
    name = "Random-All"

    def __init__(
        self,
        *,
        context_token_budget: int = 4096,
        token_counter: Callable[[str], int] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if context_token_budget < 0:
            raise ValueError("context_token_budget cannot be negative")
        self.context_token_budget = context_token_budget
        self.token_counter = token_counter or (lambda text: len(text.split()))

    def retrieve(
        self,
        task: CompletionTask,
        repository: TaskVisibleRepositoryProtocol,
        scope: CandidateScope | None = None,
    ) -> Sequence[EvidenceFragment]:
        del scope
        evidence = random_all_retrieve(
            self._get_index(repository),
            target_path=task.file_path,
            task_id=task.task_id,
            seed=self.seed,
            token_budget=self.context_token_budget,
            token_counter=self.token_counter,
        )
        self.retrieval_metadata[task.task_id] = {
            "seed": self.seed,
            "sampling": "seeded_permutation_without_replacement",
            "chunk_tokens": self.chunk_size,
            "context_token_budget": self.context_token_budget,
            "selected_blocks": len(evidence),
            "selected_tokens": sum(int(item.metadata["block_tokens"]) for item in evidence),
        }
        return evidence


class ReACCMethod(BaseCompletionMethod):
    name = "ReACC"

    def __init__(
        self,
        *,
        profile: str = "adapted",
        dense_adapter: ReACCDenseAdapter | None = None,
        sparse_adapter: ReACCSparseAdapter | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if profile not in {"adapted", "faithful_port", "upstream"}:
            raise ValueError("ReACC profile must be 'adapted', 'faithful_port', or 'upstream'")
        self.profile = profile
        self.dense_adapter = dense_adapter
        self.sparse_adapter = sparse_adapter

    def fidelity_for(self, language: str) -> MethodFidelity:
        if self.profile == "adapted":
            return MethodFidelity.ADAPTED
        if self.profile == "faithful_port":
            return MethodFidelity.FAITHFUL_PORT
        return MethodFidelity.UPSTREAM if language == "python" else MethodFidelity.FAITHFUL_PORT

    def retrieve(
        self,
        task: CompletionTask,
        repository: TaskVisibleRepositoryProtocol,
        scope: CandidateScope | None = None,
    ) -> Sequence[EvidenceFragment]:
        is_python_upstream = self.profile == "upstream" and task.language == "python"
        if self.profile != "adapted" and not is_python_upstream and self.embedder is None:
            raise RuntimeError(
                "ReACC faithful port requires a configured dense retriever; "
                "use profile='adapted' for deterministic no-api smoke"
            )
        if self.profile != "adapted" and not is_python_upstream:
            assert self.embedder is not None
            if "reacc" not in self.embedder.model_id.lower():
                raise RuntimeError("ReACC faithful port requires the pinned ReACC retriever checkpoint")
        if is_python_upstream:
            if self.dense_adapter is None or self.sparse_adapter is None:
                raise RuntimeError(
                    "ReACC upstream fidelity requires exact official dense and "
                    "BEIR/Elasticsearch sparse score artifacts"
                )
            if (
                self.dense_adapter.backend_id != "faiss-index-flat-ip-max8"
                or self.dense_adapter.model_id != "microsoft/reacc-py-retriever"
                or self.dense_adapter.vector_count != 8
                or self.dense_adapter.source_revision != "5d998ffdf5599cbd1ed36bf56adeadb573eb8c78"
            ):
                raise RuntimeError("ReACC dense artifact provenance does not match the locked upstream protocol")
            if (
                self.sparse_adapter.backend_id != "beir-elasticsearch-bm25"
                or self.sparse_adapter.source_revision != "5d998ffdf5599cbd1ed36bf56adeadb573eb8c78"
            ):
                raise RuntimeError("ReACC sparse artifact provenance does not match the locked upstream source")
        fidelity = self.fidelity_for(task.language)
        allowed_paths = self._allowed_paths(task, scope)
        evidence = reacc_retrieve(
            self._get_index(repository),
            target_path=task.file_path,
            query=self._retrieval_query(task, scope),
            allowed_paths=allowed_paths,
            embedder=self.embedder,
            dense_scorer=(self.dense_adapter.score if is_python_upstream and self.dense_adapter else None),
            dense_selector=(
                self.dense_adapter.returned_indices if is_python_upstream and self.dense_adapter else None
            ),
            sparse_scorer=(
                self.sparse_adapter.score
                if is_python_upstream and self.sparse_adapter is not None
                else None
            ),
            sparse_selector=(
                self.sparse_adapter.returned_indices
                if is_python_upstream and self.sparse_adapter is not None
                else None
            ),
            dense_candidate_limit=100 if is_python_upstream else None,
            sparse_candidate_limit=1000 if is_python_upstream else None,
        )
        self.retrieval_metadata[task.task_id] = {
            "profile": self.profile,
            "effective_profile": self.fidelity_for(task.language).value,
            "source_revision": "ReACC@5d998ffdf5599cbd1ed36bf56adeadb573eb8c78",
            "chunking": "official_300_whitespace_tokens",
            "chunk_serialization": "official_whitespace_join",
            "dense_model_id": (
                self.dense_adapter.model_id
                if is_python_upstream and self.dense_adapter is not None
                else self.embedder.model_id if self.embedder else "deterministic-lexical-surrogate"
            ),
            "dense_pooling": "max_inner_product_over_8_token_vectors" if is_python_upstream else "cls_l2_normalized",
            "sparse_backend": (
                "BEIR_Elasticsearch_BM25_artifact"
                if self.profile == "upstream" and task.language == "python"
                else "inprocess_okapi_faithful_port"
            ),
            "upstream_sparse_backend": "BEIR_Elasticsearch_BM25",
            "sparse_artifact_backend": (self.sparse_adapter.backend_id if self.sparse_adapter is not None else None),
            "dense_artifact_backend": (self.dense_adapter.backend_id if self.dense_adapter is not None else None),
            "dense_artifact_sha256": (
                getattr(self.dense_adapter, "artifact_sha256", None) if self.dense_adapter is not None else None
            ),
            "sparse_artifact_sha256": (
                getattr(self.sparse_adapter, "artifact_sha256", None) if self.sparse_adapter is not None else None
            ),
            "dense_vector_candidate_limit": 100 if is_python_upstream else None,
            "sparse_candidate_limit": 1000 if is_python_upstream else None,
            "formula": "100*dense+1.1*BM25",
        }
        return _annotate_fidelity(evidence, fidelity)


class ReACCArchGenMethod(ReACCMethod):
    name = "ReACC+ArchGen"
    use_archgen = True


class InferComMethod(BaseCompletionMethod):
    name = "InferCom"

    def __init__(
        self,
        *,
        draft_generator: CodeGenerator | None = None,
        per_channel: int = 4,
        profile: str = "adapted",
        summary_adapter: InferComSummaryAdapter | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if per_channel < 0:
            raise ValueError("per_channel cannot be negative")
        self.draft_generator = draft_generator or NoApiGenerator()
        self.per_channel = per_channel
        if profile not in {"adapted", "faithful_port", "upstream"}:
            raise ValueError("InferCom profile must be 'adapted', 'faithful_port', or 'upstream'")
        self.profile = profile
        self.summary_adapter = summary_adapter

    def fidelity_for(self, language: str) -> MethodFidelity:
        if self.profile == "adapted":
            return MethodFidelity.ADAPTED
        if self.profile == "faithful_port":
            return MethodFidelity.FAITHFUL_PORT
        return MethodFidelity.UPSTREAM if language == "python" else MethodFidelity.FAITHFUL_PORT

    def retrieve(
        self,
        task: CompletionTask,
        repository: TaskVisibleRepositoryProtocol,
        scope: CandidateScope | None = None,
    ) -> Sequence[EvidenceFragment]:
        allowed_paths = self._allowed_paths(task, scope)
        if self.profile != "adapted" and isinstance(self.draft_generator, NoApiGenerator):
            raise RuntimeError(
                "InferCom formal fidelity requires an injected draft generator; "
                "use profile='adapted' for deterministic no-api smoke"
            )
        if self.profile != "adapted" and self.embedder is None:
            raise RuntimeError(
                "InferCom formal fidelity requires the pinned UniXcoder function retriever; "
                "use profile='adapted' for deterministic no-api smoke"
            )
        if self.profile != "adapted":
            assert self.embedder is not None
            if "unixcoder" not in self.embedder.model_id.lower():
                raise RuntimeError(
                    "InferCom formal fidelity requires the dedicated UniXcoder checkpoint; "
                    "the ReACC retriever checkpoint is not interchangeable"
                )
        if self.profile == "upstream" and task.language == "python":
            if self.summary_adapter is None:
                raise RuntimeError(
                    "InferCom upstream fidelity requires a configured offline Llama "
                    "function-summary database and FSR query-summary artifact adapter"
                )
            if self.summary_adapter.source_revision != "423e8c63ce16ca7122f27bc8a03659b4ccfa268d":
                raise RuntimeError("InferCom summary artifact provenance does not match the locked source")
        # Draft generation is intentionally inside retrieve(), so the runner's
        # Fine Retrieval wall-clock span includes it.
        draft_prompt = build_draft_prompt(task)
        draft = postprocess_code_only(
            _call_generator(
                self.draft_generator,
                draft_prompt,
                {
                    "task_id": task.task_id,
                    "method": self.name,
                    "stage": "draft",
                    **self.request_metadata,
                },
            )
        )
        fidelity = self.fidelity_for(task.language)
        summary_adapter = self.summary_adapter
        evidence = infercom_retrieve(
            self._get_index(repository),
            target_path=task.file_path,
            query=self._retrieval_query(task, scope),
            draft=draft,
            allowed_paths=allowed_paths,
            embedder=self.embedder,
            per_channel=self.per_channel,
            function_summary=(summary_adapter.function_summary if summary_adapter is not None else None),
            query_summary=(
                (lambda code: summary_adapter.summarize_query(task.task_id, code))
                if summary_adapter is not None
                else None
            ),
        )
        self.retrieval_metadata[task.task_id] = {
            "profile": self.profile,
            "effective_profile": self.fidelity_for(task.language).value,
            "source_revision": "InferCom@423e8c63ce16ca7122f27bc8a03659b4ccfa268d",
            "draft_model_id": self.draft_generator.model_id,
            "draft": draft,
            "channels": {"uer": self.per_channel, "fsr": self.per_channel},
            "retrieval_unit": "function_api_record",
            "uer_representation": "generated_usage_expressions",
            "fsr_representation": (
                "official_summary_artifact" if self.summary_adapter is not None else "raw_function_body_surrogate"
            ),
            "fsr_upstream_requirement": "offline_llama_function_summaries_and_query_summary",
            "summary_artifact_model_id": (self.summary_adapter.model_id if self.summary_adapter is not None else None),
            "summary_artifact_sha256": (
                getattr(self.summary_adapter, "artifact_sha256", None) if self.summary_adapter is not None else None
            ),
            "parser_backends": tuple(
                sorted({str(item.metadata.get("parser_backend", "")) for item in evidence if item.metadata})
            ),
        }
        return _annotate_fidelity(evidence, fidelity)


class InferComArchGenMethod(InferComMethod):
    name = "InferCom+ArchGen"
    use_archgen = True


class HCPMethod(BaseCompletionMethod):
    name = "HCP"

    def __init__(
        self,
        *,
        top_k: int = 5,
        top_p: float = 0.1,
        profile: str = "adapted",
        dependency_graph: Mapping[str, Sequence[str]] | None = None,
        dependency_source: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if profile not in {"adapted", "upstream", "faithful_port"}:
            raise ValueError("HCP profile must be 'adapted', 'upstream', or 'faithful_port'")
        if top_k < 0:
            raise ValueError("top_k cannot be negative")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        self.top_k = top_k
        self.top_p = top_p
        self.profile = profile
        self.dependency_graph = (
            None
            if dependency_graph is None
            else {path: tuple(dependencies) for path, dependencies in dependency_graph.items()}
        )
        self.dependency_source = (
            "safe_prefix_tree_sitter_import_resolution"
            if dependency_graph is None
            else dependency_source or "provided_unverified"
        )

    def fidelity_for(self, language: str) -> MethodFidelity:
        if self.profile == "adapted":
            return MethodFidelity.ADAPTED
        if self.profile == "upstream" and language == "python":
            return MethodFidelity.UPSTREAM
        return MethodFidelity.FAITHFUL_PORT

    def _validate_embedding_profile(self, task: CompletionTask) -> None:
        verified_java_sources = {"enre", "enre_file_graph", "tree-sitter-java", "tree_sitter_java"}
        if (
            task.language == "java"
            and self.profile != "adapted"
            and (self.dependency_graph is None or self.dependency_source not in verified_java_sources)
        ):
            raise RuntimeError(
                "HCP Java faithful_port requires a dependency graph with explicit "
                "tree-sitter/ENRE provenance; an unverified prefix-regex mapping cannot "
                "claim faithful_port. "
                "use profile='adapted' only for smoke runs"
            )
        if self.profile != "upstream" or task.language != "python":
            return
        if self.embedder is None or self.embedder.model_id != "text-embedding-ada-002":
            raise RuntimeError(
                "HCP Python upstream fidelity requires an independently configured "
                "text-embedding-ada-002 embedder; use profile='adapted' for no-api smoke"
            )

    def retrieve(
        self,
        task: CompletionTask,
        repository: TaskVisibleRepositoryProtocol,
        scope: CandidateScope | None = None,
    ) -> Sequence[EvidenceFragment]:
        self._validate_embedding_profile(task)
        fidelity = self.fidelity_for(task.language)
        allowed_paths = self._allowed_paths(task, scope)
        dependency_paths: Sequence[str] | None
        dependency_source = self.dependency_source
        if self.profile == "upstream" and task.language == "python" and dependency_source == "provided_unverified":
            # The runner's historical mapping was a stem-regex approximation.
            # Ignore it rather than silently calling it HCP's parser output.
            dependency_paths = None
            dependency_source = "safe_prefix_tree_sitter_import_resolution"
        else:
            dependency_paths = None if self.dependency_graph is None else self.dependency_graph.get(task.file_path, ())
        evidence = hcp_retrieve(
            self._get_index(repository),
            target_path=task.file_path,
            query=self._retrieval_query(task, scope),
            language=task.language,
            allowed_paths=allowed_paths,
            top_k=self.top_k,
            top_p=self.top_p,
            fidelity=fidelity,
            embedder=self.embedder,
            dependency_paths=dependency_paths,
        )
        self.retrieval_metadata[task.task_id] = {
            "profile": self.profile,
            "embedding_profile": self.embedder.model_id if self.embedder else "deterministic-lexical-surrogate",
            "top_k": self.top_k,
            "top_p": self.top_p,
            "selection_unit": "function",
            "dependency_source": dependency_source,
            "source_revision": "HCP-Coder@b267a7cd5d50ac562a395647457f55ca00f3e1b9",
            "safe_query_deviation": "prefix_last_10_lines_no_suffix",
            "parser_backends": tuple(
                sorted({str(backend) for item in evidence for backend in item.metadata.get("parser_backends", ())})
            ),
        }
        return evidence


class HCPArchGenMethod(HCPMethod):
    name = "HCP+ArchGen"
    use_archgen = True


def build_method_registry(
    *,
    generator: CodeGenerator | None = None,
    embedder: TextEmbedder | None = None,
    draft_generator: CodeGenerator | None = None,
    seed: int = 0,
    chunk_size: int = 300,
    random_context_tokens: int = 4096,
    token_counter: Callable[[str], int] | None = None,
    infercom_per_channel: int = 4,
    hcp_top_k: int = 5,
    hcp_top_p: float = 0.1,
    reacc_profile: str = "adapted",
    infercom_profile: str = "adapted",
    hcp_profile: str = "adapted",
    hcp_dependency_graph: Mapping[str, Sequence[str]] | None = None,
    hcp_dependency_source: str | None = None,
    reacc_dense_adapter: ReACCDenseAdapter | None = None,
    reacc_sparse_adapter: ReACCSparseAdapter | None = None,
    infercom_summary_adapter: InferComSummaryAdapter | None = None,
    shared_shards: MutableMapping[tuple[str, int], tuple[WhitespaceChunk, ...]] | None = None,
    shared_function_shards: (
        MutableMapping[FunctionShardKey, tuple[FunctionRecord, ...]] | None
    ) = None,
    request_metadata: Mapping[str, Any] | None = None,
) -> OrderedDict[str, BaseCompletionMethod]:
    """Construct all methods in the paper's locked presentation order."""

    methods: tuple[BaseCompletionMethod, ...] = (
        ZeroShotMethod(
            generator=generator,
            embedder=embedder,
            seed=seed,
            chunk_size=chunk_size,
            shared_shards=shared_shards,
            shared_function_shards=shared_function_shards,
            request_metadata=request_metadata,
        ),
        InFileOnlyMethod(
            generator=generator,
            embedder=embedder,
            seed=seed,
            chunk_size=chunk_size,
            shared_shards=shared_shards,
            shared_function_shards=shared_function_shards,
            request_metadata=request_metadata,
        ),
        RandomAllMethod(
            context_token_budget=random_context_tokens,
            token_counter=token_counter,
            generator=generator,
            embedder=embedder,
            seed=seed,
            chunk_size=chunk_size,
            shared_shards=shared_shards,
            shared_function_shards=shared_function_shards,
            request_metadata=request_metadata,
        ),
        ReACCMethod(
            profile=reacc_profile,
            dense_adapter=reacc_dense_adapter,
            sparse_adapter=reacc_sparse_adapter,
            generator=generator,
            embedder=embedder,
            seed=seed,
            chunk_size=chunk_size,
            shared_shards=shared_shards,
            shared_function_shards=shared_function_shards,
            request_metadata=request_metadata,
        ),
        InferComMethod(
            profile=infercom_profile,
            summary_adapter=infercom_summary_adapter,
            draft_generator=draft_generator,
            per_channel=infercom_per_channel,
            generator=generator,
            embedder=embedder,
            seed=seed,
            chunk_size=chunk_size,
            shared_shards=shared_shards,
            shared_function_shards=shared_function_shards,
            request_metadata=request_metadata,
        ),
        HCPMethod(
            profile=hcp_profile,
            top_k=hcp_top_k,
            top_p=hcp_top_p,
            dependency_graph=hcp_dependency_graph,
            dependency_source=hcp_dependency_source,
            generator=generator,
            embedder=embedder,
            seed=seed,
            chunk_size=chunk_size,
            shared_shards=shared_shards,
            shared_function_shards=shared_function_shards,
            request_metadata=request_metadata,
        ),
        ReACCArchGenMethod(
            profile=reacc_profile,
            dense_adapter=reacc_dense_adapter,
            sparse_adapter=reacc_sparse_adapter,
            generator=generator,
            embedder=embedder,
            seed=seed,
            chunk_size=chunk_size,
            shared_shards=shared_shards,
            shared_function_shards=shared_function_shards,
            request_metadata=request_metadata,
        ),
        InferComArchGenMethod(
            profile=infercom_profile,
            summary_adapter=infercom_summary_adapter,
            draft_generator=draft_generator,
            per_channel=infercom_per_channel,
            generator=generator,
            embedder=embedder,
            seed=seed,
            chunk_size=chunk_size,
            shared_shards=shared_shards,
            shared_function_shards=shared_function_shards,
            request_metadata=request_metadata,
        ),
        HCPArchGenMethod(
            profile=hcp_profile,
            top_k=hcp_top_k,
            top_p=hcp_top_p,
            dependency_graph=hcp_dependency_graph,
            dependency_source=hcp_dependency_source,
            generator=generator,
            embedder=embedder,
            seed=seed,
            chunk_size=chunk_size,
            shared_shards=shared_shards,
            shared_function_shards=shared_function_shards,
            request_metadata=request_metadata,
        ),
    )
    registry = OrderedDict((method.name, method) for method in methods)
    if tuple(registry) != METHOD_ORDER:  # defensive guard against accidental reorder/rename
        raise AssertionError("method registry order no longer matches the locked protocol")
    return registry


def get_method(
    name: str,
    **kwargs: Any,
) -> BaseCompletionMethod:
    """Create one named method while preserving the canonical configuration."""

    display_name = METHOD_SLUG_TO_NAME.get(name, name)
    try:
        return build_method_registry(**kwargs)[display_name]
    except KeyError as error:
        choices = (*METHOD_ORDER, *METHOD_SLUG_TO_NAME)
        raise KeyError(f"unknown method {name!r}; choose one of {choices}") from error
