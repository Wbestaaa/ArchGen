# Baseline method facade

This package is the stable public import surface for the six baseline families
and their three ArchGen-augmented counterparts. The implementations live in
[`archgen.methods`](../methods.py); the small modules here group those classes
by paper method and expose the locked nine-method registry without duplicating
retrieval or generation logic.

All methods consume only a method-visible `CompletionTask`, a
`TaskVisibleRepositoryProtocol`, and, for augmented rows, a task-bound
`CandidateScope`. An `EvaluationLabel`, `groundtruth`, and `right_context` are
absent from every method signature.

## Package files

| File | Public surface |
|---|---|
| [`simple.py`](simple.py) | `ZeroShotMethod`, `InFileOnlyMethod`, and `RandomAllMethod`. |
| [`reacc.py`](reacc.py) | `ReACCMethod` and `ReACCArchGenMethod`. |
| [`infercom.py`](infercom.py) | `InferComMethod` and `InferComArchGenMethod`. |
| [`hcp.py`](hcp.py) | `HCPMethod` and `HCPArchGenMethod`. |
| [`registry.py`](registry.py) | `METHOD_ORDER`, slug/display-name mapping, `build_method_registry`, and `get_method`. |
| [`__init__.py`](__init__.py) | Re-exports all supported method classes and registry helpers. |

## Locked method matrix

| Order | Slug | Display name | Retrieval and prompt contract |
|---:|---|---|---|
| 1 | `zero_shot` | Zero-Shot | Performs no retrieval and constructs the generation prompt from the benchmark's original query prefix only. |
| 2 | `infile_only` | InFile-Only | Uses the validated complete cursor prefix. It never reads the current target file to widen context and never exposes the suffix. |
| 3 | `random_all` | Random-All | Selects non-target 300-whitespace-token blocks through a task-seeded permutation without replacement, bounded by the configured context-token budget. |
| 4 | `reacc` | ReACC | Combines dense and sparse scores over official-style chunks. Python upstream uses sealed exact-return FAISS/BEIR artifacts; other profiles are explicitly adapted or faithful ports. |
| 5 | `infercom` | InferCom | Generates a draft inside Fine Retrieval, then retrieves Top-4 UER and Top-4 FSR function evidence. Upstream Python requires sealed function/query summaries and live-verified drafts. |
| 6 | `hcp` | HCP | Retrieves function evidence through a dependency hierarchy with configured Top-K/Top-P compression and a safe prefix-only query window. |
| 7 | `reacc_archgen` | ReACC+ArchGen | Runs the same ReACC profile and budgets, restricted by the ArchGen candidate scope; intent affects retrieval only in modes that explicitly allow it. |
| 8 | `infercom_archgen` | InferCom+ArchGen | Runs the same InferCom profile and channel limits within the ArchGen scope, with mode-controlled intent/context exposure. |
| 9 | `hcp_archgen` | HCP+ArchGen | Runs the same HCP profile and Top-K/Top-P controls within the ArchGen scope. |

`METHOD_ORDER` is part of the experimental protocol. Configuration validation
and registry construction both reject accidental reordering or renaming.

## Fidelity profiles

The fidelity label is an experimental result field, not a cosmetic alias.

| Fidelity | Meaning |
|---|---|
| `native` | Repository-owned definition for Zero-Shot, InFile-Only, and Random-All. These three methods have no upstream/adapted switch. |
| `adapted` | Deterministic or local implementation used for smoke tests and diagnostic pilots. It cannot be presented as upstream replication. |
| `upstream` | Python external baseline whose pinned source semantics, task artifacts, model/backend identities, conversion manifests, and producer receipts all pass formal validation. |
| `faithful_port` | Java port used where the published baseline supports Python only. The port retains the algorithmic controls but records the language adaptation explicitly. |

Profile-specific requirements are enforced at runtime:

- ReACC Python upstream requires the pinned source revision, max-over-eight
  dense adapter, exact FAISS returned order, and BEIR/Elasticsearch sparse
  adapter. Its fixed combination formula is `100*dense + 1.1*BM25`.
- ReACC faithful port requires the dedicated pinned ReACC retriever; UniXcoder
  is not accepted as a substitute.
- InferCom formal profiles require a real draft generator and the pinned
  UniXcoder function retriever. Python upstream additionally requires the
  locked summary adapter.
- HCP Python upstream requires the separately configured
  `text-embedding-ada-002` embedder. Java faithful port requires dependency
  provenance from ENRE or Tree-sitter rather than an unverified regex graph.
- HCP records the required safe deviation: its query uses only visible prefix
  lines and never suffix/query-after-cursor content.

See [`configs/README.md`](../../../configs/README.md) for the concrete profiles
used by main, pilot, and smoke experiments, and
[`docs/official_baselines.md`](../../../docs/official_baselines.md) for the
external artifact chain.

## ArchGen pairing invariant

Each augmented method subclasses its corresponding baseline and changes only
`use_archgen = True`. The strict configuration model requires each pair to
share profile, fidelity, retrieval Top-K, context budget, chunk size, and
method-specific options.

The ArchGen mode controls what changes:

| Mode | Fine-retrieval scope | Intent in retrieval query | Architecture context in final prompt |
|---|---:|---:|---:|
| `scope_only` | Yes | No | No |
| `scope_intent` | Yes | Yes | No |
| `full_archgen` | Yes | Yes | Yes |

Every augmented method validates that the `CandidateScope.task_id` matches the
current task and removes the current target from allowed retrieval paths.
Missing or mismatched scope fails rather than silently degrading to the
baseline.

## Lifecycle and stage ownership

Every method follows the `CompletionMethod` protocol:

```text
prepare_repository -> build_index -> retrieve -> construct_prompt
                   -> generate -> evaluate
```

- Repository preparation and reusable shard construction are owned by the
  unified runner's Fine Offline span.
- Retrieval is invoked through
  [`Stage 4`](../stages/step4_fine_retrieval/service.py) and returns an immutable
  evidence tuple.
- Prompt construction and prediction are invoked through
  [`Stage 5`](../stages/step5_code_generation/service.py).
- Evaluation is an outer capability that resolves labels by task ID. The
  method receives scores, not the raw reference.
- Provider, embedding, artifact, dependency, and draft adapters are injected by
  the runner. The safe default generator returns an empty response and performs
  no network operation.

## Public API example

```python
from archgen.baselines import METHOD_ORDER, get_method

method = get_method(
    "random_all",
    seed=42,
    chunk_size=300,
    random_context_tokens=4096,
)
assert method.name == METHOD_ORDER[2]
```

For a complete run, prefer the unified CLI and a reviewed configuration rather
than manually assembling adapters. Direct construction is intended for tests,
extensions, and small deterministic examples.

## Shared caches and leakage boundary

Methods can share repository-level whitespace-chunk and function-record shards
for efficiency. Cache keys include the task-visible repository revision and
language/path identity. The current target is excluded before lookup and is
never inserted as a full-content shard. A target file may participate as a
non-current file for another task only through that other task's safe view.

Random-All, ReACC, InferCom, and HCP therefore reuse preprocessing without
sharing evaluator labels, suffixes, prompts, predictions, or task-specific
prefix overlays.

## Relevant tests

- [`tests/unit/test_methods.py`](../../../tests/unit/test_methods.py) checks
  method behavior, deterministic sampling, profiles, and pair invariants.
- [`tests/unit/test_runner_baseline_wiring.py`](../../../tests/unit/test_runner_baseline_wiring.py)
  checks adapter construction and runner wiring.
- [`tests/regression/test_baseline_protocol_parity.py`](../../../tests/regression/test_baseline_protocol_parity.py)
  checks locked baseline protocol behavior.
- [`tests/leakage/test_canary_boundaries.py`](../../../tests/leakage/test_canary_boundaries.py)
  verifies that evaluator-only content cannot reach retrieval or prompts.
