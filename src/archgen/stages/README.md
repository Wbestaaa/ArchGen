# ArchGen five-stage services

This package is the canonical, evaluator-free implementation boundary for the
five stages described by ArchGen. Each stage has one small public service
module, receives explicit typed inputs, and returns an immutable domain object.
New scientific code should use these services instead of calling private
helpers in `runner.py`.

The stable flow is:

```text
safe repository inputs
  -> ArchitectureRecoveryOutput
  -> ModuleIndexOutput
  -> CandidateScope
  -> tuple[EvidenceFragment, ...]
  -> Prediction
```

`EvaluationLabel`, `groundtruth`, and `right_context` do not appear in any
stage contract. Evaluation is an outer application concern after Stage 5.

## Package map

| Path | Responsibility |
|---|---|
| [`contracts.py`](contracts.py) | Immutable Stage 1/2 outputs and callback/protocol types shared between stages. |
| [`registry.py`](registry.py) | Stable stage identifiers, display names, ordering, package names, and input/output metadata. |
| [`step1_architecture_recovery/service.py`](step1_architecture_recovery/service.py) | Safe file abstraction, summary/embedding callbacks, and architecture recovery. |
| [`step2_module_indexing/service.py`](step2_module_indexing/service.py) | Immutable module index construction from exact Stage 1 evidence. |
| [`step3_coarse_retrieval/service.py`](step3_coarse_retrieval/service.py) | Intent-aware module ranking, related-module lookup, and candidate-scope creation. |
| [`step4_fine_retrieval/service.py`](step4_fine_retrieval/service.py) | Method-bound retrieval over a task-visible repository and optional scope. |
| [`step5_code_generation/service.py`](step5_code_generation/service.py) | Prompt construction and prediction generation as separate operations. |
| [`__init__.py`](__init__.py) | Re-exports stage definitions, contracts, and service functions. |

Each step package also has an `__init__.py` that exposes only its supported
service functions.

## Stage contracts

| Order | Stage and service | Input | Output | Core guarantees |
|---:|---|---|---|---|
| 1 | **Architecture Recovery** — `run_architecture_recovery` | Safe file paths, directed file relations, masked skeletons, opaque target paths, `FusionConfig`, and injected summary/embedding callbacks | `ArchitectureRecoveryOutput` | Normalizes and stably sorts paths; rejects unknown opaque paths, relations touching opaque targets, and relations outside the repository view; summarizes and embeds only non-opaque files; preserves targets as path-only graph nodes. |
| 2 | **Module Index** — `run_module_indexing` | One exact `ArchitectureRecoveryOutput`, module-summary and embedding callbacks, token budget, and optional limits | `ModuleIndexOutput` | Indexes every recovered module exactly once; preserves Stage 1 provenance; defaults to five representative paths and five strongest neighbors; delegates deterministic ordering and budget truncation to the index builder. |
| 3 | **Coarse Retrieval** — `run_coarse_retrieval` | Method-visible task, `ModuleIndexBundle`, safe intent text/vector, and `CoarseConfig` | `CandidateScope` | Mixes semantic and structural module evidence, applies Auto or fixed budget, returns stable task-bound module/file ranking, and never receives evaluator data. |
| 4 | **Fine Retrieval** — `run_fine_retrieval` | Method-visible task, `TaskVisibleRepositoryProtocol`, optional `CandidateScope`, and one `CompletionMethod` | Immutable evidence tuple | Calls only the selected method's retrieval boundary and freezes evidence order. Current-target exclusion and cache-safe views are capabilities of the supplied repository/index. |
| 5 | **Code Generation** — `construct_prompt`, then `run_code_generation` | Method-visible task, immutable evidence, optional scope, selected method, and already constructed prompt | Prompt string, then `Prediction` | Keeps prompt construction independently auditable; invokes the method generator only after the prompt is fixed; returns prediction text, prompt, evidence, and provenance without resolving labels. |

The machine-readable version of this table is `STAGE_DEFINITIONS`. Inspect it
without running an experiment:

```bash
PYTHONPATH=src .venv/bin/python -m archgen stages
PYTHONPATH=src .venv/bin/python -m archgen stages --json
```

## Stage 1: Architecture Recovery

`ArchitectureRecoveryOutput` contains:

- the recovered file fusion graph, stable module membership, and directed
  module dependency graph;
- a skeleton mapping for all known paths, with a fixed content-withheld marker
  for opaque benchmark targets;
- file-responsibility summaries for non-opaque files only;
- the exact frozen set of opaque paths.

The contract verifies that skeleton/summary keys belong to graph nodes and that
no opaque path has a file-responsibility summary. Embeddings must be finite.
Directory, static-relation, and semantic fusion behavior is configured through
`FusionConfig`; the service does not invent alternate defaults.

The shared architecture is intentionally repository-level. Every benchmark
target path in the selected dataset is opaque here, even when it is not the
current task, so shared summaries and vectors cannot encode an answer suffix.

## Stage 2: Module Index

`ModuleIndexOutput` retains its exact Stage 1 object and exposes convenient
read-only properties for architecture, skeletons, file responsibilities, and
opaque paths. Its validation requires the module records to have unique IDs and
to cover the recovered module set exactly.

The injected module summarizer receives a deterministic, token-budgeted module
description assembled from safe file responsibilities and structural evidence.
The injected embedder encodes the resulting module summary. Representative
paths and incoming/outgoing neighbors are retained with stable ordering and
original evidence.

## Stage 3: Coarse Retrieval

`run_coarse_retrieval` delegates the scoring protocol to
[`archgen.coarse`](../coarse.py). The default main configuration uses
`lambda=0.5`, Auto budget, `alpha=0.5`, `B_min=1`, `B_max=5`, and `rho=0.5`, but
the service accepts an explicit `CoarseConfig` so ablations remain declarative.

`select_related_modules` is a companion service for prompt construction. It
returns only indexed, positive-strength bidirectional neighbors, defaults to a
limit of five, and rejects a missing current module or an inconsistent module
graph.

The resulting `CandidateScope` binds the ranking to one task and records the
current module, selected modules, allowed files, intent, mode, and scoring
evidence. Augmented methods validate this task binding before retrieval.

## Stage 4: Fine Retrieval

Stage 4 intentionally knows nothing about ReACC, InferCom, or HCP internals. It
accepts the common `CompletionMethod` protocol and returns exactly the evidence
sequence produced by that method as an immutable tuple. The method families are
documented in [`../baselines/README.md`](../baselines/README.md).

The unified runner owns Fine Offline preparation, reusable shard caches,
upstream artifact adapters, and timing spans. Stage 4 owns the scientific
online retrieval call. This separation prevents provider ledgers, resume logic,
or artifact publication from changing retrieval semantics.

## Stage 5: Code Generation

Prompt construction and provider generation are separate public functions so
tests and leakage audits can inspect the final prompt without making a model
request. `construct_prompt` supplies task, evidence, and scope to the method;
`run_code_generation` supplies the fixed prompt and evidence to its generator.

Whether scope intent or architecture context enters a prompt is controlled by
the resolved `ArchGenMode`, not by the stage service. Provider choice, token
accounting, retries, request ledgers, resume, and cost limits remain injected
application concerns.

## Application ownership versus scientific ownership

| Concern | Owner |
|---|---|
| Scientific graph recovery, indexing, module ranking, method retrieval, and prompt/generation transformations | The five stage services and their delegated domain modules |
| Dataset label split and task-visible repository construction | Loader and task-view layer |
| ENRE process execution and raw receipts | Unified runner/static-analysis adapter |
| Provider clients, token accounting, retries, cost guard, and request ledger | Unified runner/model adapters |
| Offline/online nested wall-clock spans | Unified runner/timing layer |
| Resume, write-once artifacts, checksums, and run manifests | Unified runner/artifact store |
| EM, ES, ID-F1, and access to `EvaluationLabel` | Outer evaluator only |

Root modules such as [`recovery.py`](../recovery.py),
[`indexing.py`](../indexing.py), [`coarse.py`](../coarse.py), and
[`pipeline.py`](../pipeline.py) remain implementation/compatibility surfaces.
The stage services are the supported orchestration boundary.

## Minimal programmatic flow

```python
from archgen.stages import (
    construct_prompt,
    run_architecture_recovery,
    run_code_generation,
    run_coarse_retrieval,
    run_fine_retrieval,
    run_module_indexing,
)

# Callers provide safe repository inputs, explicit configs, and injected
# summarizer/embedder/method implementations. Evaluator labels are never passed.
```

For complete experiments, use the CLI runner rather than manually reconstructing
the lifecycle. Direct service calls are intended for tests, algorithm work, and
small controlled integrations.

## Failure and edge behavior

- Empty repositories, single-file repositories, edgeless graphs, empty
  summaries, candidate shortages, and tied scores are handled by the delegated
  scientific modules with deterministic outputs.
- Contract inconsistencies fail immediately; a stage does not silently drop an
  opaque path, unknown relation, duplicate module, missing scope, or non-finite
  vector.
- Stage services do not catch provider or adapter failures to manufacture a
  prediction. The runner records a failed task and the evaluator scores its
  empty prediction according to the experiment protocol.
- No stage writes an artifact directly. The runner serializes and seals outputs
  after their contracts validate.

## Relevant tests

- [`tests/unit/test_stage_services.py`](../../../tests/unit/test_stage_services.py)
  exercises the typed service flow.
- [`tests/unit/test_stage4_stage5_services.py`](../../../tests/unit/test_stage4_stage5_services.py)
  checks the retrieval/generation boundary.
- [`tests/unit/test_stage_cli.py`](../../../tests/unit/test_stage_cli.py) checks
  registry output.
- [`tests/integration/test_mini_pipeline.py`](../../../tests/integration/test_mini_pipeline.py)
  runs the miniature end-to-end pipeline.
- [`tests/leakage/test_canary_boundaries.py`](../../../tests/leakage/test_canary_boundaries.py)
  verifies evaluator-only canaries cannot cross stage boundaries.
