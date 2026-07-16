# ArchGen experimental protocol

Version: `archgen-v1`
Protocol snapshot: 2026-07-16

This is the normative protocol for future runs. It does not assert that the full experiment has been executed. When code, configuration, and this document disagree, the run is invalid until the disagreement is resolved and recorded; silently choosing one is not permitted.

## 1. Experimental unit and safety boundary

The dataset loader creates a runner-owned pair:

- `CompletionTask`: task ID, repository, language, target path, original query `prefix`, optional complete safe `cursor_prefix` from file start to cursor, safe line metadata, and non-label metadata.
- `EvaluationLabel`: ground truth, right context, and evaluator metadata.

Only `CompletionTask` may enter a method, retriever, prompt builder, embedder, summarizer, or generator. `EvaluationLabel` is held by the evaluator until scoring. Method metadata rejects keys such as `groundtruth`, `right_context`, `suffix`, `answer`, and `completion`.

For each repository, the union of all benchmark target paths is declared before offline work:

- `SharedSafeRepository` exposes those targets as path-only nodes.
- Offline ENRE relations touching a target are discarded.
- No target skeleton, body, responsibility summary, summary prompt, or embedding is produced.
- `TaskVisibleRepository` exposes only the task-local safe overlay for the current target and exposes other source files normally. Zero-Shot uses the original query `prefix`; InFile-Only requires the independent complete `cursor_prefix`. The loader may prove the two byte-identical only from method-visible `context_start_lineno=0`; otherwise missing `cursor_prefix` fails closed without opening the target file.
- Fine indexes are per-file shards. Fine Offline fills a method/repository in-process cache only from paths that are non-current in the view used to load them; a current prefix overlay is task-local and is never inserted. Retrieval excludes the current target before shard loading.

Every task is audited for its complete answer, suffix, task-unique identifiers, and test canaries. Leakage checks cover summary inputs, embeddings' source text, module records, retrieved evidence, provider requests, prompts, and serialized artifacts. A match fails the task/run closed; it is not merely logged as a warning.

Fidelity and safety are orthogonal. Python `upstream` means that the locked algorithm/source/artifact contract is used inside the safe task view; it does not authorize historical suffix, query-after-cursor or current-target-inclusive indexes. Every `resolved_execution.json` therefore embeds the exact machine-generated `archgen.safety-protocol.v1`. ReACC declares a current-target-excluded corpus plus prefix-only query; InferCom declares a current-target-excluded function database plus prefix-only draft/UER/FSR queries; HCP declares removed suffix/query-after-cursor plus task-visible dependency extraction. The same `safety_deviations` array is bound into each method record and final method commit. Formal reporting reconstructs the expected disclosure from the resolved config and rejects absence or drift.

## 2. Five stages

### Stage 1 — Architecture Recovery

Canonical service: `archgen.stages.step1_architecture_recovery.run_architecture_recovery`.

1. Enumerate normalized Python or Java source paths in stable lexical order.
2. Parse ENRE entities and map nested entities to their owning file.
3. Retain typed directed cross-file counts for Import, Inherit, Implement, Contain, Define, and Use.
4. Build body-free structural skeletons and safe file-responsibility summaries for non-target files.
5. Encode summaries with UniXcoder.
6. Build an undirected file fusion graph from directory, symmetrized static, and semantic signals.
7. Run NetworkX CNM greedy modularity with `resolution=1.0`.
8. Assign stable module IDs from the sorted member-path set.
9. Aggregate original directed file relations, not fusion edges, into a normalized directed module graph.

The fusion weights are `beta_d=beta_r=beta_s=1/3` and relation-type weights are all `1`. The main semantic graph is union-kNN with `k=10` and raw cosine threshold `0.2`. `threshold` and global `topk` remain explicit alternatives. The cosine is converted to `(1+cosine)/2` only after raw-threshold candidate selection.

CNM is not forced to match the number of directories. Empty repositories return no modules; one file returns one module; an edgeless multi-file graph returns deterministic singleton modules.

### Stage 2 — Software Module Indexing

Canonical service: `archgen.stages.step2_module_indexing.run_module_indexing`.

Each module stores:

- stable module ID and sorted member paths;
- five representative paths selected by descending weighted degree, then path depth and lexical path;
- safe file-responsibility summaries;
- up to five neighbors selected by combined incoming/outgoing strength, with both directions retained;
- the ordered, budget-truncated summary input;
- one concise module summary and its normalized UniXcoder vector;
- raw evidence and provenance needed to reconstruct the entry.

Evidence is ordered before truncation and cannot be reordered to fit more tokens. Empty safe responsibilities yield an empty deterministic summary unless an approved summarizer is configured. Architecture/index artifacts are scoped to the immutable run and resolved configuration; the implementation does not claim a persistent cross-run summary or embedding cache. Model/checkpoint identity is captured in `models.json`.

### Stage 3 — Coarse-grained Module Retrieval

Canonical service: `archgen.stages.step3_coarse_retrieval.run_coarse_retrieval`.

The runner infers a concise intent from safe architectural context and the prefix, then embeds it. The current module is always retained. For each external module:

    semantic = (1 + cosine(intent_vector, module_vector)) / 2
    structural = (weight(current, candidate) + weight(candidate, current)) / max_bidirectional_strength
    hybrid = lambda * semantic + (1 - lambda) * structural

Zero vectors and zero structural denominators score `0`. Stable ties use module ID.

The default Auto external budget is:

    delta = directed_module_edges / module_count
    B_cand = alpha * sqrt(module_count) * (1 + delta)
    B_cap = min(B_max, floor(rho * (module_count - 1)), module_count - 1)
    B_ext = min(B_cap, max(B_min, ceil(B_cand)))

Defaults are `lambda=0.5`, `alpha=0.5`, `B_min=1`, `B_max=5`, and `rho=0.5`. A repository with zero or one module has zero external budget. Fixed K is clamped to the number of external modules.

For Python upstream ReACC+ArchGen, the online scope also determines the external retriever corpus and therefore must exist before the ReACC artifacts can be generated. The protocol is deliberately two-stage:

1. `scripts/stage_archgen_scopes.py` builds the complete leakage-safe shared architecture, performs the real intent calls, computes every exact `CandidateScope`, and publishes one immutable dataset-level replay with task/view/repository identities and a scope-protocol fingerprint. Its staging run separately seals the request ledger and raw timing receipts. This is a separately authorized preparation run with its own positive cost limit and `CONFIRM_ARCHGEN_SCOPE_STAGE=YES` gate.
2. The formal experiment config binds that artifact and complete SHA-256 through `archgen_scope_replay.mode=live_verify`. The experiment still performs the normal live intent embedding/ranking path and compares task ID, module, intent, budget, allowed files and mode exactly with the seal before retrieval/final generation. A mismatch fails closed; replay latency is never substituted for Coarse Retrieval timing.

The scope-protocol fingerprint includes every dataset/model/recovery/coarse/mode/tool control that can change a scope, but excludes runtime cost controls and downstream artifact paths/checksums. This avoids a circular identity in which adding the ReACC artifact SHA would invalidate the scope needed to build that artifact. The producer's complete config fingerprint remains recorded separately. Scope staging calls/tokens/cost are a preparation subtotal; formal shared architecture, live intents and the rest of the experiment retain their own measured/estimated cost.

Scope publication is crash-safe without becoming overwriteable. If the process dies after the exact replay bytes are published but before `stage_complete.json`, `--resume` reconstructs the replay and accepts the existing output only when the bytes are identical, then writes the completion marker. A different file, symlink, non-file or non-resume collision is rejected.

### Stage 4 — Fine-grained Code Fragment Retrieval

Canonical service: `archgen.stages.step4_fine_retrieval.run_fine_retrieval`.

`CandidateScope` expands selected modules into a stable allowed-file set. Each provider receives only `CompletionTask`, `TaskVisibleRepository`, and, for a `+ArchGen` row, `CandidateScope`. All providers exclude the current target shard.

Before online tasks, each indexed method performs shared Fine Offline work per repository:

1. build 300-whitespace-token shards once for files visible as non-current;
2. use an alternate safe task view when a benchmark target path must be cached as a non-current file;
3. never insert the active task's prefix-only shard into the shared mapping;
4. if a dense embedder is configured, batch-prewarm every shared corpus chunk through `CachingTextEmbedder`;
5. reuse cached corpus vectors online and encode only cache-missing query text.

The shard/vector cache is in-process and scoped to the method/profile and repository. It is not persisted or shared across runs, and ada/UniXcoder/ReACC vector spaces are never mixed.

- ReACC: 300-whitespace-token chunks, `100*dense + 1.1*BM25`, best chunk plus same-file continuation. Python `upstream` first exports current-target-excluded, reversible integer-ID input packs for the baseline and sealed `+ArchGen` scope. The pinned external environment returns controlled dense/sparse JSON; the main no-API converter verifies whole-file SHA values, task/view/query/corpus/chunk identity and external model/backend locks before publishing v2 JSON. Runtime v2 replay binds query and scoped-corpus hashes to the exact sparse return list at depth 1,000 and exact FAISS vector-hit list at depth 100; it never reconstructs upstream candidate sets from a full score table. The in-process Okapi path remains `faithful_port`.
- InferCom: safe draft, UER Top-4, FSR Top-4, API evidence, then final generation. Because FSR query summaries depend on the draft, a separately authorized staging run first seals task/view/prompt identity, the post-processed draft, provider/model/parameters, request ledger proof, and original timing. A no-API exporter then emits exact current-target-excluded function bodies and draft-derived FSR queries; the pinned external summary environment returns controlled raw JSON; a no-API converter verifies the input/raw whole-file SHA chain and explicit model/backend locks before publishing per-task summary artifacts and a conversion manifest. Formal `draft_mode=live_verify` repeats the live draft inside Fine Retrieval and requires exact equality with the seal before using prepared summaries. `sealed_replay` is preparation/diagnostic only and cannot supply formal online timing. The safe raw-body FSR port remains `faithful_port`.
- HCP: direct dependency context plus function-level selection. `Top-P=0.1` is a global function-score quantile, `Top-K=5` retains full function bodies inside that set, and the remaining selected functions become signature stubs. Java formal execution requires explicit tree-sitter/ENRE dependency provenance. The upstream suffix/query-after-cursor window is replaced by the last ten visible prefix lines and recorded as `safe_query_deviation`. Python upstream ada requests use explicit timeout/max-retry/backoff controls (main config: 60 seconds, four retries, 1–20 seconds); the SDK's hidden retries are disabled, each observed cache/network/retry state is timed, and a successful provider response is not resent after an ambiguous local persistence/accounting failure.

The main experiment process does not load upstream pickle and does not start the ReACC/InferCom original runtimes. Those runtimes are preparation-only, isolated producers of reviewed strict JSON. Every task artifact is bound by an immutable `archgen.baseline-artifact-lock/v1` manifest to kind, repository, task, task-visible revision, path and complete file SHA-256; the manifest itself, backend/model identities, staged ArchGen scope and fixed InferCom draft file are also checksum-pinned. These upstream locks establish algorithm/artifact identity only; the safety-protocol disclosure above remains mandatory.

Detailed profile restrictions are defined in `baseline_implementation_notes.md`.

### Stage 5 — Code Generation

Canonical services: `archgen.stages.step5_code_generation.construct_prompt` and `run_code_generation`. Evaluation is intentionally outside this stage.

All rows use the same backbone, decoding, input budget, output budget, code-only contract, and post-processing. The generator receives already-normalized evidence and cannot expand the search scope.

The DeepSeek main profile is:

| Field | Value |
|---|---|
| Base URL | `https://api.deepseek.com` |
| Model | `deepseek-v4-pro` |
| Thinking | `disabled` |
| Temperature / top-p / candidates | `0 / 1 / 1` |
| Input budget | `8,192 tokens` |
| Output cap | `32 tokens` |
| Tokenizer | `deepseek-ai/DeepSeek-V4-Pro` |
| Tokenizer revision | `b5968e9190ef611bbf34a7229255be88a0e937c1` |

UniXcoder uses the local checkpoint, CLS pooling, 512 tokens, float32 inference, and L2 normalization. Formal execution locks a non-placeholder revision, the exact weight SHA-256, the complete checkpoint-tree SHA-256 and a regular-tree check. The DeepSeek tokenizer binds both the pinned revision and a contained resolved-tree checksum because Hugging Face snapshots use symlinks; escaping/directory/special-file links fail closed. The local ReACC faithful-port checkpoint similarly locks its weight and regular tree. Python ENRE locks a regular source tree; Java ENRE locks a regular JAR. Configured and observed values are recorded in `models.json` and rechecked by formal reporting.

## 3. Methods and intervention modes

The locked row order is Zero-Shot, InFile-Only, Random-All, ReACC, InferCom, HCP, ReACC+ArchGen, InferCom+ArchGen, and HCP+ArchGen.

The three modes apply only to `+ArchGen` rows:

| Mode | Candidate scope | Intent in retrieval | Architecture/intent in final prompt |
|---|---:|---:|---:|
| `scope_only` | Yes | No | No |
| `scope_intent` | Yes | Yes | No |
| `full_archgen` | Yes | Yes | Yes: current module ID, its safe summary, intent |

`scope_only` is the main experiment. A baseline and its `+ArchGen` pair share every provider/generator setting and differ only at the selected boundary. Zero-Shot, InFile-Only, and Random-All do not receive `+ArchGen` variants.

## 4. Ablations

- Lambda sweep: `0.0, 0.1, ..., 1.0`; Auto budget fixed; report ID-F1 and timing from manifests.
- External-module sweep: fixed `K=0,1,2,3,4,5` plus Auto; `lambda=0.5`.
- `K=0` retains the current module and selects no external modules.
- Legacy prototype settings are a separate profile and cannot appear in either sweep.

## 5. Metrics

Main metrics follow CrossCodeEval commit `40c68d2b7ca2a8eae95d901ac80e6a540a84a53d`:

1. statement-level prediction post-processing for Python/Java;
2. comment removal;
3. Exact Match over stripped non-empty lines;
4. FuzzyWuzzy ratio Edit Similarity on a 0–100 scale;
5. set-based non-keyword identifier precision, recall, and F1 after string/comment removal.

Empty identifier denominators score zero. Main aggregation averages every dataset task. A failure is an empty prediction and remains in the denominator. `legacy_v0` is never combined with main metrics.

Where the paper prose/equations are abbreviated, the pinned evaluator is normative: statement truncation applies to the prediction; regex comment removal applies before line EM, ES and identifier extraction; ES is an integer-like FuzzyWuzzy ratio on the 0–100 scale rather than a 0–1 normalized edit distance; repeated identifiers are de-duplicated as sets for TP/FP/FN; and even an empty/empty identifier pair has zero precision, recall and F1 under the official denominator rules. These semantics are not replaced with a more conventional interpretation.

The exact upstream evaluator sources, Apache-2.0 license, notice, file hashes,
and commit provenance are vendored under `vendor/cceval/`. The executable
dependency-trimmed subset is `src/archgen/_vendor/cceval/core.py`; it removes
generation-only imports but preserves the upstream transformations and scoring
formulas. Formal Python statement processing requires Tree-sitter, and formal
ES requires FuzzyWuzzy. Missing/incompatible dependencies fail closed; no
lexical, AST, edit-distance, or `SequenceMatcher` substitute is selected.
Regression tests load the unmodified vendored source independently and assert
sample-level parity, including the real Tree-sitter Python path.

## 6. Timing

Timing uses nested wall-clock spans from a monotonic clock. Total spans are measured around the complete path and are never reconstructed by adding or subtracting components.

Offline spans:

- Coarse Offline
- Fine Offline
- Total Offline

Shared Architecture Recovery/Indexing is cold-executed exactly once before the method loop under its own independently measured Coarse Offline/Total Offline tree and serialized as `shared_architecture_timings.json`. Every architecture-using method then reads the same sealed bundle, so method order cannot make the first `+ArchGen` row absorb the cold build while later rows receive cache hits. Method-leaf Total Offline retains its cache-read Coarse Offline and its own Fine Offline. Reports must keep the shared cost separate or state an explicit amortization policy; they must not silently assign it to one method.

Online spans:

- Task View
- Intent API
- Intent Embedding
- Module Ranking
- Fine Retrieval
- Final Generation
- Total Online

Each raw event records start order, nesting, cache/warm-up/network flags, retry count, failure state, and non-secret metadata. Aggregates report count, mean, sample standard deviation, median, Q1, Q3, and IQR. Effectiveness defaults to one run; a separate timing configuration controls warm-ups and repetitions. InferCom's live draft request belongs to Fine Retrieval. ArchGen scope live verification remains inside the real Coarse Retrieval path. Historical staging timing is provenance only; replay does not sleep to emulate it and is never admitted as formal timing. The isolated ReACC/InferCom producer receipt records a separate `fine_offline_external_preparation` monotonic wall span; `resolved_execution.json` preserves it with `included_in_method_fine_retrieval=false`, and formal reporting rejects any attempt to inject that historical span into a method's task timing. On resume, all attempts remain in raw events, while summaries include successful attempts or, if a task never succeeds, only its final failed attempt.

## 7. Run, cache, resume, and cost rules

Outputs are write-once and rooted at:

    runs/<timestamp>-<run-id>/<language>/<method>/<config>/

Each leaf must be traceable through `run_manifest.json` to resolved configuration, Git and dependency state, dataset manifest, request ledger, predictions, metrics, raw timing events, timing summaries, and failures. The root also links `shared_architecture_timings.json`. `models.json` records the DeepSeek contract and all configured/observed tokenizer, checkpoint-weight, checkpoint-tree and ENRE locks; it is protected by a provenance sidecar. Reporting consumes manifests and rejects `results/`.

Task completion is append-only and crash recoverable. Each state is fsynced, binds the exact task/view/config execution fingerprint, and is revalidated by recomputing metrics and rerunning leakage audits before reuse. A torn final JSONL line may be ignored, but a malformed committed line fails closed. Successful states are skipped; failed states may be retried without discarding their raw timing history. Exact-byte artifact publication is idempotent and may repair a missing provenance sidecar, but conflicting bytes or provenance are never overwritten.

A method is finalized only by the last-written `method_manifest.json` with schema `archgen.method-commit.v1`. It binds the SHA-256 of predictions, metrics, timings, failures, task-state ledger and request ledger, as well as the exact method `safety_deviations`. Resume accepts a completed method only after verifying this commit, all six files and all sidecars. If a crash occurred before the commit, byte-identical already-published pieces may be completed and sealed; the commit is then published last. `run_manifest.json` remains the final run-level commit.

DeepSeek request fingerprints include the prompt, model, safe request metadata, and decoding fields; HCP embedding fingerprints include the model and exact input texts. HCP upstream `text-embedding-ada-002` billing uses that model's `tiktoken` encoding rather than the DeepSeek tokenizer; the encoding and reviewed positive price are prerequisites to cost reservation. Separately, `--resume` requires the original resolved configuration and may reuse only a successful matching ledger entry. Run provenance records the configuration hash/tool version. `--no-api` permits mock/cache-only behavior. `--dry-run` estimates calls, input/output tokens, elapsed time, and cost without sending provider requests. It reports ArchGen scope staging and InferCom draft staging as two separate preparation subtotals, reports the formal experiment subtotal without them, and also exposes an end-to-end planning total. `--max-cost` is a hard reservation before every real request; a non-positive default permits no paid call. Real scope staging requires `CONFIRM_ARCHGEN_SCOPE_STAGE=YES`; real draft staging requires `CONFIRM_INFERCOM_DRAFT_STAGE=YES`; full experiments require the separate `CONFIRM_FULL_EXPERIMENT=YES` gate and their own ceiling.

API keys are read only from environment variables. Keys must never be printed, hashed, serialized, embedded into remotes, or included in exception text. Provider failure records contain exception classes, not potentially secret-bearing messages.

## 8. Validity and completion conditions

The five-stage, nine-method experiment framework and its automated no-API acceptance gates are implemented. Gate success is a per-run fact and must be established by the current complete log and exit code; this document does not pre-claim it. CrossCodeEval data is an external input and is not distributed in this repository; in-repository synthetic fixtures cover integration boundaries but are not a paper reproduction. No full run or paid API request is authorized at this snapshot.

Formal execution remains fail-closed on the following external evidence:

1. complete Python/Java repository snapshots and dataset manifests must be confirmed manually; missing repositories shown by validation/dry-run cannot be filtered away and called a full run;
2. owners must confirm external rotation of every previously exposed provider/Git credential, because a repository scanner cannot prove revocation;
3. HCP must have an approved upstream-ada profile for the formal Python row; upstream requires a separate credential and reviewed positive embedding price, while deterministic adapted no-API smoke remains a different fidelity;
4. every source checkout must match its commit and canonical archive SHA-256 in `third_party.lock.json`;
5. exact upstream preparation evidence is required: a real ArchGen scope replay; ReACC input packs, controlled dense/sparse raw JSON and converted v2 returned-set artifacts; InferCom sealed drafts, summary input packs, controlled raw JSON and exact function/FSR-query summaries; conversion/task-lock manifests; and reviewed model/backend versions/checksums must be generated in the pinned isolated environments; source checksums alone do not establish these profiles;
6. ArchGen scope staging and InferCom draft staging each need their own approved estimate, positive hard ceiling and explicit acknowledgement, while formal timing requires `live_verify` rather than replay-only execution;
7. the run owner must copy every reviewed scope/draft/artifact-lock SHA-256 and external model/backend identity into the formal config; the repository intentionally does not invent or prefill unavailable evidence;
8. the full-experiment dry-run call/token/time estimate and a nonzero cost ceiling require owner approval.

Real API validation additionally rejects a missing DeepSeek key, non-positive cost ceiling, missing local model prerequisites, missing/mismatched weight/tree/source checksums, missing or mismatched scope/baseline/draft/lock artifacts, incomplete model/backend locks, non-`live_verify` formal scope/draft mode, unpriced/missing HCP upstream credentials, invalid HCP timeout/retry controls, an unavailable HCP ada `tiktoken` encoding, and an unavailable exact DeepSeek tokenizer. InferCom's locked commit and archive SHA-256 are verified; its outstanding formal inputs are generated artifacts and external approvals, not a missing main-run adapter. Data completeness and credential rotation remain explicit human checklist gates because code cannot establish them reliably.

Paper numbers must never be copied into run artifacts. Tables and figures are generated only from immutable, validated manifests.
