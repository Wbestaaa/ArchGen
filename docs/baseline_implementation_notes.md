# Baseline implementation and fidelity notes

This file defines what each experiment row means. Fidelity labels are part of the result and must be written to predictions and the run manifest; a row without a fidelity label is invalid.

## Locked upstream references

| Component | Repository | Locked revision | Role |
|---|---|---|---|
| ReACC | https://github.com/microsoft/ReACC | `5d998ffdf5599cbd1ed36bf56adeadb573eb8c78` | Chunking and hybrid retrieval protocol |
| InferCom | https://github.com/ZJU-CTAG/InferCom | `423e8c63ce16ca7122f27bc8a03659b4ccfa268d` | Draft, UER/FSR, API-evidence, final-generation protocol; sanitized independent official checkout |
| HCP-Coder | https://github.com/Hambaobao/HCP-Coder | `b267a7cd5d50ac562a395647457f55ca00f3e1b9` | Dependency hierarchy and pruning protocol |
| CrossCodeEval evaluator | https://github.com/amazon-science/cceval | `40c68d2b7ca2a8eae95d901ac80e6a540a84a53d` | Statement normalization, comment removal, EM, ES, and identifier F1 |

Checksums are never inferred from paper text. `third_party.lock.json` contains verified canonical archive SHA-256 values for ReACC, InferCom, HCP-Coder, and the CrossCodeEval evaluator. Unlocked historical snapshots are not distributed and cannot be used as the formal source identity.

The CrossCodeEval lock additionally records `vendor_path=vendor/cceval`, which retains
the exact required upstream files, Apache license/notice, and per-file hashes.
The formal wrapper directly uses the pinned runtime subset and fails closed if
the Tree-sitter Python grammar or FuzzyWuzzy path is unavailable; it never
silently selects the historical local metric implementation.

## Fidelity vocabulary

- `native`: an ArchGen control whose behavior is defined in this repository.
- `upstream`: the locked upstream profile for the supported upstream language and prerequisites. It does not mean that an arbitrary local reimplementation is byte-identical; provenance must identify the invoked adapter and source revision.
- `faithful_port`: a language port that preserves the published pipeline while replacing language-specific parsing/indexing.
- `adapted`: an explicitly changed profile, suitable for smoke or a separately reported experiment.
- `legacy_prototype`: historical behavior only; never combine it with main results.

`upstream` is an algorithm/source/artifact fidelity label inside ArchGen's task-safe view; it is not a claim that unsafe historical input capabilities were retained. `src/archgen/protocol.py` emits `archgen.safety-protocol.v1` into every resolved execution and repeats the applicable `safety_deviations` in each method record and final commit. ReACC must exclude the current task target's contents from its corpus and use a task-visible prefix-only query. InferCom must exclude the current task target from its function database and make draft/UER/FSR queries prefix-only. HCP must remove suffix/query-after-cursor and derive dependencies only from the task-visible repository. Formal reporting rejects missing or inconsistent disclosures even when the row otherwise has an `upstream` label.

The in-tree `src/archgen/methods.py` and `fine_retrieval.py` provide deterministic adapters and no-API operation. Formal Python adapters consume only strict, sealed JSON produced from the locked upstream environments; they do not start an upstream runtime or load pickle during the experiment. The unified runner records the configured fidelity in the run record and metrics, and records the effective method/profile/model information in prediction and evidence metadata. `models.json` records configured and observed tokenizer resolved-tree, UniXcoder/ReACC weight and checkpoint-tree, and Python/Java ENRE locks in addition to the run-level LLM contract. Non-tokenizer local trees must be regular (no symlink/special entry); the Hugging Face tokenizer snapshot permits only contained links resolving to controlled regular files. A declared label fails closed when its prerequisites are absent.

## Fixed method order and controls

The presentation and execution order is:

1. Zero-Shot
2. InFile-Only
3. Random-All
4. ReACC
5. InferCom
6. HCP
7. ReACC+ArchGen
8. InferCom+ArchGen
9. HCP+ArchGen

Zero-Shot receives only the benchmark's original safe query `prefix`. InFile-Only receives the separate complete safe `cursor_prefix` from file start to cursor, never the suffix. The loader may set `cursor_prefix=prefix` only when method-visible `context_start_lineno=0` proves the query starts at the first source line; otherwise an explicit `cursor_prefix` is required. Missing proof fails closed, and the implementation never reads the target file to manufacture wider context. Random-All partitions non-target files into 300-whitespace-token blocks and samples without replacement using a stable seed derived from the configured seed and task ID. Random-All must never load the current target shard.

## ReACC

The locked retrieval unit is a 300-whitespace-token block. Dense and BM25 values are combined as:

    score = 100 * dense + 1.1 * BM25

Retrieval returns the best block and, when present, its next block in the same file. ReACC+ArchGen upstream preparation first runs `stage_archgen_scopes.py` over the complete safe dataset. This separately authorized stage performs real architecture summary/intent work and seals the exact task/view-bound scope. The formal experiment requires the same artifact under `archgen_scope_replay.mode=live_verify`, recomputes the live scope inside Coarse Retrieval, and compares module, intent, budget, files and mode exactly. Its staging cost is separate from the formal experiment cost; replay latency is never reported as online time.

`export_reacc_input_pack.py` then emits immutable current-target-excluded integer-ID packs containing both the baseline corpus and the sealed `+ArchGen` corpus/query. Current-target exclusion occurs before shard reads, and both retrieval queries are derived only from the task-visible prefix (plus intent only in the modes that permit it). These are mandatory safety deviations recorded for both ReACC rows, not an adapted scorer. The pinned upstream environment may consume those packs and return only controlled dense/sparse JSON; any temporary pickle remains inside that environment. `convert_reacc_official_results.py` requires complete input/dense/sparse file SHA-256 locks and explicit model/backend identities, verifies every integer-ID/query/corpus/chunk/result-order binding, and publishes the two strict v2 files without overwrite.

Python `upstream` uses that v2 artifact contract: each query is bound to an exact scoped-corpus digest; sparse JSON seals the backend's ordered returned set at depth 1,000 plus its missing-score floor, and dense JSON seals all eight per-chunk scores plus the ordered FAISS vector-hit list at depth 100 before document-ID de-duplication. Consequently the runtime reproduces the upstream candidate sets and order rather than recomputing a top-k from a score table. Ties are accepted only through the sealed order and stable path/block key. Backend version/config checksum and retriever revision/weight checksum are mandatory locks.

The pinned ReACC CLS checkpoint plus in-process Okapi BM25 path remains a `faithful_port`; it is not used to fill an `upstream` row. Java is also `faithful_port` because retrieval/index processing is language-adapted. A deterministic local dense surrogate is allowed only for `--no-api` smoke and must not be mislabeled as a formal ReACC retriever profile.

For indexed methods, Fine Offline constructs a method/repository shared map of 300-token per-file shards. A task's current prefix overlay is never inserted into that map. A benchmark target path may enter the shared map only through another task view in which that path is non-current and therefore exposes ordinary repository content. When a dense embedder is configured, all shared corpus chunks are batch-encoded through `CachingTextEmbedder` during Fine Offline; online retrieval reuses those vectors and encodes only cache-missing queries. This cache is in-process and profile-specific, not a persistent cross-run artifact.

## InferCom

InferCom preserves this sequence:

1. create a draft completion from the safe prefix;
2. retrieve User-Example Retrieval (UER) evidence;
3. retrieve Function-Semantic Retrieval (FSR) evidence;
4. extract/construct API evidence;
5. perform final generation.

UER and FSR each retain Top-4. Because the FSR-query summary depends on the generated draft, Python `upstream` first stages and seals the exact post-processed draft with its task/view/prompt identity, provider/model/parameter contract, request-ledger proof and original timing. `export_infercom_summary_input_pack.py` then exports a function database that excludes the current task target before parsing and every exact draft-derived FSR query built only from task-visible prefix/draft data; these mandatory deviations apply equally to baseline and `+ArchGen`. The exporter validates the pinned official checkout/prompt identities and defaults to complete-dataset coverage. The isolated locked summary environment returns only controlled raw JSON. `convert_infercom_summary_results.py` binds input/raw whole-file SHA-256 values and explicit model/backend locks, validates response identities/hashes, and publishes per-task summaries plus a conversion manifest without overwrite.

During a formal run, `draft_mode: live_verify` performs the live draft request inside the Fine Retrieval wall-clock span and requires its post-processed bytes to equal the seal before consuming the prepared query summary. A mismatch fails the task; `sealed_replay` is preparation/diagnostic behavior and cannot stand in for formal online timing. Draft staging cost is an independent preparation subtotal and the formal live call is still counted.

The implemented safe function-level raw-body FSR path is `faithful_port`. Java is likewise `faithful_port`. The answer, suffix, and query-after-cursor are not inputs to any channel. Neither the main runner nor its loader executes InferCom pickle or calls the original runtime directly.

## HCP

HCP retains dependency-aware selection and hierarchical compression. `Top-P=0.1` is a global function-score quantile; within that selected function set, `Top-K=5` retains the strongest functions with full bodies and represents the remaining functions as signature stubs. Direct dependency files are removed from semantic candidates and appended as dependency context. Both controls act on functions, not files or generic chunks. The current-file query window is the last ten visible prefix lines; the upstream suffix half and all query-after-cursor behavior are prohibited, and dependency extraction is limited to the task-visible repository. These required leakage corrections are recorded both in evidence metadata and the locked method `safety_deviations`; they are disclosed safety deviations within the named profile, not evidence that suffix-using upstream behavior was reproduced unchanged.

Profiles are distinct:

| Language/profile | Fidelity | Embedding/dependency requirement | Permitted use |
|---|---|---|---|
| Python `upstream` | `upstream` | Independently configured `text-embedding-ada-002` credential and locked upstream procedure | Main comparison only after explicit approval |
| Python `adapted` | `adapted` | Deterministic local surrogate in the implemented no-API runner | Smoke only; not a substitute for the upstream row |
| Java `faithful_port` | `faithful_port` | Explicit tree-sitter/ENRE dependency provenance and the specified embedding | Main Java comparison; an unverified regex dependency map fails closed |
| Java `adapted` | `adapted` | Prefix-import fallback/local surrogate | Smoke only |

The ada and UniXcoder profiles are different experiments. Results, indexes, caches, and manifests cannot be shared across them. Upstream ada billing tokens are counted with `tiktoken.encoding_for_model("text-embedding-ada-002")`, independently of the pinned DeepSeek tokenizer; missing encoding, credential, or reviewed positive price fails before the embedding request. Timeout, maximum retry count and retry backoff bounds are strict method options (main profile: 60 seconds, four retries, 1–20 seconds). The adapter disables SDK auto-retry, records actual cache/network/retry diagnostics, and does not retry after provider I/O succeeded but local accounting/persistence became ambiguous.

## +ArchGen intervention contract

Each `+ArchGen` method shares its baseline's chunking, internal scoring, prompt template, backbone, decoding, output budget, and post-processing. The only allowed changes are selected by the ArchGen mode:

- `scope_only`: restrict candidate files to `CandidateScope.allowed_files`. Do not add intent or architecture text to retrieval queries or the final prompt.
- `scope_intent`: apply the same scope and allow intent in retrieval. Do not add architecture or intent to the final generation prompt.
- `full_archgen`: apply scope and intent to retrieval and add only the current module ID, that module's safe summary, and intent to the final prompt.

This boundary is enforced in `BaseCompletionMethod._allowed_paths`, `_retrieval_query`, and `build_completion_prompt`. Baseline rows never receive a candidate scope. A missing scope for a `+ArchGen` row is an error rather than a silent fallback.

## Evaluation and failure policy

Only the runner owns `EvaluationLabel`. Methods receive `CompletionTask` and the task-visible repository, then return one prediction. There is no oracle selection among candidates. A failed task contributes an empty prediction to aggregate metrics and an explicit failure record. Main EM/ES/ID-F1 use the locked CrossCodeEval profile backed by `vendor/cceval`: official statement post-processing and comment removal precede stripped non-empty-line EM; ES is FuzzyWuzzy's 0–100 ratio; ID precision/recall/F1 are computed from sets of non-keyword identifiers. `legacy_v0` is for reading historical outputs only. Per-sample regression compares the wrapper against the unmodified pinned evaluator, including a real Tree-sitter Python parse.

The adapters, strict artifact loaders, scope/draft staging and live verification, ReACC and InferCom export/conversion chains, task-scoped artifact-lock builder, runner wiring, and no-API acceptance paths are implemented; their current pass/fail status must be established by the complete gate log. This does not certify that the full dataset has run or that formal artifacts exist. Fidelity is established by the run manifest, `models.json`, sealed scope/draft and converted task artifacts, conversion/task-lock manifests, model/backend locks, regression fixtures, exact resolved configuration, machine-checked safety protocol and runtime binding evidence. The remaining upstream work is to use the real pinned environments, independently review every output SHA/identity, and have the run owner fill those values into the formal config after the dataset is complete; it is not permission to substitute the in-process `faithful_port`/`adapted` implementations or to suppress mandatory safe-view deviations.
