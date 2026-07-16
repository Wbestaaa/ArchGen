# Paper–code traceability

Paper source audited: the supplied `sn-article(2).tex`, Approach beginning at line 396.
Code root: `src/archgen/`.

This matrix maps scientific claims to code and run evidence. The implemented runner writes root run metadata (`resolved_config.json`, `resolved_execution.json`, `environment.json`, `models.json`, `dataset_manifest.json`), shared architecture artifacts and `shared_architecture_timings.json`, method-leaf predictions/metrics/timings/failures/ledgers plus a last-written commit manifest, and a final `run_manifest.json` that resolves them. “Paper target” means the table/figure that may consume validated manifests. It does not mean the paper value has been reproduced.

## Architecture recovery and indexing

| Paper reference | Formula/claim | Implementation | Resolved config | Required output/provenance | Paper target |
|---|---|---|---|---|---|
| Fig. `fig:overview` | Five-stage hierarchy | `recovery.py`, `indexing.py`, `coarse.py`, `methods.py`, `prompts.py` | whole resolved config | stage artifacts and timing span tree | Overview validation; RQ1/RQ2 |
| `subsubsec:static-parsing` | ENRE entity ownership and six directed relation types | `enre.parse_enre_relations`, `static_analysis.run_enre`, `parse_safe_enre`; shared boundary in `pipeline.build_architecture_bundle` | `static_analysis.*`, relation types/weights | masked-source manifest, ENRE command/version, raw report digest, typed directed file-relation evidence; any relation touching an opaque target fails closed | Inputs to all architecture rows |
| Fig. `fig:prompt-file` | Body-free skeleton to file responsibility | `enre.structural_skeleton`, `static_analysis.safe_source_skeleton`, `pipeline_prompts.file_responsibility_prompt` | summary/token/model settings | skeleton digest, exact safe summary input, response/request fingerprint | Architecture/index provenance |
| Eq. `eq:directory-proximity` | `D(f_i,f_j)` by normalized longest common directory prefix | `recovery.directory_similarity` | `recovery.directory_weight` | per-edge `directory` signal | Fusion graph provenance |
| Eq. `eq:file-relation-raw` | typed bidirectional count for clustering | `recovery.canonical_relation_evidence`, `aggregate_directed_relations`, then `normalize_relation_scores` | `static_analysis.relation_weights` | canonical typed directed counts plus weighted directed roll-up; direction is never reconstructed from a fused edge | Fusion graph provenance |
| Eq. `eq:file-relation-normalized` | `log(1+r)/max log(1+r)` | `recovery.normalize_relation_scores` | relation weight in fusion | per-edge `relation` signal and denominator | Fusion graph provenance |
| Eq. `eq:file-semantic-similarity` | `(1+cos(e_i,e_j))/2` | `recovery.sparsify_semantic_similarity`, `cosine_similarity`, `build_fusion_graph` | `semantic_mode`, `semantic_k`, `semantic_cosine_threshold` | raw cosine candidate graph and transformed semantic edge field | Fusion graph provenance |
| Eq. `eq:file-graph-weight` | equal three-way fusion | `recovery.FusionConfig`, `build_fusion_graph`; lossless cache round-trip in `pipeline.bundle_as_dict`/`bundle_from_dict` | directory/relation/semantic weights | sparse weighted fusion graph plus complete directory/relation/semantic pair-score maps | Architecture recovery |
| Eq. `eq:module-set`, `eq:module-membership` | CNM modules and assignment | Stage 1 `run_architecture_recovery`; `recovery.recover_communities`, `stable_module_id`, `recover_architecture` | algorithm and `resolution=1.0` | sorted communities, stable ID/member mapping, NetworkX version | Module count/input to RQ2 |
| Eq. `eq:module-dependency-raw` | size-normalized directed module density | `recovery.aggregate_module_dependencies` | relation-type weights | raw directed module density and file-pair evidence | Module graph provenance |
| Eq. `eq:module-edge-set`, `eq:module-dependency-weight` | positive directed edges and global normalization | `recovery.aggregate_module_dependencies` | no fusion-graph fallback | directed normalized module graph and denominator | Structure score/RQ2 |
| Table `tab:module-index-entry` | ID, members, representatives, responsibilities, neighbors, summary, key | Stage 2 `run_module_indexing`; `indexing.build_module_index`, `strongest_neighbors`, `recovery.representative_paths` | representative limit 5, neighbor limit 5, summary budget | module records, stable member-set hash, positive graph-adjacent neighbors only, exact `summary_input`, summary, embedding/checkpoint digest | Coarse retrieval input |
| Fig. `fig:prompt-module` | module summary prompt | `pipeline_prompts.module_responsibility_prompt`, `indexing.stable_truncate` | summary token budget/model | ordered evidence parts, token count, request ledger entry | Index provenance |

## Coarse retrieval, fine retrieval, and generation

| Paper reference | Formula/claim | Implementation | Resolved config | Required output/provenance | Paper target |
|---|---|---|---|---|---|
| Fig. `fig:prompt-intent` | Safe intent from prefix and architecture | `pipeline.select_related_modules`, `pipeline_prompts.intent_prompt`; deterministic smoke fallback `deterministic_intent` | ArchGen mode, intent model/budget | exact safe prompt or fallback marker; related modules are the top positive bidirectional graph neighbors, never zero-strength fillers | Coarse Retrieval |
| Eq. `eq:task-intent-vector` | `q_t=Embed(u_t)` | configured `UniXcoderEmbedder.embed` | embedding model/revision/checksum, CLS/512/FP32/L2 | intent vector digest and embedding provenance | Coarse Retrieval |
| Eq. `eq:semantic-score` | intent/module cosine mapped to [0,1] | `coarse.semantic_relevance` | `coarse.lambda` | per-candidate semantic score | Lambda ablation |
| Eq. `eq:structural-score` | normalized bidirectional module strength | `coarse.structural_relevance_scores` | module graph revision | per-candidate structural score and denominator | Lambda ablation |
| Eq. `eq:hybrid` | weighted semantic/structural rank | `coarse.rank_modules` | `coarse.lambda` | stable full candidate ranking and tie key | Fig. `fig:sim-lambda` |
| Eq. `eq:avg-degree`–`eq:final-budget` | scale/coupling Auto budget and caps | `coarse.auto_external_budget` | `alpha`, `b_min`, `b_max`, `rho` | module/edge counts, candidate/cap/final budget | Fig. `fig:sim-m`; RQ2 |
| Eq. `eq:candidate-module-set` | current plus Top-B external modules | Stage 3 `run_coarse_retrieval`; `coarse.retrieve_candidate_scope` | Auto or fixed K | `CandidateScope` with current, selected modules, ranking, budget | Lambda/K ablations |
| Eq. `eq:candidate-file-set` | union of selected member files | `retrieve_candidate_scope` and `BaseCompletionMethod._allowed_paths` | ArchGen mode | sorted allowed-file set and current-task-target exclusion proof | RQ1/RQ2 |
| ReACC+ArchGen upstream corpus binding | exact online scope must precede external indexing | `stage_archgen_scopes.py`, `reacc_scope_protocol_fingerprint`, `ExperimentRunner._verify_live_scope` | `archgen_scope_replay` artifact/SHA, `mode=live_verify`, provider ID | preparation request/timing receipt; task/view/revision-bound scope seal; formal live-vs-sealed equality; preparation and experiment costs kept separate | Python upstream RQ1/RQ2 |
| Eq. `eq:downstream-interface` | provider over scope, prefix, path, optional intent | Stage 4 `run_fine_retrieval`; `protocols.CompletionMethod`, `baselines/`, `fine_retrieval.py` | method/profile/fidelity | normalized `EvidenceFragment` records, provider/profile, loaded shard list | Table `tab:rq1` and `tab:rq2` |
| `subsec:fine` offline index | shared per-file blocks without target-prefix reuse | `FineIndex`, `ExperimentRunner._run_method` shared shard map | method/profile, chunk size | Fine Offline span, exclusion policy, task-local current overlay | Table `tab:rq2` |
| `subsec:fine` dense index | corpus vector prewarm and online reuse | `CachingTextEmbedder`, `ExperimentRunner._method_embedder` | exact dense model/profile | Fine Offline prewarm span, model ID/checksum, cache-backed retrieval metadata | Table `tab:rq2` |
| `subsec:fine` | profile-specific ReACC/InferCom/HCP retrieval under the allowed scope | `reacc_retrieve`, `infercom_retrieve`, `hcp_retrieve`; strict inputs in `baseline_artifacts.py`, `reacc_input_pack.py`, `infercom_drafts.py` | baseline config, mode, fidelity | paired resolved configs, sealed exact-return/scope/draft/summary evidence, model/backend locks, documented safe deviations, retrieved evidence | RQ1/RQ2 |
| Fig. `fig:prompt-gen` | code-only generation with controlled architecture boundary | Stage 5 `construct_prompt`, `run_code_generation`; `prompts.build_completion_prompt`, `postprocess_code_only` | mode, DeepSeek config, context/output budget | exact prompt, evidence, request/response ledger, prediction | Table `tab:rq1` |

## Methods and evaluation

| Paper reference | Claim | Implementation | Config/lock | Required output | Paper target |
|---|---|---|---|---|---|
| `subsec:baselines` | Six baselines and three ArchGen integrations | `baselines.METHOD_ORDER`, `build_method_registry` (`methods.py` implementation registry) | `configs/baselines/*.yaml`, `configs/archgen/*.yaml` | method/fidelity/profile per prediction and run | Table `tab:rq1` |
| Baseline safety disclosure | upstream algorithm/artifact fidelity does not restore unsafe input capabilities | `protocol.safety_protocol_manifest`, `method_safety_deviations`; runner/report binding | resolved methods/language | `archgen.safety-protocol.v1`; identical current-task-target exclusions for ReACC corpus and InferCom function DB, prefix-only queries, and HCP suffix/dependency deviations in method record/commit | All formal baseline rows |
| InFile-Only description | complete safe file prefix without suffix | `CompletionTask.require_cursor_prefix`, `datasets._cursor_prefix`, `InFileOnlyMethod` | explicit `cursor_prefix` or `context_start_lineno=0` proof | prefix-source provenance and target-read exclusion | RQ1 |
| ReACC description | 300-token chunks and hybrid retrieval | `fine_retrieval.chunk_whitespace`, `hybrid_rank`, `reacc_retrieve`; `export_reacc_input_pack.py` → external controlled JSON → `convert_reacc_official_results.py` | ReACC lock `5d998ff…`; scope replay; input/raw SHA values; per-task artifact-lock manifest; dense/sparse model/backend locks | reversible integer IDs, query/scoped-corpus hash, sparse depth-1000 returned order/floor, dense eight-score rows and depth-100 FAISS hit order, combined score, continuation, complete SHA provenance | RQ1/RQ2 |
| InferCom description | draft → UER/FSR → API → final | `stage_infercom_drafts.py`; `export_infercom_summary_input_pack.py` → external controlled JSON → `convert_infercom_summary_results.py`; runtime `InferComDraftReplayGenerator` | InferCom lock `423e8c6…`, Top-4/channel, sealed draft SHA, input/raw/conversion/summary locks, formal `live_verify` | task/view/prompt-bound draft ledger, live/sealed equality proof, actual draft timing in Fine Retrieval, function/query response hashes, UER/FSR ranks, API evidence, exact FSR-query summary | RQ1/RQ2 |
| HCP description | dependency hierarchy and function-level pruning | `HCPMethod`, `hcp_retrieve`, `OpenAITextEmbedder` | HCP lock `b267a7c…`, Top-K 5/Top-P .1/profile, timeout/retry/backoff controls | dependency source, selected functions/full-body-or-stub roles, parser provenance, cache/network/retry evidence, compression evidence, disclosed `safe_query_deviation` proving last-ten-visible-prefix-lines and no suffix | RQ1/RQ2 |
| Eq. `eq:em` | Exact Match | `evaluation.score_completion` → `_vendor.cceval.score_sample`; exact source in `vendor/cceval` | official evaluator commit `40c68d…`, archive SHA `a035c7…` | normalized prediction/reference, evaluator commit/hash, and EM | Table `tab:rq1` |
| Eq. `eq:es` | Edit Similarity | vendored `cal_edit_sim` using FuzzyWuzzy | `official_cceval`; no fallback | integer ratio on 0–100 scale | Table `tab:rq1` |
| Eq. `eq:precision`–`eq:idf1` | set-based identifier metrics | vendored `extract_identifiers`, `compute_id_match` | `official_cceval`; per-sample upstream parity regression | identifier sets, precision, recall, F1 | Table `tab:rq1`; ablations |

The InferCom lock in this table resolves to the sanitized independent checkout at `utils/InferCom-official`; the older `utils/InferCom-main` snapshot is not accepted as formal provenance.

## Timing, runs, tables, and figures

| Paper reference | Claim | Implementation | Config | Required output | Paper target |
|---|---|---|---|---|---|
| Eq. `eq:rq2-offline` | coarse plus fine offline cost | root shared `SpanRecorder` plus method-local Coarse/Fine/Total Offline | warm-up/cache/amortization policy | cold `shared_architecture_timings.json`, method cache-read/Fine Offline trees and independently measured totals; no method-order cold-cache bias | Table `tab:rq2` |
| Eq. `eq:rq2-online` | coarse retrieval, fine retrieval, generation | `timing.SpanRecorder` with component spans and Total Online | timing repetitions | raw nested events and independently measured Total Online | Table `tab:rq2` |
| `subsec:efficiency` | mean timing and method comparison | `timing.summarize_samples`, `reporting.efficiency_rows` | timing config | mean, sample std, median, Q1/Q3/IQR, cache/network/retry counts | Table `tab:rq2` |
| `subsec:ablation` | lambda 0..1/.1, K 0..5 + Auto | `reporting.ablation_rows`, `plot_ablation` | `configs/ablations/*.yaml` | manifest-linked CSV/plot plus provenance sidecar | Fig. `fig:sim-lambda`, `fig:sim-m` |
| RQ1 table generation | aggregate official metrics | `reporting.collect_report_records`, `metrics_csv` | validated full configs | metrics table with run ID/source manifest | Table `tab:rq1` |
| Model/tool identity | exact model contracts, local weights and complete trees | `ExperimentRunner._model_manifest`, `is_regular_tree`, `sha256_tree`, `sha256_resolved_tree` | LLM/tokenizer/embedding/ReACC/static config | root `models.json`: tokenizer revision/resolved-tree; UniXcoder/ReACC revision, weight/tree/regular status; Python/Java ENRE tree/file locks | All formal rows |
| Official baseline identity | no direct runtime/pickle; exact task artifacts | scope/draft staging, ReACC/InferCom exporters/converters, `build_baseline_artifact_lock.py` | scope/draft/input/raw/conversion/task-lock SHA-256 values and model/backend fields | canonical task/kind/repository/revision/path/file-hash bindings; staging ledgers; conversion and loader/runtime verification receipts | Python upstream rows |
| Crash-safe immutable provenance | no overwrite/no legacy results | `ArtifactStore`, task execution fingerprints, `RequestLedger`, `archgen.method-commit.v1`, `reporting.load_run_manifest` | runtime/run ID | exact-byte/sidecar repair only; six-file method commit written last; final `run_manifest.json`; raw failed-attempt timing retained without contaminating success summary | All paper artifacts |

The paper writes offline and online totals as additive identities. The implementation retains the same component partition but measures Total Offline and Total Online as first-class wall-clock spans. Component sums may be reported diagnostically; they are not substituted for the measured totals.

## Mode traceability

| Mode | Code boundary | Required proof |
|---|---|---|
| `scope_only` | `_allowed_paths` restricts retrieval; `_retrieval_query` remains prefix-only; `_architecture_section` returns empty | allowed-file delta, identical baseline query/prompt template, no intent/summary in final prompt |
| `scope_intent` | restricted files; intent appended only to retrieval query; final architecture section empty | retrieval query provenance plus final-prompt audit |
| `full_archgen` | restricted files; intent in retrieval; `_architecture_section` adds only the current module ID, its safe summary, and intent | final prompt and leakage audit |

## Traceability acceptance rule

A paper cell or plotted point is admissible only if:

1. it resolves to one or more immutable run manifests;
2. every manifest resolves the configuration, dataset, source/dependency/model revisions, fidelity, predictions, failures, metrics, and timing;
3. security/leakage and official-evaluator regression gates passed;
4. no source path is under legacy `results/`;
5. the aggregation script writes a provenance sidecar containing every contributing run ID.

At this snapshot the unified runner, CLI/config composition, all nine method entries, scope/draft live-verification contracts, ReACC/InferCom safe export/conversion chains, crash-safe method commits, reports, automated gates, and Python/Java no-API end-to-end smoke paths are implemented. Their pass/fail status must come from the current complete gate log. The matrix therefore describes an implemented artifact contract, not a full paper reproduction: datasets are external, credential rotation needs owner confirmation, the HCP service/profile/price is unapproved, real pinned upstream environments have not produced the required raw/formal artifacts, and the run owner has not yet filled their reviewed SHA/model/backend identities into the formal config.
