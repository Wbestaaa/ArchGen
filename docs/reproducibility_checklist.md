# Reproducibility checklist

This checklist distinguishes implementation validation from a formal experiment. Items are unchecked unless a run manifest or gate log proves them. As of 2026-07-16, no full CrossCodeEval run and no paid API call has been performed for this implementation.

## A. External prerequisites

- [ ] Complete CrossCodeEval Python repository snapshot is present and matches its dataset manifest.
- [ ] Complete CrossCodeEval Java repository snapshot is present and matches its dataset manifest.
- [ ] All previously exposed provider and Git-host credentials have been rotated outside the repository.
- [ ] Credential-bearing nested remotes have been replaced with credential-free URLs; Git history has not been rewritten without explicit authorization.
- [ ] HCP formal profile is approved; the deterministic adapted no-API smoke profile is not substituted for Python upstream ada.
- [ ] If HCP upstream is selected, `HCP_EMBEDDING_API_KEY` is a separate credential from `DEEPSEEK_API_KEY`.
- [ ] If HCP upstream is selected, both HCP method entries contain a reviewed positive `cost_per_million_tokens`.
- [ ] If HCP upstream is selected, `tiktoken` resolves the `text-embedding-ada-002` encoding used for billing-token accounting; DeepSeek token counts are not reused.
- [ ] InferCom sanitized checkout matches commit `423e8c63ce16ca7122f27bc8a03659b4ccfa268d` and its canonical archive SHA-256.
- [ ] The pinned isolated preparation environments have the exact ReACC BEIR/Elasticsearch/FAISS and InferCom summary runtimes; neither runtime nor its pickle is invoked/read by the main experiment process.
- [ ] Each producer ran inside an externally enforced offline filesystem/network namespace or equivalent container that mounted only reviewed source/input/model/dependency artifacts and a dedicated output directory; `run_upstream_producer.py --no-api` alone is not treated as sandbox evidence.
- [ ] The producer environment/image digest and an installed-dependency proof are archived and independently matched to the receipt dependency/model/backend identities; hashing a lock file alone is not treated as proof that the child used it.
- [ ] `scripts/stage_archgen_scopes.py` was run on the complete safe dataset only after separate scope-stage cost approval and `CONFIRM_ARCHGEN_SCOPE_STAGE=YES`; its immutable replay, ledger and timing receipt cover every task exactly.
- [ ] The formal config binds that reviewed scope replay by complete SHA-256 with `archgen_scope_replay.mode: live_verify`; a no-API/deterministic scope artifact is not substituted for formal evidence.
- [ ] Every ReACC input pack was exported by `scripts/export_reacc_input_pack.py` from the exact sealed scope, excludes the current task target before shard reads, and provides reversible integer IDs for both baseline and `+ArchGen` query/corpus rows.
- [ ] The real pinned ReACC environment produced the controlled dense/sparse JSON; `scripts/convert_reacc_official_results.py` verified all three whole-file SHA values and independent model/backend locks before publishing v2 artifacts.
- [ ] ReACC sparse-v2, ReACC dense-max8-v2, and InferCom summary artifacts exist for every formal `(repository revision, task)` pair and satisfy `docs/official_baselines.md`.
- [ ] Every ReACC task artifact contains the exact query/scoped-corpus rows needed by both the baseline and `+ArchGen` candidate scopes, including sealed returned-set order/count/depth.
- [ ] InferCom draft staging was run only after separate cost approval and `CONFIRM_INFERCOM_DRAFT_STAGE=YES`; its immutable draft artifact covers every task and resolves each request-ledger record.
- [ ] `scripts/export_infercom_summary_input_pack.py` exported the exact current-target-excluded function bodies and sealed-draft FSR queries for the complete dataset; fixture mode was not mixed into formal artifacts.
- [ ] The real pinned InferCom summary environment produced controlled raw JSON; `scripts/convert_infercom_summary_results.py` verified input/raw SHA and model/backend identity and published per-task summaries plus the conversion manifest without overwrite.
- [ ] Every InferCom summary artifact was generated from the exact sealed draft's FSR query, and the formal methods use `draft_mode: live_verify` rather than `sealed_replay`.
- [ ] Every baseline artifact was generated after excluding the task target path and contains no target suffix, evaluation label, raw query, raw function body, or leakage canary.
- [ ] `scripts/build_baseline_artifact_lock.py` validates the complete dataset and emits canonical ReACC and InferCom task lock manifests without overwriting existing different content.
- [ ] Every scope/draft/input/raw/converted artifact complete-file SHA-256, each conversion/task-lock manifest SHA-256, and all fixed external identities have been independently reviewed.
- [ ] The run owner copied the reviewed scope/draft/task-lock SHA values and ReACC/InferCom model/backend identities into the formal config; no placeholder or code-inferred value remains.
- [ ] ReACC dense model revision/checksum, dense backend version, sparse backend version/config checksum, and InferCom summary model ID/revision/checksum are independently recorded.
- [ ] Dry-run scope-stage, draft-stage, formal-experiment and end-to-end call/token/time/cost estimates have been reviewed; each real stage/run has its own explicit nonzero maximum cost and acknowledgement.
- [ ] Hardware and software environment for timing has been reserved and background-load policy documented.
- [ ] Official upstream efficiency uses instrumented task/phase spans from the real isolated runtime and an independently measured Total Online; artifact replay/load latency and summed preparation receipts are excluded from paper timing tables.

## B. Source and dependency identity

- [ ] `git status --short` is saved to the run manifest; unrelated dirty changes are not modified.
- [ ] Root Git commit and dirty flag are present in `environment.json`; exact branch and the pre-run `git status --short` are archived with the gate log.
- [ ] `third_party.lock.json` parses and every revision is verified.
- [ ] ReACC, InferCom, HCP-Coder, and CrossCodeEval revisions and canonical archive checksums all verify exactly.
- [ ] Root `models.json` is linked by `run_manifest.json` and records the DeepSeek contract; tokenizer revision/resolved-tree; UniXcoder/ReACC revision, weight/tree SHA-256 and regular-tree status; Python ENRE source-tree and Java ENRE JAR identities.
- [ ] DeepSeek tokenizer revision is `b5968e9190ef611bbf34a7229255be88a0e937c1`, its configured snapshot SHA matches the observed contained resolved-tree, and no link escapes the controlled Hugging Face cache.
- [ ] UniXcoder's configured non-placeholder revision, weight SHA and whole checkpoint-tree SHA match observations; the tree contains no symlink or special entry.
- [ ] Java faithful-port ReACC's weight and checkpoint-tree SHA values match observations and the tree is regular; Python upstream ReACC instead binds the reviewed external dense model identity in its artifacts.
- [ ] Python ENRE's configured source-tree SHA matches a regular tree, or Java ENRE's configured JAR SHA matches a non-symlink regular file, according to the run language.
- [ ] Python, Java, ENRE, tree-sitter, NetworkX, PyTorch, Transformers, tokenizer, OS, CPU, GPU, RAM, and CUDA versions are recorded.
- [ ] Dataset files and repository snapshots have SHA-256 manifests.
- [ ] Baseline artifacts record the pinned upstream source, exact backend/model identity and task-visible repository revision; complete artifact and lock-manifest SHA-256 values are present in the execution/model manifests.
- [ ] ArchGen scope provenance binds dataset, scope-protocol and producer-config fingerprints plus exact task/view/repository scope entries; its staging ledger/timing receipt is archived separately from the formal run.
- [ ] InferCom draft provenance binds task/view/prompt hashes, provider/model/parameters, response hash, original timing and an exact append-only ledger record.

Initial environment setup:

    python -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -e '.[dev,evaluation,models]'
    .venv/bin/python -m json.tool third_party.lock.json >/dev/null

The repository intentionally uses bounded version ranges during development. An archival run must additionally save the resolved `pip freeze` output; do not infer exact versions from `requirements.txt` alone.

Official executable-format output is converted only inside the isolated environment that generated it. The experiment runner reads only strict JSON and never loads upstream pickle or directly starts the ReACC/InferCom upstream runtime. Validate every reviewed file and then build/check both dataset lock manifests with the commands in `docs/official_baselines.md`.

## C. Safe configuration validation

- [ ] Both smoke configs resolve with strict validation.
- [ ] Both full configs resolve with strict validation.
- [ ] Every unknown key fails validation.
- [ ] Main mode is `scope_only`.
- [ ] Main DeepSeek profile uses official base URL, `deepseek-v4-pro`, disabled thinking, temperature 0, top-p 1, one candidate, 8,192 input tokens, and 32 output tokens.
- [ ] Main recovery uses three `1/3` weights, relation weights 1, union-kNN `k=10`, raw cosine threshold 0.2, CNM resolution 1.0, representatives 5, and neighbors 5.
- [ ] Main coarse retrieval uses `lambda=0.5`, `alpha=0.5`, `B_min=1`, `B_max=5`, `rho=0.5`, and Auto budget.
- [ ] Lambda sweep is exactly 0.0 through 1.0 by 0.1.
- [ ] K sweep is exactly 0 through 5 plus Auto at lambda 0.5.
- [ ] A non-positive cost ceiling and/or `--no-api` prevents every real provider call.
- [ ] Requesting a formal upstream ReACC or InferCom profile without its exact task artifact fails closed before network/provider access; smoke substitutes remain explicitly `adapted`.
- [ ] Formal ReACC+ArchGen config pins the dataset-level scope replay and uses `live_verify`; scope protocol/dataset/task/view drift fails before final generation.
- [ ] Formal ReACC config pins both lock-manifest SHA-256 values and all dense/sparse model/backend identity fields.
- [ ] Formal InferCom config pins its lock manifest, draft artifact, draft provider and summary model identities, and requires `draft_mode: live_verify`.
- [ ] Both Python HCP upstream rows use the reviewed embedding price and explicit `embedding_timeout_seconds`, `embedding_max_retries`, `embedding_retry_min_seconds`, and `embedding_retry_max_seconds`; invalid values fail config validation.

Config-only validation through the implemented CLI:

    PYTHONPATH=src .venv/bin/python -m archgen --project-root . run \
      --config configs/smoke/python_smoke.yaml --validate-only --no-api
    PYTHONPATH=src .venv/bin/python -m archgen --project-root . run \
      --config configs/smoke/java_smoke.yaml --validate-only --no-api
    PYTHONPATH=src .venv/bin/python -m archgen --project-root . run \
      --config configs/full/crosscodeeval_python.yaml --validate-only --no-api
    PYTHONPATH=src .venv/bin/python -m archgen --project-root . run \
      --config configs/full/crosscodeeval_java.yaml --validate-only --no-api

The runner/CLI integration is implemented. `--no-api` validation deliberately checks schema and local structure without requiring paid-provider credentials or generated formal artifacts. InferCom has a verified commit and archive SHA-256. A formal real-provider run must still fail before network access on any mismatched tokenizer/weight/tree/source/artifact/manifest lock, incomplete model/backend identity, missing or mismatched scope/draft/summary, non-`live_verify` scope/draft mode, missing/zero HCP price, invalid HCP timeout/retry controls, missing credential, non-positive cost limit, unavailable pinned DeepSeek tokenizer, or unavailable HCP ada `tiktoken` encoding.

## D. Security and leakage gates

- [ ] Dataset loader separates `CompletionTask` from `EvaluationLabel`.
- [ ] `resolved_execution.json` contains exact `archgen.safety-protocol.v1`; ReACC, InferCom and HCP deviations match the configured method rows and cannot be omitted under an `upstream` label.
- [ ] No method/retriever/generator signature accepts `EvaluationLabel`.
- [ ] All benchmark target paths are opaque in shared offline recovery.
- [ ] ENRE relations touching opaque targets are absent.
- [ ] Target skeleton, responsibility, summary input, and embedding are absent.
- [ ] Current task target exposes prefix only.
- [ ] Zero-Shot receives only the original query `prefix`; InFile-Only receives the independent complete `cursor_prefix` capability.
- [ ] Every InFile-Only task has either an explicit `cursor_prefix` ending in the original query or method-visible `context_start_lineno=0` provenance; missing proof fails validation without reading the target file.
- [ ] Fine retrieval does not load the current target shard.
- [ ] Shared Fine Offline shards contain no current prefix overlay; target paths enter the cache only when non-current in another task view.
- [ ] Dense corpus vectors are prewarmed under Fine Offline and reused through the profile-specific in-process cache.
- [ ] Canary/ground-truth/suffix/task-ID audit covers module evidence, indexes, provider requests, prompts, predictions, and artifacts.
- [ ] Leakage is fail-closed.
- [ ] API keys are never printed, hashed, serialized, included in timing metadata, or embedded in remotes.
- [ ] Provider exceptions record only safe error classes.
- [ ] Baseline artifact validation rejects pickle, `.env`, symbolic links, unknown fields, duplicate JSON/composite keys, non-finite scores, noncanonical ordering, query/corpus/task/view mismatches, invalid returned-set counts/depths and every hash mismatch.
- [ ] Scope staging/export and both official-result converters reject partial formal coverage, unsafe paths/symlinks, overwrite, checksum drift and scope/task/view/corpus identity drift; the main process never opens upstream pickle.
- [ ] InferCom summary export/conversion verifies the pinned checkout/prompt/input identities, exact draft-derived FSR query, raw response hashes and conversion manifest before task artifacts are lockable.
- [ ] InferCom live draft and prepared summary output both pass the same answer/suffix/canary audit; a live/sealed draft mismatch fails closed.
- [ ] HCP evidence records `safe_query_deviation` and proves no suffix/query-after-cursor entered the last-ten-visible-lines query.
- [ ] Every method record and `method_manifest.json` repeats the expected `safety_deviations`; formal report admission rejects any missing or inconsistent disclosure.

A secret scan reports only `path:line:category`, never matched values:

    .venv/bin/python scripts/scan_secrets.py --root .

Every reported file requires manual review. A clean working tree does not revoke a credential that was previously exposed.

## E. Gate order

Run the implemented ordered gate and store stdout/stderr plus its exit code as a gate artifact:

    scripts/run_checks.sh

The script runs compile, Ruff, mypy, unit, integration, regression, leakage, secret scan, then exactly two no-API tasks: `project_cc_python/1590` and `project_cc_java/102`. `scripts/run_smoke.sh` runs only those two smoke tasks.

Acceptance:

- [ ] Lint passes.
- [ ] Type check passes.
- [ ] Unit tests pass.
- [ ] Miniature Python and Java end-to-end integration tests pass for all nine method entries.
- [ ] Official evaluator regression passes per sample.
- [ ] Leakage tests pass with unique canaries.
- [ ] Same seed produces byte-identical deterministic artifacts, excluding timestamps/run IDs.
- [ ] Interrupted/resumed smoke does not repeat a successful request fingerprint.
- [ ] Resume rejects unknown/stale task states, recomputes their official metrics, reruns leakage audit, and preserves all failed-attempt raw timings while excluding superseded failures from timing summaries.
- [ ] A crash between leaf publication and `method_manifest.json` can only repair byte-identical artifacts/sidecars and then publish the commit last; conflicting bytes or an inconsistent six-file commit fail closed.
- [ ] A crash after scope replay publication but before `stage_complete.json` resumes only when the reconstructed bytes match exactly; different content, symlink and non-resume overwrite are rejected.
- [ ] Failed tasks produce empty predictions and explicit failure records.
- [ ] Python no-API smoke passes and makes zero network calls.
- [ ] Java no-API smoke passes and makes zero network calls.

Only fixtures and the already available small repository subset may be used during these gates. Do not launch all 2,665/2,139 tasks.

## F. Dry run and cost approval

Dry-run each formal config without provider access:

    PYTHONPATH=src .venv/bin/python -m archgen --project-root . run \
      --config configs/full/crosscodeeval_python.yaml --dry-run --no-api --max-cost 0
    PYTHONPATH=src .venv/bin/python -m archgen --project-root . run \
      --config configs/full/crosscodeeval_java.yaml --dry-run --no-api --max-cost 0

Record and approve:

- [ ] task/repository counts and missing-repository list;
- [ ] offline summary and embedding counts;
- [ ] intent, draft, final-generation, and optional HCP embedding call counts;
- [ ] ArchGen scope staging file-summary/module-summary/intent calls, tokens and cost are reported as an independent preparation subtotal and are not double-counted in the formal experiment subtotal;
- [ ] InferCom draft staging entries/cost are reported separately from formal experiment calls and are not double-counted;
- [ ] the end-to-end planning estimate includes both preparation subtotals once, while each real staging/run receives its own approved hard ceiling;
- [ ] cache-hit assumptions;
- [ ] input/output token estimates by stage and method;
- [ ] pricing snapshot and estimated USD by request type;
- [ ] estimated offline and online elapsed time;
- [ ] proposed hard `--max-cost` with contingency;
- [ ] explicit owner authorization for real network calls.

## G. Formal execution

These commands are templates after every external prerequisite above has been checked; they are not authorized by this checklist:

    MAX_COST_USD=<approved-usd> CONFIRM_FULL_EXPERIMENT=YES \
      HCP_EMBEDDING_API_KEY=<approved-separate-key> \
      scripts/run_full_experiments.sh python

    MAX_COST_USD=<approved-usd> CONFIRM_FULL_EXPERIMENT=YES \
      scripts/run_full_experiments.sh java

- [ ] No run leaf existed before execution.
- [ ] Every resume uses the original run ID and resolved configuration.
- [ ] Request ledger proves successful fingerprints were not repeated.
- [ ] Every completed method has a valid last-written `archgen.method-commit.v1` binding predictions, metrics, timings, failures, task state and request ledger SHA-256 values.
- [ ] Root `shared_architecture_timings.json` proves one cold architecture build before method execution; method rows reuse the sealed bundles and do not inherit order-dependent cold-cache cost.
- [ ] Total Online and Total Offline are independent measured spans.
- [ ] ReACC+ArchGen uses a real `live_verify` scope generation inside Coarse Retrieval; staging timing is provenance only and is not replayed/simulated.
- [ ] InferCom draft uses a real `live_verify` request inside Fine Retrieval; sealed historical timing is provenance only and is not replayed/simulated.
- [ ] Effectiveness run count is one; timing warm-ups/repetitions use their separate approved config.
- [ ] Predictions contain one row for every dataset task.
- [ ] Metrics use the official profile, not `legacy_v0`.
- [ ] Failures remain in metric denominators.

## H. Artifact audit and paper generation

Each `runs/<timestamp>-<run-id>/` root and `<language>/<method>/<config>/` leaf must contain or link through `run_manifest.json` to:

- [ ] resolved configuration and its fingerprint;
- [ ] `environment.json` and `models.json`, each with a provenance sidecar;
- [ ] dataset and repository manifest;
- [ ] static-analysis/recovery/module-index provenance;
- [ ] root shared-architecture raw/summary timing and the stated amortization policy;
- [ ] request ledger and cost totals;
- [ ] predictions and failure list;
- [ ] per-task metrics and aggregates;
- [ ] raw timing sequence and mean/sample-std/median/IQR aggregates.
- [ ] each leaf's six-file `method_manifest.json` commit and all linked provenance sidecars.

Reporting checks:

- [ ] report code accepts only validated run manifests;
- [ ] legacy `results/` input is rejected;
- [ ] every table/figure row cites source run IDs;
- [ ] lambda and K plots contain only their locked sweep;
- [ ] no paper value is copied into an artifact;
- [ ] paper Table RQ1, Table RQ2, and ablation figures are updated only after manifest-based generation;
- [ ] produced tables/figures, provenance sidecars, gate logs, and lock file are archived together.
- [ ] report admission re-verifies the shared architecture timing, method commits, tokenizer/weight/tree/ENRE locks, scope replay identity/mode/coverage, baseline artifact counts, task lock entries, draft identity/mode, and all model/backend locks.

## I. Final sign-off

- [ ] Dataset completeness confirmed.
- [ ] Credential rotation confirmed by the credential owner.
- [ ] HCP fidelity choice documented.
- [ ] Real scope/draft staging and pinned ReACC/InferCom producer environments completed; every reviewed artifact/model/backend SHA or version was entered by the run owner.
- [ ] API budget and expected duration approved.
- [ ] All gates and both no-API smokes pass.
- [ ] Formal run manifests pass independent review.
- [ ] Limitations and deviations are reported, including any adapted/faithful-port profile.
