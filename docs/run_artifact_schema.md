# Immutable run and report artifact contract

Every execution creates a new `runs/<timestamp>-<run-id>/`; no successful artifact is overwritten. Every JSON/JSONL artifact is accompanied by `<name>.provenance.json` containing the run ID and SHA-256 of the exact bytes.

## Root run contract

`run_manifest.json` uses schema `archgen.run.v1` and links, rather than embeds, the scientific inputs and outputs. Its own provenance sidecar is mandatory for formal reporting.

- `resolved_config.json`: fully merged strict configuration.
- `resolved_execution.json`: exact task selection, task-visible repository revisions, target-mask fingerprint, runtime controls, machine-checked `archgen.safety-protocol.v1`, task-scoped baseline artifact hashes, artifact-lock manifest identities, fixed InferCom draft artifact identity, and the checksum-pinned ArchGen scope replay snapshot/coverage used for formal `live_verify`. It also seals the Git/worktree state, `src/archgen` and vendored evaluator tree hashes, dependency/requirements/third-party lock hashes, plus canonical ReACC/InferCom producer and conversion receipt snapshots with exact task coverage.
- `dataset_manifest.json`: selected task IDs, dataset file checksum, language, repository set, and cursor-prefix provenance counts.
- `environment.json`: Git commit/dirty state, Python/Java/platform/hardware data, resolved dependency versions including the pinned Tree-sitter grammars, and verification results plus complete SHA-256 identities for `dependency-lock.json` and `requirements.lock` under the `models`/`runtime` profiles.
- `models.json`: DeepSeek decoding contract; pinned tokenizer revision and observed contained resolved-tree SHA; UniXcoder/ReACC configured and observed weight/whole-tree SHA values plus regular-tree status; Java ENRE regular JAR and Python ENRE regular source-tree checksums; configured ReACC dense/sparse and InferCom summary model/backend identity locks.
- `validation.json`: pre-execution errors/warnings without credential values.
- `run_started.json`: durable running marker for interrupted/resumable runs.
- `shared_architecture_timings.json`: the single cold Architecture Recovery/Module Index preprocessing tree measured before method order begins. Formal reports require it separately so no first `+ArchGen` method absorbs the cold-cache cost.

The final manifest status is `complete` only when every method has zero failed tasks. Otherwise it is `complete_with_failures`, with a nonzero `failure_count`; such a run is diagnostic and cannot enter a formal paper report.

## Method leaf contract

Each `language/method/config/` leaf contains:

- `predictions.json`: task ID, prediction, success/failure status, exact safe prompt/evidence, and non-secret method metadata;
- `metrics.json`: pinned official CrossCodeEval identity, evaluator checksums, task count, aggregate and per-task metrics, and failures scored as empty;
- `timings.json`: raw nested wall-clock events plus mean, sample standard deviation, median, quartiles and IQR;
- `failures.json`: sanitized task/error-class list, empty for an admissible formal row;
- `task_records.jsonl`: resumable task state and raw timing attempts;
- `requests.jsonl`: append-only started/success/failure ledger used for idempotent provider resume.
- `method_manifest.json`: last-written `archgen.method-commit.v1` binding the exact SHA-256 of predictions, metrics, timings, failures, task state and request ledger plus the method's mandatory `safety_deviations`. Its valid presence is the only method-finalization marker.

Task records are append+fsync and bind task/view/config execution fingerprints. Resume recomputes metrics, reruns leakage audit and validates raw timing identities before reuse; successful states are skipped and failed states may be retried. All attempts remain in raw timing, but superseded failed attempts are excluded from summaries. A torn final JSONL line may be ignored; any malformed committed line fails closed.

Artifact publication is exact-byte idempotent: a crash after data publication but before its sidecar may repair the missing sidecar, and a crash before the method commit may finish byte-identical leaf files and publish the commit last. Existing different bytes, sidecars or commit contents are never replaced. `run_manifest.json` is the final run-level commit.

Architecture artifacts retain directed relation evidence, three fusion score maps, stable communities, module records, safe file responsibilities, and the exact masked skeleton inputs. Formal ENRE executions additionally seal the raw JSON report and an execution receipt with command and checksum; benchmark target files remain path-only in every artifact.

Formal Python upstream runs additionally bind every ReACC/InferCom task artifact through an `archgen.baseline-artifact-lock/v1` manifest. ReACC records the staged task/view-bound scope, current-target-excluded input-pack identity and exact query/scoped-corpus returned-set rows; formal `archgen_scope_replay.mode=live_verify` regenerates that scope inside Coarse Retrieval and requires exact equality. InferCom records a checksum-pinned task/view/prompt draft artifact, input/raw conversion chain and summary rows derived from that draft. The experiment process reads strict JSON only and never loads upstream pickle. With `draft_mode=live_verify`, the live InferCom draft request is measured in Fine Retrieval and its post-processed output must match the seal. Scope/draft staging timing and cost remain separate preparation provenance, not simulated formal events.

Producer receipts are embedded under `upstream_producer_evidence` and revalidated without reopening an executable upstream format. Their `fine_offline_external_preparation` wall spans are explicitly marked `included_in_method_fine_retrieval=false`; they are provenance, not canonical method timing and are never injected into `timings.json`. OS-level producer isolation and instrumented upstream task/phase timing remain external evidence that the Python wrapper cannot infer.

## Reporting admission profiles

`archgen report` defaults to `--profile formal-main`. It requires a sealed manifest, `formal_api`, status `complete`, zero failures, clean committed Git state, a non-placeholder complete dataset revision, complete predictions/metrics, official evaluator identity, root shared-architecture timing, canonical method timing spans, valid six-file method commits, formal fidelity, and the locked nine-method order. It reconstructs `archgen.safety-protocol.v1` from the resolved config and requires identical per-method deviations in both records and commits, so `upstream` cannot hide target/suffix safety changes. It cross-checks the implementation/dependency snapshot with `environment.json` and rechecks tokenizer/checkpoint/ENRE tree/file locks. For Python upstream rows it also recomputes embedded receipt bytes, exact producer/conversion/task-lock coverage and the input→raw→runtime SHA chain, then rechecks scope replay SHA/protocol/mode/full coverage, draft SHA/provider/mode, both `live_verify` timing eligibility rules, and all required model/backend identity locks.

Paid subset runs whose methods are only `native`/`adapted` are labeled
`api_pilot`, never `formal_api`; the formal-main reporter rejects them.

`--profile formal-ablation` applies the same checks to one `+ArchGen` method per run and aggregates Python/Java points using evaluator task counts. `--profile diagnostic` is the only mode that accepts smoke/subset/embedded development manifests; its artifacts must never be used as paper results.

Reports are write-once, carry their own provenance sidecars, and record all source run IDs/manifests. The reporting layer refuses any input or output below the historical `results/` tree.
