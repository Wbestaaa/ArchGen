# Official Baseline Artifact Protocol

This document defines the replication protocol for the official ReACC and
InferCom baseline artifacts used by ArchGen. It distinguishes algorithmic
fidelity from input safety, specifies every trusted exchange format, and
describes the evidence required before a run may be labeled `upstream`.

The formal Python `upstream` profiles do not start the original ReACC or
InferCom runtimes inside the main experiment process. They also never load
pickle files produced by those runtimes. Pickle is an executable Python format
and is not accepted as a trusted experiment input. Upstream software may run
only in an isolated, controlled preparation environment. The main experiment
consumes only strictly validated UTF-8 JSON sealed with full-file SHA-256
digests.

## Artifact schemas and trust boundary

The files under `artifacts/baselines/*.schema.json` define interchange formats.
They do not contain generated artifacts, predictions, or paper results.

- `reacc_input_pack.schema.json` defines the official ReACC input pack. The
  current target file is excluded before indexing, integer chunk identifiers
  are reversible, and each query is bound to its scope and corpus.
- `reacc_candidate_scope_replay.schema.json` defines the exact ArchGen
  `CandidateScope` collection sealed over the complete dataset and checked
  again with `live_verify` during the formal run.
- `reacc_official_dense_result.schema.json` and
  `reacc_official_sparse_result.schema.json` define the controlled integer-ID
  JSON that an isolated upstream environment may return to the main repository.
- `reacc_sparse.schema.json` defines `archgen.reacc.sparse-scores/v2`, including
  the exact sparse result set and order returned by BEIR/Elasticsearch.
- `reacc_dense_max8.schema.json` defines
  `archgen.reacc.dense-scores-8-vector/v2`, including all eight-vector dense
  scores and the exact hit order observable from FAISS.
- `infercom_summaries.schema.json` defines
  `archgen.infercom.summaries/v1`, which seals function summaries and FSR query
  summaries.
- `infercom_summary_input_pack.schema.json` defines function bodies exported
  from a task-visible repository and sealed-draft FSR queries. The current
  task's target file is excluded before parsing.
- `infercom_summary_raw_results.schema.json` defines the only controlled JSON
  that the isolated summary backend may return. Pickle is not allowed.
- `infercom_summary_conversion_manifest.schema.json` links the full-file input
  and raw-result digests, model and backend identity, and every task-level v1
  artifact digest into one conversion chain.
- `infercom_drafts.schema.json` defines
  `archgen.infercom.draft-replay/v1`, which seals task-level drafts used to form
  FSR queries together with request, model, and timing provenance.
- `baseline_artifact_lock.schema.json` defines
  `archgen.baseline-artifact-lock/v1`, which binds every task artifact to its
  path, task-visible repository revision, and full-file SHA-256.

The repository includes loaders, runtime adapters, staging tools, conversion
tools, and lock builders. It does **not** claim that the formal artifacts
described here have already been generated or reviewed.

## Identity and task boundary

Every artifact is isolated by the tuple:

```text
(repository, task_id, task-visible repository revision)
```

The repository revision is computed from the task-safe view. The current target
file contributes only an opaque path marker. Other files contribute their
task-visible content. An artifact must not contain the target suffix, a target
file shard, `right_context`, ground truth, an `EvaluationLabel`, or anything
derived from those values.

The pinned upstream source revisions are:

- ReACC: `5d998ffdf5599cbd1ed36bf56adeadb573eb8c78`
- InferCom: `423e8c63ce16ca7122f27bc8a03659b4ccfa268d`

A formal configuration must also provide independently reviewed, out-of-band
locks for:

- the ReACC dense backend version, retriever model revision, and complete model
  weight checksum;
- the ReACC sparse backend version and complete backend-configuration checksum;
- the InferCom summary model ID, revision, and complete weight checksum;
- the full SHA-256, provider ID, model identity, and decoding parameters of the
  InferCom draft artifact; and
- the full SHA-256 of each artifact-lock manifest.

A model name alone, or a source commit alone, is insufficient evidence for
formal fidelity.

## ArchGen scope staging and live verification

The Python upstream ReACC+ArchGen corpus is determined by the online
`CandidateScope`. An operator must not build an arbitrary ReACC index first and
then allow the formal run to derive a different scope. The protocol therefore
has two stages with separate, real cost boundaries.

### Stage 1: seal the exact candidate scopes

Run scope staging only after all of the following are ready:

- the complete 2,665-task Python dataset and repositories;
- rotated and approved credentials;
- a clean, committed worktree;
- exact tokenizer, UniXcoder, ENRE, and dependency locks; and
- an explicitly approved staging cost limit.

```bash
CONFIRM_ARCHGEN_SCOPE_STAGE=YES \
PYTHONPATH=src .venv/bin/python scripts/stage_archgen_scopes.py \
  --config configs/full/crosscodeeval_python.yaml \
  --output artifacts/baselines/reacc_python/candidate-scope-replay.json \
  --max-cost '<approved-scope-stage-usd>'
```

This command cold-builds the shared safe architecture, performs the real intent
generation for every task, computes the exact module and file scopes, and seals
the request ledger, offline and task timing records, and full output digest in a
dedicated staging run. It requires the configured full task count and every
referenced repository and target path.

Normal execution never overwrites output. If execution fails after publishing
the replay but before writing `stage_complete.json`, `--resume` with the same
run ID accepts the existing replay only when a reconstruction is byte-for-byte
identical, and then writes the missing completion marker. Different content,
symlinks, and non-resume collisions are rejected. `--no-api` is reserved for
deterministic fixtures and diagnostics; it cannot establish formal upstream
scope evidence.

### Stage 2: bind and verify the scope during the formal run

After reviewing the artifact, the run owner records its real path and complete
SHA-256 in the formal configuration. The default full configuration
intentionally leaves these fields unpopulated:

```yaml
archgen_scope_replay:
  artifact: artifacts/baselines/reacc_python/candidate-scope-replay.json
  artifact_sha256: <reviewed-64-lowercase-hex>
  mode: live_verify
  provider_id: deepseek-official
```

Only then may the ReACC input packs and upstream artifacts be generated. The
formal runner still performs the real intent call, intent embedding, and module
ranking. Before fine retrieval or final generation, it compares every bound
field: task identity, view hash, repository revision, ArchGen mode, current
module, intent, external budget, and allowed files. Any mismatch fails closed.
`sealed_replay` is diagnostic-only and is rejected by formal reports.

The `scope_protocol_fingerprint` covers every control that can change the scope:
dataset identity, LLM decoding, tokenizer, UniXcoder, ENRE, architecture
recovery, coarse retrieval, ArchGen mode, and tool version. It intentionally
excludes runtime cost controls, the scope artifact itself, and later baseline
artifact paths and digests. These exclusions prevent a dependency cycle in
which adding a generated ReACC artifact changes the configuration hash and
invalidates the scope used to generate it. The producer's full configuration
fingerprint is stored separately.

File summaries, module summaries, and task-intent calls performed during scope
staging are one-time preparation costs. The formal run rebuilds and independently
times and prices its shared architecture and live scope path. Dry-run output
separates the preparation subtotal, experiment subtotal, and end-to-end planning
total. Preparation latency must not be reported as Coarse Retrieval latency.

## ReACC v2 exact-return protocol

The corpus is split into the official 300-whitespace-token blocks in stable
`(path, chunk index)` order. Each chunk records only its path, index, and
normalized-content SHA-256. Each query row is jointly indexed by the exact UTF-8
query SHA-256 and scoped-corpus SHA-256, and explicitly lists
`corpus_ordinals`. Baseline and `+ArchGen` scopes can therefore coexist in the
same task artifact without allowing one scope's results to be used for another.

Sparse v2 fixes `candidate_depth=1000`. It records the actual return count,
contiguous ranks, exact returned chunk order and scores, and the upstream
missing-score floor used for scoped candidates that were not returned.

Dense v2 fixes eight candidate vectors and `vector_candidate_depth=100`. It
stores all eight inner products for every chunk and preserves the ordered FAISS
`D/I` vector hits. The official output does not expose a vector ordinal within
each chunk, so the schema does not invent one. Runtime replay performs the
official document-ID deduplication in observed hit order.

The sealed dense and sparse candidate sets and orders are replayed before the
fixed combination formula is applied:

```text
score = 100 * dense + 1.1 * BM25
```

Tie order may come only from an explicitly sealed return order and the stable
path/index rule. A mismatch in the query, scope, corpus digest, candidate depth,
actual return count, or chunk identity fails closed. The runner never guesses
an upstream return set by locally re-sorting scores.

## InferCom draft and summary protocol

InferCom's FSR query depends on a draft, so its summary database cannot be
prepared before the exact draft is known. Formal preparation follows this fixed
sequence:

1. `scripts/stage_infercom_drafts.py` issues separately authorized, hard-capped
   requests using the safe draft prompt.
2. The post-processed draft is sealed in a write-once replay JSON with its task
   and view identity, prompt hash, provider, model, decoding parameters, request
   fingerprint, response hash, raw wall/network/retry timing, and append-only
   ledger location.
3. The sealed draft is used to construct the exact FSR query. Function summaries
   and query summaries are then produced in an isolated, pinned InferCom
   environment.
4. Every summary artifact is checked for one exact match per function body hash
   and per `(task_id, FSR-query hash)`.
5. The formal run uses `draft_mode: live_verify`. The draft request is still
   measured inside Fine Retrieval, and its post-processed bytes must equal the
   sealed draft exactly. A mismatch fails that task. This makes the summary
   inputs lockable without reporting replay latency as live online time.

`sealed_replay` is allowed only for preparation, diagnostics, and cache-only
checks. It does not sleep to imitate historical latency and cannot enter a
formal timing report. Draft staging is a separate preparation cost. Dry-run
reports it separately from formal experiment calls and costs, so it is not
double-counted in effectiveness or timing results.

The staging tool issues no request without both the environment confirmation and
an explicit hard limit:

```bash
CONFIRM_INFERCOM_DRAFT_STAGE=YES \
PYTHONPATH=src .venv/bin/python scripts/stage_infercom_drafts.py \
  --config configs/full/crosscodeeval_python.yaml \
  --max-cost '<approved-usd>'
```

For this tool, `--no-api` permits replay only from existing successful ledger
records. It does not create paid results. Do not execute real staging until the
dataset, credential rotation, and cost approval are complete.

### Export the summary input pack

After the sealed draft is ready, export a deterministic summary input pack. The
default command requires the complete dataset. Small tests must add
`--fixture-mode` explicitly, and fixture artifacts must never enter a formal
lock.

```bash
PYTHONPATH=src .venv/bin/python scripts/export_infercom_summary_input_pack.py \
  --dataset '<complete-crosscodeeval.jsonl>' \
  --repositories-root '<repositories-root>' \
  --dataset-name crosscodeeval-python \
  --dataset-source-revision '<dataset-revision>' \
  --expected-tasks 2665 \
  --draft-artifact artifacts/baselines/infercom_python/draft-replay.json \
  --draft-artifact-sha256 '<reviewed-draft-sha256>' \
  --output '<new-input-pack.json>' --no-api
```

If `scope_intent` or `full_archgen` changes the InferCom retrieval query, the
export must also receive a checksum-pinned CandidateScope replay, its SHA-256,
and the scope protocol fingerprint. The exporter seals the different baseline
and ArchGen-derived FSR queries separately. Identical query content is stored
once with both roles recorded. `scope_only` does not require a second query.

### Produce and convert controlled summary results

The isolated, pinned InferCom environment reads only the JSON input pack and
writes `archgen.infercom.summary-raw-results/v1` in pack task/function/query
order. Every raw result row must return its ordinal, input ID, content hash, and
response hash. The result also records the exact model ID, model revision,
weight checksum, backend ID, backend version, and backend-configuration
checksum. Neither the main environment nor the converter opens an upstream
pickle.

After independently reviewing the raw full-file SHA-256, convert the results:

```bash
PYTHONPATH=src .venv/bin/python scripts/convert_infercom_summary_results.py \
  --input-pack '<reviewed-input-pack.json>' \
  --input-pack-sha256 '<input-pack-sha256>' \
  --raw-results '<reviewed-raw-results.json>' \
  --raw-results-sha256 '<raw-results-sha256>' \
  --output-dir artifacts/baselines/infercom_python \
  --expected-model-id '<model-id>' \
  --expected-model-revision '<model-revision>' \
  --expected-model-checksum-sha256 '<model-checksum>' \
  --expected-backend-id '<backend-id>' \
  --expected-backend-version '<backend-version>' \
  --expected-backend-config-sha256 '<backend-config-checksum>' \
  --no-api
```

The converter validates every v1 artifact in a temporary directory and
publishes with exclusive hard links. An existing output directory may retain a
sealed draft, but no task artifact or conversion manifest is overwritten. The
conversion manifest is the model/backend provenance link. A task-level baseline
artifact lock must still bind every path consumed by the formal runner.

## Safe upstream preparation

Run each pinned upstream revision in a one-use, network-controlled environment
where every task's current target path is excluded before indexing. Archive the
dependency lock, exact command, seed, backend configuration, model checksums,
and complete logs. Convert only outputs created by that controlled execution.
Never open a downloaded or otherwise untrusted pickle.

After preparation:

1. canonicalize the JSON and validate it semantically with the corresponding
   ArchGen loader;
2. verify compound query/corpus/function/task keys, ordering, finite numbers,
   and content hashes;
3. run leakage and canary audits;
4. compute a full-file SHA-256 and publish to the configured path without
   overwrite; and
5. delete intermediate executable-format files.

JSON Schema cannot express every cross-array invariant. Passing schema
validation does not imply that the ArchGen loader or task-time binding has
accepted an artifact.

### ReACC exchange chain

Only after the complete data and the real scope seal are available may the main
repository export write-once, safe input packs. Formal preparation must not use
a `--task-id` subset.

```bash
PYTHONPATH=src .venv/bin/python scripts/export_reacc_input_pack.py \
  --config configs/full/crosscodeeval_python.yaml \
  --output-dir artifacts/baselines/reacc/input-packs \
  --scope-manifest '<reviewed-scope-replay.json>' \
  --scope-manifest-sha256 '<64-lowercase-hex>' \
  --no-api
```

The isolated upstream environment may return only
`archgen.reacc.official-dense-result/v1` and
`archgen.reacc.official-sparse-result/v1` JSON keyed by integer `chunk_id` from
the input pack. Every result repeats the input-pack full-file SHA-256, task and
view identity, repository revision, each scope/query/corpus hash, original
return rank, and finite score. Dense output also provides all eight-vector
scores for each scoped chunk and the original FAISS top-100 vector-hit order.

The ReACC adapter does not accept pickle for task or result interchange. The
official retriever's local `pytorch_model.bin` is a pickle-capable Torch model
format, but it is treated as a trusted model input only when its revision,
weight SHA-256, and complete model-tree SHA-256 are fixed. It is not described
as safetensors and must never enter the artifact exchange chain.

After reviewing the raw JSON and independent model/backend locks, use the
no-API converter to create the two v2 artifacts consumed by the runner:

```bash
PYTHONPATH=src .venv/bin/python scripts/convert_reacc_official_results.py \
  --input-pack '<task-input-pack.json>' --input-pack-sha256 '<64-lowercase-hex>' \
  --dense-result '<controlled-dense-result.json>' --dense-result-sha256 '<64-lowercase-hex>' \
  --sparse-result '<controlled-sparse-result.json>' --sparse-result-sha256 '<64-lowercase-hex>' \
  --dense-output '<new-dense-v2.json>' --sparse-output '<new-sparse-v2.json>' \
  --conversion-receipt '<new-task-conversion-receipt.json>' \
  --dense-backend-version '<reviewed-version>' \
  --dense-model-revision '<reviewed-revision>' \
  --dense-model-checksum-sha256 '<64-lowercase-hex>' \
  --sparse-backend-version 'beir-1.0.1+elasticsearch-client-7.9.1+elasticsearch-server-7.9.1' \
  --sparse-backend-config-sha256 '<64-lowercase-hex>' \
  --no-api
```

The converter requires independent full-file SHA-256 values for all three
inputs and compares the producer JSON model/backend identity field by field
with the externally reviewed command-line locks. It rejects `.env` files,
non-JSON input, symlinks, duplicate keys, NaN or Infinity, task/scope/corpus/
chunk drift, incorrect return sets or order, and every pre-existing output. It
also invokes the ReACC v2 loader for a second semantic validation before
publication.

`scripts/reacc_upstream_producer_adapter.py` is a real strict-JSON producer
adapter and does not accept pickle interchange. The repository does not bundle
or automatically install GPU FAISS, BEIR/Elasticsearch, the parser binary, or a
formal producer environment. The supplied
`environments/reacc-producer/environment-lock.template.json` is explicitly
`unreviewed` and contains `null` review fields. The adapter must reject it. Only
an independently completed and reviewed lock from a fixed external environment
may produce controlled dense and sparse JSON.

## Producer receipts and external isolation

Formal fidelity requires an independently executed producer receipt, not just
a lock on the final JSON. `scripts/run_upstream_producer.py` launches a producer
without a shell, with a minimal process environment, a pinned checkout archive,
and a dependency lock. It records the real
`fine_offline_external_preparation` wall time.

ReACC input packs are task-level artifacts. The configuration therefore uses
producer- and conversion-receipt templates containing both `{repository}` and
`{task_id}`. After every task is produced, an exact-coverage receipt lock is
built over the complete dataset.

Here, a "minimal environment" means an allowlist of process environment
variables; it is not a kernel isolation boundary. `--no-api` constrains the
ArchGen wrapper. It does not automatically disable sockets for an arbitrary
child command or prevent that child from reading other files on the host.

A formal execution must therefore be contained by an external orchestrator in
separate filesystem and network namespaces, with networking disabled, or in an
offline container with equivalent controls. Mount the pinned checkout, reviewed
input pack, dependency environment, and models read-only, and expose only a
dedicated output directory as writable. Archive the isolation policy,
environment or image digest, installed dependency list, model-file digests, and
gate log. Without this evidence, a receipt is diagnostic and cannot establish
formal fidelity.

### InferCom adapted producer boundary

The repository provides `python -m archgen.infercom_summary_producer` as a
reviewed, strict-JSON **adapted** adapter. Its exact dependency lock and
environment instructions are under `environments/infercom-summary/`. The
adapter does not import the InferCom checkout, read pickle, load `.bin`, `.pt`,
or `.pth` weights, or access an API or model hub.

The `adapted_local_transformers` backend accepts only an explicitly supplied,
symlink-free, safetensors-only local model tree. Its identity manifest locks
every requirements-lock package effective on the current platform, adapter
source, model ID, model revision, model-tree SHA-256, and generation/backend
configuration SHA-256. The fixture profile uses a fixed hash backend and accepts
only `mode=fixture`.

This adapter is not an upstream producer. The pinned InferCom source exposes
only an author-private absolute path for its `llama3-8b-instruct` checkpoint and
publishes no independently auditable checkpoint revision or checksum.
`upstream_author_checkpoint` therefore fails closed. An upstream summary can be
produced only after obtaining that author checkpoint together with independently
verifiable revision, checksum, environment, and execution evidence. The runner
rejects any attempt to satisfy `fidelity: upstream` with an adapted backend ID.

## Producer bridge command templates

The independent ReACC review and lock procedure is documented in
`environments/reacc-producer/README.md`. In the ReACC bridge below,
`--dependency-lock` and the child adapter's `--environment-lock` must name the
same reviewed JSON. Every repeated model/backend value must be copied exactly
from that file. The bundled unreviewed template is invalid for this command.

These are bridge `argv` templates, not permission to bypass the isolation
prerequisites above. The bridge replaces `{checkout}`, `{input_pack}`, and
output placeholders directly, without a shell.

```bash
PYTHONPATH=src .venv/bin/python scripts/run_upstream_producer.py \
  --family reacc \
  --checkout utils/ReACC-official \
  --checkout-revision 5d998ffdf5599cbd1ed36bf56adeadb573eb8c78 \
  --checkout-archive-sha256 4da4816c86efdfd1792d90f53ad7106b5b146291dc8af0b4b3c3bcb9dd137274 \
  --input-pack '<task-input-pack.json>' --input-pack-sha256 '<sha256>' \
  --dependency-id '<reviewed-environment-id>' \
  --dependency-lock /ABSOLUTE/REVIEWED/reacc-environment-lock.json \
  --dependency-lock-sha256 '<reviewed-environment-lock-sha256>' \
  --model-id microsoft/reacc-py-retriever \
  --model-revision de6f2dd28daea74432154cb14d78859e4bda6198 \
  --model-checksum-sha256 6c72a096067987d4d092b8ac0f3156b4a38974a446e3225d09f01a7a4ad1dbdd \
  --dense-output '<controlled-dense.json>' --sparse-output '<controlled-sparse.json>' \
  --dense-backend-version '<copy-from-reviewed-lock>' \
  --sparse-backend-version 'beir-1.0.1+elasticsearch-client-7.9.1+elasticsearch-server-7.9.1' \
  --sparse-backend-config-sha256 1c281ffd62196de4076098c1776ba6acf612bf3789247ddc311a3e236d83fffd \
  --receipt '<producer-receipt.json>' --no-api -- \
  /ABSOLUTE/REACC-ENV/bin/python \
  /ABSOLUTE/READONLY/reacc_upstream_producer_adapter.py produce \
  --checkout '{checkout}' \
  --environment-lock /ABSOLUTE/REVIEWED/reacc-environment-lock.json \
  --environment-lock-sha256 '<reviewed-environment-lock-sha256>' \
  --model-checkpoint /ABSOLUTE/READONLY/reacc-py-retriever \
  --parser-library /ABSOLUTE/READONLY/my-languages.so \
  --input '{input_pack}' --input-sha256 '<input-pack-sha256>' \
  --dense-output '{dense_output}' --sparse-output '{sparse_output}' \
  --model-revision de6f2dd28daea74432154cb14d78859e4bda6198 \
  --model-checksum-sha256 6c72a096067987d4d092b8ac0f3156b4a38974a446e3225d09f01a7a4ad1dbdd \
  --dense-backend-version '<copy-from-reviewed-lock>' \
  --sparse-backend-version 'beir-1.0.1+elasticsearch-client-7.9.1+elasticsearch-server-7.9.1' \
  --sparse-backend-config-sha256 1c281ffd62196de4076098c1776ba6acf612bf3789247ddc311a3e236d83fffd

PYTHONPATH=src .venv/bin/python scripts/run_upstream_producer.py \
  --family infercom \
  --checkout utils/InferCom-official \
  --checkout-revision 423e8c63ce16ca7122f27bc8a03659b4ccfa268d \
  --checkout-archive-sha256 4fff110dcbf136e1a60f7bc2ad7b2e7b77e8a6d4eb02b26c2973951fc4d4108b \
  --input-pack '<full-summary-input-pack.json>' --input-pack-sha256 '<sha256>' \
  --dependency-id '<reviewed-environment-id>' \
  --dependency-lock '<reviewed-lock-file>' --dependency-lock-sha256 '<sha256>' \
  --model-id '<summary-model-id>' \
  --model-revision '<reviewed-revision>' --model-checksum-sha256 '<sha256>' \
  --raw-output '<controlled-summary-results.json>' \
  --backend-id '<backend-id>' --backend-version '<version>' \
  --backend-config-sha256 '<sha256>' --receipt '<producer-receipt.json>' --no-api -- \
  /ABSOLUTE/PINNED/PYTHON /ABSOLUTE/READONLY/infercom_summary_producer.py produce \
  --official-checkout '{checkout}' --input '{input_pack}' \
  --identity /ABSOLUTE/REVIEWED/infercom-summary-identity.json \
  --identity-sha256 '<identity-sha256>' \
  --dependency-lock /ABSOLUTE/REVIEWED/infercom-summary-requirements.lock \
  --model-root /ABSOLUTE/READONLY/REVIEWED-MODEL \
  --raw-output '{raw_output}' --no-api
```

The InferCom bridge command above is valid only for **adapted artifact
preparation**. Its output must not be configured as `fidelity: upstream`. Every
bridge `--model-*` and `--backend-*` value must exactly match the identity
manifest, and the dependency-lock SHA in that identity must refer to the same
file used by the bridge receipt. The bridge compares these locks with the raw
JSON again and fails before publication on any drift. The local model remains
an external choice made by the run owner. This repository does not choose the
model, resolve a remote revision, or download its weights.

After all ReACC task receipts have been produced, build the exact-coverage lock:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_upstream_receipt_lock.py \
  --config configs/full/crosscodeeval_python.yaml \
  --family reacc \
  --output artifacts/baselines/reacc_python/producer-receipt-lock.json \
  --no-api
```

The InferCom summary input pack covers the complete dataset in one file, so its
configuration locks one producer receipt and the existing conversion manifest.
The formal fields are shown below. Reviewers must supply the real dependency,
model, backend, and SHA values. The `null` values intentionally retained in the
default full configuration fail closed.

```yaml
upstream_producer_receipts:
  reacc:
    dependency_id: <reviewed-environment-id>
    dependency_lock_sha256: <64-lowercase-hex>
    producer_receipt: artifacts/baselines/reacc_python/{repository}/{task_id}.producer.json
    conversion_receipt: artifacts/baselines/reacc_python/{repository}/{task_id}.conversion.json
    receipt_lock_manifest: artifacts/baselines/reacc_python/producer-receipt-lock.json
    receipt_lock_manifest_sha256: <64-lowercase-hex>
  infercom:
    dependency_id: <reviewed-environment-id>
    dependency_lock_sha256: <64-lowercase-hex>
    producer_receipt: artifacts/baselines/infercom_python/producer-receipt.json
    producer_receipt_sha256: <64-lowercase-hex>
    conversion_manifest: artifacts/baselines/infercom_python/conversion-manifest.json
    conversion_manifest_sha256: <64-lowercase-hex>
```

Before any final provider call, the runner revalidates receipt success and
family, source commit and archive, input and raw-output digests, and model,
backend, and dependency identity. It closes the chain by comparing conversion
output digests with the actual runtime artifact lock.

`resolved_execution.json` embeds receipt snapshots and separately measured
external preparation time. The reporter recomputes canonical hashes for the
embedded JSON, verifies coverage, and validates all three digest-chain
segments. External preparation time is not emitted as per-task Fine Retrieval
or method-local `fine_offline` time.

The current generic receipt measures only the total wall-clock span of the
producer process and its wrapper. It cannot reliably separate environment,
model, index, or document preparation from per-task online query time. It does
not replace the unified timing tree. A formal effectiveness replication may
cite receipt provenance, but a paper efficiency comparison requires separately
instrumented upstream task and phase spans and an independently measured Total
Online span. Artifact-read latency, historical replay latency, and a simple sum
of per-task receipt durations must never be presented as those measurements.

## Per-file validation and dataset-wide locks

Use the following commands to review individual ReACC and summary artifacts:

```bash
PYTHONPATH=src .venv/bin/python scripts/validate_baseline_artifact.py \
  reacc-sparse /approved/artifacts/reacc-sparse.json \
  --expected-repository-revision '<task-visible-revision>' \
  --expected-artifact-sha256 '<64-lowercase-hex>'

PYTHONPATH=src .venv/bin/python scripts/validate_baseline_artifact.py \
  reacc-dense-max8 /approved/artifacts/reacc-dense.json \
  --expected-repository-revision '<task-visible-revision>' \
  --expected-artifact-sha256 '<64-lowercase-hex>'

PYTHONPATH=src .venv/bin/python scripts/validate_baseline_artifact.py \
  infercom-summaries /approved/artifacts/infercom-summaries.json \
  --expected-repository-revision '<task-visible-revision>' \
  --expected-artifact-sha256 '<64-lowercase-hex>'
```

After the complete dataset and every task-level artifact are ready, build the
immutable lock manifests:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_baseline_artifact_lock.py \
  --config configs/full/crosscodeeval_python.yaml --family reacc

PYTHONPATH=src .venv/bin/python scripts/build_baseline_artifact_lock.py \
  --config configs/full/crosscodeeval_python.yaml --family infercom
```

The builder rejects incomplete task counts, missing repositories, symlinks,
missing or invalid artifacts, and attempts to replace existing different
content. After review, copy the printed `artifact_lock_manifest_sha256` and all
scope, draft, conversion, model, and backend locks into the formal
configuration. Archive verification may add `--check`.

Each lock-manifest row binds the exact
`kind/repository/task/revision/path/file SHA-256` tuple. A single checksum cannot
stand in for a task-templated artifact collection. The repository never guesses
these digests or versions for the run owner and never accepts placeholders as
formal readiness evidence.

Validation commands print only redacted receipts or error types. They do not
echo queries, function bodies, artifact content, or credentials.

## Fidelity labels and failure policy

Python `upstream` fidelity is established only when all of the following pass:

- a real staged and live-verified ArchGen scope;
- exact returned-set ReACC artifacts;
- a sealed and live-verified InferCom draft;
- complete summary and conversion artifacts;
- complete task-level artifact and receipt lock manifests;
- reviewed model, backend, dependency, source, and archive identities; and
- task-level safety and provenance binding.

The `upstream` label establishes algorithm, source, and artifact fidelity. It
does not restore unsafe historical inputs. ReACC corpora and queries, InferCom
function databases, drafts, UER queries, and FSR queries exclude the current
target content per task and use only the visible prefix. HCP's mandatory
safe-view deviation for suffix and dependency inputs is disclosed by
`archgen.safety-protocol.v1`, each method record, and the implementation commit;
formal reporting verifies every disclosure.

A missing or stale artifact, scope or draft mismatch, checksum failure, missing
safety disclosure, or incomplete identity chain must stop execution before the
final provider request or stop report admission. The system must not fall back
to a local scorer, raw function body, adapted backend, or replay timing.

Where an original baseline supports only Python, the Java implementation is
labeled `faithful_port`. Deterministic local implementations are labeled
`adapted` and are allowed only for no-API smoke tests or separately identified
diagnostic reports. Results labeled `adapted` or `faithful_port` must never be
renamed, merged, or used to fill an `upstream` formal table.
