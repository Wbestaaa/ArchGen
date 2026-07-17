# ArchGen Replication Package

This repository is the experiment system for evaluating ArchGen on repository-level
code completion. It provides one leakage-safe implementation for Python and Java,
with a five-stage ArchGen pipeline, six baselines, three ArchGen-enhanced variants,
CrossCodeEval-compatible evaluation, timing, immutable run artifacts, cost controls,
and reproducibility checks.

The package distinguishes scientific fidelity explicitly:

- `native` denotes behavior defined by this package, such as Zero-Shot,
  InFile-Only, and Random-All.
- `upstream` denotes a locked upstream implementation and its reviewed external
  artifacts.
- `faithful_port` denotes a language port that preserves the documented algorithm
  when no upstream implementation exists for that language.
- `adapted` denotes a local diagnostic implementation. It is useful for smoke tests
  and pilots, but it is not an upstream reproduction claim.

The fixed five-task Python and Java pilots exercise the complete system with all
nine methods, but they use native/adapted baseline profiles. They are diagnostic
evidence only. They are not formal paper results, and this repository does not claim
that the full paper experiment has been reproduced.

## Scientific scope

### Five stages

| Stage | Package | Responsibility | Principal output |
|---:|---|---|---|
| 1 | `archgen.stages.step1_architecture_recovery` | Combine directory, directed static-analysis, and semantic signals; recover modules and directed module dependencies. | `ArchitectureRecoveryOutput` |
| 2 | `archgen.stages.step2_module_indexing` | Build stable module records, representative paths, safe summaries, neighbors, evidence, and embeddings. | `ModuleIndexOutput` |
| 3 | `archgen.stages.step3_coarse_retrieval` | Infer safe intent, mix semantic and structural scores, and select an Auto or fixed-K candidate scope. | `CandidateScope` |
| 4 | `archgen.stages.step4_fine_retrieval` | Run the selected baseline retriever only within the task-visible repository and permitted candidate scope. | Evidence fragments |
| 5 | `archgen.stages.step5_code_generation` | Construct the final prompt and request or deterministically mock one completion. | Prediction |

Evaluation is outside Stage 5. Only the evaluator can access the hidden
`EvaluationLabel`; methods, retrieval, summaries, embeddings, and provider prompts
receive only the task-safe view. Inspect the machine-readable stage registry with:

```bash
.venv/bin/python -m archgen --project-root . stages --json
```

### Nine methods

The method order is fixed across the main configurations.

| Display name | Configuration name | Retrieval behavior |
|---|---|---|
| Zero-Shot | `zero_shot` | Uses only the benchmark query prefix. |
| InFile-Only | `infile_only` | Uses the validated cursor prefix and no suffix. |
| Random-All | `random_all` | Samples non-target 300-whitespace-token blocks deterministically and without replacement. |
| ReACC | `reacc` | Uses the configured ReACC dense/BM25 profile. |
| InferCom | `infercom` | Uses draft, UER/FSR, API-evidence, and final-generation phases. |
| HCP | `hcp` | Uses dependency hierarchy, Top-K/Top-P selection, and hierarchical compression. |
| ReACC + ArchGen | `reacc_archgen` | Adds the configured ArchGen intervention to ReACC. |
| InferCom + ArchGen | `infercom_archgen` | Adds the configured ArchGen intervention to InferCom. |
| HCP + ArchGen | `hcp_archgen` | Adds the configured ArchGen intervention to HCP. |

Each `+ArchGen` row must match its paired baseline in fidelity, fine retriever,
generation settings, and budgets. Only the declared ArchGen intervention boundary
may differ. The main protocol uses `scope_only`; `scope_intent` and `full_archgen`
remain available as separately labelled configurations.

### Leakage boundary

The loader separates each example into a method-visible `CompletionTask` and an
evaluator-only `EvaluationLabel`. The implementation then enforces these rules:

- benchmark target files are path-only nodes during shared architecture recovery;
- the current target file is exposed through a prefix-only task overlay;
- task-specific indexes exclude the current target file before parsing or cache
  lookup;
- `groundtruth`, suffix, `right_context`, and their derivatives are unavailable to
  methods and providers;
- statement, suffix, identifier, and canary checks fail closed;
- request reuse requires matching task-view, configuration, model, and payload
  fingerprints.

The complete contract is documented in
[`docs/experiment_protocol.md`](docs/experiment_protocol.md).

## Repository map

Every managed top-level workspace directory has a local English README describing
its contents and ownership in more detail.

```text
ArchGen/
├── artifacts/          Versioned schemas for trusted baseline interchange artifacts
├── configs/            Dataset, baseline, ArchGen, smoke, pilot, full, and sweep YAML
├── data/               External CrossCodeEval tasks and repository snapshots
├── docs/               Protocol, fidelity, traceability, schema, and results guides
├── environments/       Isolated upstream-producer environment specifications
├── runs/               Ignored immutable runs and derived reports created locally
├── scripts/            Bootstrap, validation, execution, conversion, and release tools
├── src/                Installable Python source tree
│   └── archgen/        Core domain, stages, baselines, runner, evaluator, and reporting
├── tests/              Unit, integration, regression, and leakage suites and fixtures
├── utils/              Ignored external tools, source checkouts, and model checkpoints
└── vendor/             Reviewed evaluator source included with provenance and license
```

Important root files are:

| File | Purpose |
|---|---|
| `pyproject.toml` | Package metadata, console entry point, and development-tool configuration. |
| `requirements.lock` | Exact Python environment used by the managed bootstrap path. |
| `requirements.txt` / `requirements-dev.txt` | Human-readable runtime and development requirement entry points. |
| `environment.yml` | Conda alternative for creating an ArchGen environment. |
| `dependency-lock.json` | Machine-checked dependency identity and profile lock. |
| `dataset-lock.json` | Content lock for task JSONL files and referenced repository trees. |
| `third_party.lock.json` | Source revisions and checksums for tools, evaluators, and local model assets. |
| `.env.example` | Credential-file template; `.env` itself is ignored. |

See [`docs/repository_structure.md`](docs/repository_structure.md) for module
ownership and [`scripts/README.md`](scripts/README.md) for a description of every
executable script.

## Prerequisites and external resources

The managed replication environment targets Linux x86-64 with CPython 3.12, Git,
and a Java 17 or newer runtime. A GPU is optional; local embeddings can run on CPU,
although they are slower. The source archive intentionally does not distribute
large or separately licensed resources.

Install these resources before running the scientific workflows:

1. **CrossCodeEval tasks and repositories.** Place the Python and Java task JSONL
   files and repository snapshots under the paths declared by
   `configs/datasets/*.yaml`. Follow [`data/README.md`](data/README.md), then verify
   the installed bytes against `dataset-lock.json`. The
   [official CrossCodeEval repository](https://github.com/amazon-science/cceval)
   asks researchers who need the raw data to contact its maintainers; obtain it
   through that authorized channel rather than redistributing a local snapshot.
2. **Static-analysis tools.** The bootstrap installs or verifies the locked
   ENRE-Python source tree and ENRE-Java release JAR under `utils/`.
3. **Baseline sources.** ReACC, InferCom, and HCP-Coder checkouts are pinned by
   `third_party.lock.json`. Formal Python ReACC and InferCom additionally require
   reviewed outputs produced in the isolated environments documented under
   `environments/`.
4. **Local model assets.** UniXcoder and the ReACC retriever checkpoints are pinned
   by revision and full-tree checksum. The DeepSeek tokenizer snapshot is pinned
   separately and is used for local request budgeting.
5. **Evaluator.** The required CrossCodeEval evaluator source is vendored under
   `vendor/cceval/` at the locked upstream revision. Its license and provenance
   travel with the package.

The bootstrap script downloads or verifies pinned tools and model assets; it does
not download the CrossCodeEval dataset and never sends a paid model request.
Detailed installation and lock semantics are in
[`docs/environment_setup.md`](docs/environment_setup.md) and
[`utils/README.md`](utils/README.md).

## Quick start

### 1. Install the external dataset

Populate `data/completion_tasks/` and `data/repositories/` as described in
[`data/README.md`](data/README.md). The final bootstrap step validates both complete
language datasets, so an incomplete snapshot causes a deliberate failure.

### 2. Bootstrap the locked environment

```bash
scripts/bootstrap_environment.sh
```

This creates `.venv`, installs `requirements.lock`, installs the package in editable
mode, fetches or verifies pinned external assets and the tokenizer, checks Python and
Java runtime contracts, and validates both datasets without API access.

For a network-free recheck of an existing installation:

```bash
scripts/bootstrap_environment.sh --verify-only
```

The equivalent core installation, when resources are managed manually, is:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install 'pip==24.3.1'
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/python -m pip check
.venv/bin/python scripts/verify_dependency_lock.py --project-root .
```

### 3. Configure provider credentials only when needed

No-API validation, smoke tests, and dry runs do not need a key. Live DeepSeek
execution accepts only this entry in the ignored root `.env` file:

```dotenv
DEEPSEEK_API_KEY=replace-with-a-current-key
```

Protect the file locally:

```bash
chmod 600 .env
```

The endpoint, model ID, and decoding controls live in the validated configuration,
not in `.env`. Python formal HCP also requires a separately approved
`HCP_EMBEDDING_API_KEY` in the process environment; do not add it to this file.

### 4. Run the acceptance gates

```bash
scripts/run_checks.sh
```

The gate checks dependency integrity, compilation, Ruff, mypy, unit tests,
integration tests, evaluator regression, leakage tests, secret/privacy scans, and
one no-API smoke task for each language.

## Main workflows

### Verify the installed snapshot

Use this sequence after moving the package, updating external resources, or before
starting a new experiment batch:

```bash
scripts/bootstrap_environment.sh --verify-only
.venv/bin/python scripts/lock_dataset_snapshot.py --verify
scripts/run_checks.sh
```

These checks are read-only with respect to the dataset. Use the dataset lock's
`--write` operation only when intentionally replacing the scientific snapshot and
review the resulting lock change before committing it.

### Run the no-API smoke suite

```bash
scripts/run_smoke.sh
```

The smoke suite runs one fixed Python task and one fixed Java task through all nine
method rows with deterministic providers. It verifies orchestration and artifact
publication, not model effectiveness. Output is still written to `runs/` so the
result contract is exercised end to end.

### Run the fixed five-task diagnostic pilots

Estimate each language first; these commands do not contact a provider:

```bash
scripts/run_pilot_experiments.sh python --dry-run
scripts/run_pilot_experiments.sh java --dry-run
```

After reviewing the current estimates, set a numeric, positive, per-language hard
limit in `MAX_COST_USD`. Paid execution requires a second explicit confirmation:

```bash
export MAX_COST_USD="${APPROVED_PER_LANGUAGE_USD}"
export CONFIRM_PILOT_EXPERIMENT=YES
scripts/run_pilot_experiments.sh python
scripts/run_pilot_experiments.sh java
```

The two invocations have independent cost ledgers. Re-run the estimator and approve
the limit before every paid batch. Pilot configuration, fixed task IDs, and the
labeling rules are in [`configs/pilot/README.md`](configs/pilot/README.md).

### Validate and estimate a formal run

Configuration validation and cost estimation are separate from live readiness:

```bash
.venv/bin/python -m archgen --project-root . run \
  --config configs/full/crosscodeeval_python.yaml \
  --no-api --validate-only

.venv/bin/python -m archgen --project-root . run \
  --config configs/full/crosscodeeval_python.yaml \
  --dry-run --no-api --max-cost 0

.venv/bin/python -m archgen --project-root . run \
  --config configs/full/crosscodeeval_java.yaml \
  --dry-run --no-api --max-cost 0
```

Passing these commands proves local schema, dataset, and estimation readiness. It
does not prove that Python upstream baseline artifacts, provider credentials, or an
approved live cost limit exist.

### Run a formal experiment

Formal execution is deliberately fail-closed. Complete
[`docs/reproducibility_checklist.md`](docs/reproducibility_checklist.md), prepare
and lock the external baseline artifacts described in
[`docs/official_baselines.md`](docs/official_baselines.md), inspect the latest dry
run, and then launch one language at a time:

```bash
export MAX_COST_USD="${APPROVED_PER_LANGUAGE_USD}"
export CONFIRM_FULL_EXPERIMENT=YES
scripts/run_full_experiments.sh python
```

The Python upstream HCP profile additionally requires:

```bash
export HCP_EMBEDDING_API_KEY="${APPROVED_HCP_KEY}"
```

Java uses the configured faithful ports and is launched independently:

```bash
export MAX_COST_USD="${APPROVED_JAVA_USD}"
export CONFIRM_FULL_EXPERIMENT=YES
scripts/run_full_experiments.sh java
```

The placeholders above must be supplied by the experiment operator. The launcher
accepts only finite positive cost limits and refuses to treat one limit as a shared
budget across languages.

For an interrupted, incomplete run, use the original run ID, resolved
configuration, and cost cap:

```bash
.venv/bin/python scripts/exec_with_deepseek_env.py --env-file .env -- \
  .venv/bin/python -m archgen --project-root . run \
  --config configs/full/crosscodeeval_java.yaml \
  --resume --run-id '<existing-run-id>' \
  --max-cost "${APPROVED_JAVA_USD}"
```

Resume reuses only successful requests with matching fingerprints. A completed run
is immutable and cannot be overwritten.

### Estimate and execute ablations

The sweep command estimates by default. These commands are no-API planning runs:

```bash
.venv/bin/python -m archgen --project-root . sweep \
  --config configs/ablations/lambda_sweep.yaml --no-api

.venv/bin/python -m archgen --project-root . sweep \
  --config configs/ablations/fixed_k_sweep.yaml --no-api
```

After the same formal-readiness and cost review used for main experiments, execute a
locked sweep by adding `--execute` and a positive cap. Load the local DeepSeek key
without exposing it on the command line:

```bash
.venv/bin/python scripts/exec_with_deepseek_env.py --env-file .env -- \
  .venv/bin/python -m archgen --project-root . sweep \
  --config configs/ablations/lambda_sweep.yaml \
  --execute --max-cost "${APPROVED_SWEEP_USD}"
```

The lambda sweep covers the locked values in
`configs/ablations/lambda_sweep.yaml`; the fixed-K sweep covers the values in
`configs/ablations/fixed_k_sweep.yaml`. Do not infer an ablation curve from a main
run containing only the default parameter value.

### Generate reports

Use the strict main profile for complete formal Python and Java manifests:

```bash
scripts/generate_reports.sh \
  runs/reports/<new-formal-report-name> \
  runs/<python-run-id>/run_manifest.json \
  runs/<java-run-id>/run_manifest.json
```

For diagnostic pilots or smoke runs, select the diagnostic admission policy
explicitly:

```bash
.venv/bin/python -m archgen --project-root . report \
  --runs \
    runs/<python-run-id>/run_manifest.json \
    runs/<java-run-id>/run_manifest.json \
  --output-dir runs/reports/<new-diagnostic-report-name> \
  --profile diagnostic
```

Add `--plots` to the direct CLI command, or set `PLOTS=1` when using
`scripts/generate_reports.sh`. Report directories must be new or empty. The
reporter verifies source manifests, provenance sidecars, scientific admission
rules, and linked artifact hashes before publishing derived files.

## Where results are stored

ArchGen writes two layers of ignored, local output.

### Raw immutable runs

Each invocation creates a new directory:

```text
runs/<timestamp>-<run-id>/
├── run_manifest.json
├── resolved_config.json
├── resolved_execution.json
├── dataset_manifest.json
├── environment.json
├── models.json
├── validation.json
├── shared_architecture_timings.json
└── <language>/
    ├── _shared/<config>/...
    └── <method>/<config>/
        ├── predictions.json
        ├── metrics.json
        ├── timings.json
        ├── failures.json
        ├── task_records.jsonl
        ├── requests.jsonl
        └── method_manifest.json
```

Open `run_manifest.json` first. It records the run status, execution mode, language,
method records, failure count, and committed cost. Then use:

- `resolved_config.json` to identify scientific parameters and fidelity labels;
- `dataset_manifest.json` to identify the content-addressed dataset and selected
  task IDs;
- `metrics.json` for EM, edit similarity, and identifier precision/recall/F1;
- `timings.json` for raw wall-clock spans and aggregate distributions;
- `failures.json` to confirm whether any task received an empty failed prediction;
- `requests.jsonl` to audit cache hits, network calls, retries, fingerprints, and
  cost without storing credentials;
- `predictions.json` to inspect per-task completions and diagnostics.

Every sealed artifact has a `.provenance.json` sidecar containing its checksum and
lineage. Do not edit a run in place. If inputs or code change, create a new run.

### Derived reports

Reports normally live under:

```text
runs/reports/<report-name>/
├── metrics.csv
├── efficiency.csv
├── efficiency.tex
├── report_manifest.json
└── *.provenance.json
```

`metrics.csv` is the quickest comparison view; always read each row together with
its language, task count, fidelity, and report profile. `efficiency.csv` summarizes
the offline and online timing spans, cache/network/retry counts, and failures.
`report_manifest.json` binds the report to its source run manifests. Lambda or K
tables and plots are emitted only when the accepted inputs contain at least two
distinct values for that parameter.

Example terminal inspection:

```bash
jq '{status, execution_mode, failure_count, cost}' \
  runs/<timestamp>-<run-id>/run_manifest.json

column -s, -t < runs/reports/<report-name>/metrics.csv | less -S
```

Metric values are percentages on `[0, 100]`. `total_online` is measured as an
independent nested wall-clock span; it is not reconstructed by adding rounded
components. Shared cold architecture preparation is recorded separately so a
reporting policy can allocate it explicitly.

Raw runs may contain benchmark-derived prompts, evidence, source fragments, and
environment metadata. They are ignored by Git and must pass both privacy and source
license review before redistribution. See
[`docs/results_guide.md`](docs/results_guide.md) for the complete reading order and
interpretation rules.

## Generated caches and workspace cleanup

`__pycache__` directories and `.pyc` files are normal CPython bytecode caches. Python
usually creates them when modules are imported; test, lint, and type-check tools also
create `.pytest_cache/`, `.ruff_cache/`, and `.mypy_cache/`. They improve repeated
startup and analysis time, are ignored by Git, and can be removed at any time from
the source workspace. They will normally reappear during later commands.

Preview the repository's bounded cleanup operation:

```bash
scripts/clean_workspace.sh
```

Apply exactly the displayed cleanup:

```bash
scripts/clean_workspace.sh --apply
```

The script removes only allowlisted bytecode/tool/build caches under the source,
test, script, vendor, and utility trees plus top-level tool caches and `*.egg-info`.
It deliberately does not traverse or modify `data/`, `.venv/`, `runs/`, or `.env`.
This boundary matters: externally supplied repository snapshots can contain
`__pycache__` entries whose bytes are part of `dataset-lock.json`. A global command
such as `find . -name __pycache__ -delete` can therefore invalidate the dataset and
must not be used.

For a one-off Python process that should not write bytecode, use either:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m archgen --help
.venv/bin/python -B -m archgen --help
```

These options suppress CPython bytecode writes only; pytest, Ruff, mypy, model
libraries, and experiment stages can still maintain their own explicit caches.

## Build a source-only replication archive

Commit the reviewed source changes and ensure the non-ignored Git worktree is clean,
then run:

```bash
scripts/build_replication_package.sh
```

The builder:

1. validates Git tree entries and refuses a dirty worktree;
2. runs credential and workstation-path scans;
3. creates a deterministic `git archive` compressed with normalized gzip metadata;
4. writes the archive and a SHA-256 checksum under `dist/` without overwriting an
   existing file.

The archive contains only committed source, configuration, locks, schemas, tests,
vendored evaluator files, and documentation. It excludes `.git`, `.env`, `.venv`,
external datasets, model weights, third-party worktrees, raw runs, reports, and local
caches. Excluding `.git` also excludes local Git identity metadata from the release
archive.

Use `--output` and `--prefix` only when a release process requires custom names:

```bash
scripts/build_replication_package.sh \
  --output dist/<new-archive-name>.tar.gz \
  --prefix <archive-root-directory>
```

## Privacy and security

- Never commit `.env`, credentials, model-service tokens, credential-bearing URLs,
  or copied terminal output containing secrets.
- The request ledger stores fingerprints and accounting data, never API-key values
  or API-key hashes.
- `scripts/scan_secrets.py` scans tracked source and nested Git remotes for credential
  patterns. `scripts/check_publication_privacy.py` scans tracked text for personal
  workstation paths.
- Do not publish raw `runs/` until local paths and benchmark-derived source have
  passed privacy and license review.
- Removing a leaked value from the worktree does not revoke it. Rotate any exposed
  credential at its provider and review repository history separately.
- Do not rewrite Git history as part of routine cleanup. The source-only archive is
  the publication path when Git metadata should not be distributed.

The package uses append-only request and task ledgers, hard pre-request cost checks,
write-once artifacts, and SHA-256 provenance. These controls support auditing; they
do not replace provider account limits, network isolation for upstream producers, or
human release review.

## Current limitations and release checklist

Before claiming or publishing a formal reproduction:

- install and verify the exact CrossCodeEval snapshot in `dataset-lock.json`;
- verify all source, tool, tokenizer, and model identities in
  `third_party.lock.json` and `dependency-lock.json`;
- prepare, review, and lock the formal Python ReACC and InferCom external artifacts,
  producer receipts, scope replay, and draft replay;
- obtain a verifiable identity and environment record for the original InferCom
  summary checkpoint, or report a different backend only under its adapted label;
- confirm the Python HCP upstream embedding service, credential, current pricing,
  and cost cap independently;
- run the current full acceptance gate and preserve its log;
- approve the latest per-language dry-run estimate before enabling a paid run;
- require zero failures, the intended fidelity labels, complete provenance, and the
  correct formal report admission profile;
- review raw artifacts for dataset/source licensing and privacy before release;
- add project-owner-approved license and citation metadata before a public source
  release. This package does not invent authorship, licensing, or publication data.

The most important unresolved scientific boundary is the Python upstream baseline
evidence chain. The full Python configuration intentionally fails closed until its
external artifacts and identities are supplied. Do not weaken validation, substitute
an arbitrary model, or relabel an adapted pilot to bypass that boundary.

## Documentation index

| Document | Use it for |
|---|---|
| [`docs/README.md`](docs/README.md) | Complete documentation map. |
| [`docs/environment_setup.md`](docs/environment_setup.md) | Locked environment, external resources, and credential setup. |
| [`docs/repository_structure.md`](docs/repository_structure.md) | Package boundaries and directory ownership. |
| [`docs/experiment_protocol.md`](docs/experiment_protocol.md) | Scientific defaults, task safety, five-stage protocol, and timing. |
| [`docs/official_baselines.md`](docs/official_baselines.md) | ReACC, InferCom, and HCP fidelity and external artifact workflows. |
| [`docs/baseline_implementation_notes.md`](docs/baseline_implementation_notes.md) | Method-by-method implementation decisions and deviations. |
| [`docs/run_artifact_schema.md`](docs/run_artifact_schema.md) | Immutable run hierarchy, manifests, ledgers, and provenance. |
| [`docs/results_guide.md`](docs/results_guide.md) | Where results live and how to inspect and interpret them. |
| [`docs/reproducibility_checklist.md`](docs/reproducibility_checklist.md) | Formal preflight and release acceptance checklist. |
| [`docs/paper_code_traceability.md`](docs/paper_code_traceability.md) | Paper concept to configuration, code, and test mapping. |
| [`docs/implementation_gap_analysis.md`](docs/implementation_gap_analysis.md) | Historical gap analysis and implementation status. |
| [`scripts/README.md`](scripts/README.md) | Purpose, inputs, outputs, and safety behavior of every script. |
| [`configs/README.md`](configs/README.md) | Configuration composition, entry points, and fidelity invariants. |
| [`src/archgen/stages/README.md`](src/archgen/stages/README.md) | Five-stage service contracts. |
| [`src/archgen/baselines/README.md`](src/archgen/baselines/README.md) | Nine-method registry and baseline profiles. |

For CLI discovery:

```bash
.venv/bin/python -m archgen --help
.venv/bin/python -m archgen run --help
.venv/bin/python -m archgen sweep --help
.venv/bin/python -m archgen report --help
```
