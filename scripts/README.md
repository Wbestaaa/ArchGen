# Script entry points

This directory contains the repository-level commands for environment setup,
experiments, validation, formal baseline preparation, reporting, workspace
cleanup, and source-package publication. Scientific transformations live in
[`src/archgen/stages/`](../src/archgen/stages/README.md); these scripts coordinate
those transformations without creating a second implementation of the method.

Run commands from the repository root unless a row explicitly says otherwise.
Python commands prefer `.venv/bin/python` when the managed environment exists.
The setup contract is documented in
[`docs/environment_setup.md`](../docs/environment_setup.md), and the external
baseline workflow is documented in
[`docs/official_baselines.md`](../docs/official_baselines.md).

## Safety conventions

- **Read-only** means the command does not intentionally write project
  artifacts. Normal Python imports can still create ignored `__pycache__`
  entries unless bytecode writing is disabled.
- **Exclusive publication** means an existing destination is rejected. A
  command never treats an old artifact as permission to overwrite it.
- **No paid API** means the script itself cannot call a paid inference or
  embedding service. It may still download packages or public assets when the
  table says that network access is possible.
- `--no-api` constrains the ArchGen wrapper. For an external producer it is not
  an operating-system network or filesystem sandbox; formal producer runs still
  require the isolation described in the baseline documentation.
- A live DeepSeek command requires a positive `--max-cost` and, where noted, an
  explicit confirmation environment variable. The cost guard is checked before
  every request.

## Environment, packaging, and cleanup

| Entry point | Purpose | Reads and writes | Network, API, and overwrite policy |
|---|---|---|---|
| [`bootstrap_environment.sh`](bootstrap_environment.sh) | Creates or reuses the managed CPython 3.12 environment, installs the exact dependency lock, installs pinned external assets and the tokenizer, checks Java, and validates both datasets. `--verify-only` performs the complete offline verification path. | Reads dependency, third-party, dataset, and configuration locks. It can create `.venv/`, populate ignored `utils/` trees and the Hugging Face cache, and optionally import one key into `.env`. | Normal mode can contact the package index, Git hosts, release hosting, and Hugging Face; `--verify-only` is offline and read-only. It never calls a paid model API. Existing valid assets are reused; conflicting, unsafe, or partially populated targets are rejected rather than overwritten. |
| [`fetch_external_assets.py`](fetch_external_assets.py) | Installs or verifies the source checkouts, ENRE release, UniXcoder checkpoint, and ReACC retriever pinned by `third_party.lock.json`. | Reads `third_party.lock.json`; writes only the ignored asset paths declared by that lock, using staging directories and post-install checks. | Installation may download public archives or model files. `--verify-only` performs no download or filesystem write. A mismatched existing asset fails closed. |
| [`fetch_pinned_tokenizer.py`](fetch_pinned_tokenizer.py) | Makes the pinned DeepSeek V4 Pro tokenizer snapshot available and verifies its resolved-tree checksum and local loading behavior. | Reads `third_party.lock.json` and the Hugging Face cache; normal mode may add the exact tokenizer snapshot to that cache. It does not download model weights. | Normal mode contacts Hugging Face only after an explicit local cache miss. `--verify-only` forces offline library settings and writes no project artifact. No inference API is called. |
| [`import_deepseek_env.py`](import_deepseek_env.py) | Extracts exactly one literal `DEEPSEEK_API_KEY` from a local dotenv file or verifies a managed one-key destination. | Reads the selected source or managed destination; creates a destination with mode `0600`, or with `--allow-existing` verifies that the existing value is identical and repairs only its permissions. | No network or provider call. It never prints the secret and refuses shell syntax, duplicate keys, symlinks, a different existing value, or an overwrite without `--allow-existing`. |
| [`exec_with_deepseek_env.py`](exec_with_deepseek_env.py) | Parses one managed DeepSeek key and replaces the current process with an argv command carrying that key in its environment. | Reads the named dotenv file. The helper itself writes nothing; the child command determines subsequent effects. | The helper performs no network call and never invokes a shell. Network, API, and publication behavior are entirely those of the child command. |
| [`clean_workspace.sh`](clean_workspace.sh) | Lists disposable source-workspace caches and, only with `--apply`, removes the validated allowlist. | The default is a strict dry run. `--apply` can delete Python bytecode under `src/`, `tests/`, `scripts/`, `vendor/`, and `utils/`; top-level mypy/pytest/Ruff caches; and top-level or `src/` `*.egg-info`. It never traverses `data/`, `.venv/`, `runs/`, or `.env`. | No network or API. This is deletion, not overwrite. Every candidate is revalidated for root containment, protected roots, and the explicit allowlist before removal. |
| [`build_replication_package.sh`](build_replication_package.sh) | Builds a deterministic, source-only `.tar.gz` from committed `HEAD` and emits a matching `.sha256` file. | Reads the clean Git tree, tracked source, nested remote configuration through the secret scanner, and publication-privacy patterns. Writes only the requested archive and checksum, using temporary files in the destination directory. Ignored datasets, models, runs, credentials, virtual environments, and `.git` are excluded by construction. | No network or model API. It rejects a dirty tree, tracked-but-ignored entries, unsafe Git modes or paths, credential/privacy findings, and any existing archive or checksum. `--prefix` must be a safe single directory name. |

Typical commands:

```bash
scripts/bootstrap_environment.sh
scripts/bootstrap_environment.sh --verify-only
scripts/clean_workspace.sh
scripts/clean_workspace.sh --apply
scripts/build_replication_package.sh
```

## Experiment and report launchers

| Entry point | Purpose | Reads and writes | Network, API, and overwrite policy |
|---|---|---|---|
| [`run_archgen.py`](run_archgen.py) | Adds `src/` to `sys.path` and delegates to the unified `archgen` CLI before editable installation is available. | The launcher itself only reads source. The selected `run`, `sweep`, `report`, or `stages` subcommand controls all artifacts. | No independent network or overwrite behavior; it is exactly a local facade over `archgen.cli`. |
| [`run_smoke.sh`](run_smoke.sh) | Executes the fixed Python and Java one-task, nine-method acceptance runs with deterministic no-API providers. | Reads the smoke configs, installed datasets, repositories, and local assets; writes two new immutable run directories under `runs/`. | No paid API and no credential load. Existing run directories are not overwritten. |
| [`run_pilot_experiments.sh`](run_pilot_experiments.sh) | Estimates or executes the fixed five-task, nine-method diagnostic pilot for one language. | Reads `configs/pilot/{python_5,java_5}.yaml`, the fixed task IDs, datasets, repositories, assets, and optional `.env`; writes one new run under `runs/`. | `--dry-run` is no-API. A live run requires `CONFIRM_PILOT_EXPERIMENT=YES` and a positive per-language `MAX_COST_USD`; it can call DeepSeek. It does not overwrite prior runs. Pilot rows use native/adapted fidelity and are not formal paper results. |
| [`run_full_experiments.sh`](run_full_experiments.sh) | Launches one guarded full Python or Java experiment from the locked main configuration. | Reads the full config, complete external inputs, reviewed baseline artifacts, credentials, and cost approval; writes a new immutable run tree. Python upstream HCP also reads `HCP_EMBEDDING_API_KEY` from the process environment. | Requires `CONFIRM_FULL_EXPERIMENT=YES` and a positive `MAX_COST_USD`; live runs call DeepSeek, and Python HCP can call its separately configured embedding service. It refuses unresolved prerequisites and never overwrites a completed run. |
| [`generate_reports.sh`](generate_reports.sh) | Aggregates one or more immutable run manifests into CSV, LaTeX, provenance, and optional plot artifacts. | Reads run directories or `run_manifest.json` paths; writes a caller-selected report directory. `PLOTS=1` enables lambda/K plots. | No network or model API. The report destination must be new or empty, and individual report artifacts use write-once publication. |

Examples:

```bash
scripts/run_smoke.sh
scripts/run_pilot_experiments.sh python --dry-run
scripts/generate_reports.sh runs/reports/example \
  runs/<python-run>/run_manifest.json \
  runs/<java-run>/run_manifest.json
```

See [`configs/README.md`](../configs/README.md) for the distinction between
smoke, diagnostic pilot, formal main, and ablation configurations.

## Validation and reproducibility checks

| Entry point | Purpose | Reads and writes | Network, API, and overwrite policy |
|---|---|---|---|
| [`preflight_dependency_lock.py`](preflight_dependency_lock.py) | Validates the dependency-lock schema, requirements targets, and hashes using only the Python standard library, so it is safe before pip executes. | Reads `dependency-lock.json` and its referenced requirement files. It writes nothing. | No network or API; read-only and fail-closed. |
| [`verify_dependency_lock.py`](verify_dependency_lock.py) | Compares installed distributions and selected runtime/model/dev/reporting profiles with the exact dependency manifest. | Reads `dependency-lock.json` and installed package metadata. It writes nothing intentionally. | No network or API; read-only. Repeat `--profile` to select profiles. |
| [`check_runtime_dependencies.py`](check_runtime_dependencies.py) | Verifies exact Tree-sitter distribution versions and parses small Python and Java canaries through the native grammars. | Reads installed package metadata and extension modules. It writes nothing intentionally. | No network or API; read-only. |
| [`check_java_runtime.py`](check_java_runtime.py) | Verifies Java 17 or newer and confirms that the pinned ENRE JAR loads without starting repository analysis. | Reads the Java executable and specified JAR; writes no artifact. | No network or API. It rejects a symlink/non-regular JAR or an incompatible runtime. |
| [`lock_dataset_snapshot.py`](lock_dataset_snapshot.py) | Builds or verifies the content-addressed lock for the complete Python and Java CrossCodeEval snapshots. | Reads both task JSONL files and every referenced repository byte. `--verify` is read-only; `--write` atomically replaces the selected lock with a newly calculated document. | No network or API. `--write` is intentionally mutating and should be used only when replacing the dataset, followed by review of the lock and dataset revisions. |
| [`scan_secrets.py`](scan_secrets.py) | Scans tracked and untracked source plus nested Git remote URLs without echoing matching values. | Reads source and local Git configuration; emits only `path:line:category` findings. It writes nothing. | No network or API. A finding or scan failure produces a nonzero exit. |
| [`check_publication_privacy.py`](check_publication_privacy.py) | Rejects machine-specific Linux, macOS, Windows, and local-file home paths in Git-tracked text. | Reads only Git-tracked regular UTF-8 text files and reports sanitized path/line/kind findings. Ignored datasets, models, raw runs, virtual environments, and credentials are outside its deliberate scope. | No network or API; read-only. This is the same tracked-source privacy gate invoked by the replication-package builder. |
| [`run_checks.sh`](run_checks.sh) | Runs the complete acceptance sequence: dependency/runtime checks, compile, Ruff, mypy, unit, integration, regression, leakage, secret/privacy scans, and two no-API smokes. | Reads the complete local environment and external inputs. `compileall` creates ignored bytecode caches, and the two smoke gates create new immutable runs. | No paid API and no download. It fails on a missing tool or failed gate instead of silently skipping it. |

The standard acceptance command is:

```bash
scripts/run_checks.sh
```

## Formal baseline preparation

These commands form a checksum-sealed JSON chain. They are advanced preparation
tools, not shortcuts around the unified runner. Exact commands, required model
identities, and external isolation requirements are in
[`docs/official_baselines.md`](../docs/official_baselines.md).

| Entry point | Purpose | Reads and writes | Network, API, and overwrite policy |
|---|---|---|---|
| [`stage_archgen_scopes.py`](stage_archgen_scopes.py) | Builds the shared safe architecture, performs task intent/ranking, and seals exact `CandidateScope` entries for later ReACC+ArchGen `live_verify`. | Reads a complete Python config/dataset and local models/tools; writes a staging run and an exclusive candidate-scope replay at `--output`. `--resume` accepts only byte-identical reconstruction. | Live mode can call DeepSeek and requires `CONFIRM_ARCHGEN_SCOPE_STAGE=YES` plus a positive cost cap. `--no-api` is diagnostic/cache-only and cannot establish formal evidence. No artifact overwrite is allowed. |
| [`stage_infercom_drafts.py`](stage_infercom_drafts.py) | Generates and seals InferCom drafts, request/timing provenance, and the replay JSON needed to prepare exact FSR summaries. | Reads the formal Python config and complete safe task views; writes an append-only staging run and the configured exclusive draft artifact. | Live mode can call DeepSeek and requires `CONFIRM_INFERCOM_DRAFT_STAGE=YES` plus a positive cost cap. `--no-api` only reuses an existing successful ledger. Published artifacts are not overwritten. |
| [`export_reacc_input_pack.py`](export_reacc_input_pack.py) | Exports immutable, target-excluded ReACC JSON packs, including the exact sealed ArchGen scope when the augmented method requires it. | Reads a Python experiment config, dataset/repositories, and optional scope manifest with its SHA; writes new task packs below `--output-dir`. | `--no-api` is mandatory. No network, credential read, provider call, pickle load, or overwrite. Formal export does not permit a task subset. |
| [`export_infercom_summary_input_pack.py`](export_infercom_summary_input_pack.py) | Exports the sealed function bodies and task/query identities required by the InferCom summary producer. | Reads the dataset/repositories, sealed draft, pinned checkout, and optional candidate-scope manifest; writes one new strict JSON input pack. | `--no-api` is mandatory. No network or pickle. Partial data requires explicit `--fixture-mode`; normal output is exclusive. |
| [`reacc_upstream_producer_adapter.py`](reacc_upstream_producer_adapter.py) | In `preflight` mode verifies a reviewed ReACC environment; in `produce` mode runs the locked processor, max-over-eight FAISS retrieval, and BEIR/Elasticsearch sparse retrieval for one sealed pack. | Reads a reviewed environment lock, clean archived checkout, checkpoint, parser library, and input pack. Produce mode stages the parser into the ephemeral checkout and exclusively publishes one dense/sparse JSON pair. | No paid/provider API. It connects only to the reviewed loopback Elasticsearch service but must still run in the external offline isolation boundary. It rejects the shipped unreviewed environment template and all output collisions. |
| [`run_upstream_producer.py`](run_upstream_producer.py) | Executes a pinned ReACC or InferCom producer through an argv-only bridge with a sanitized environment and records an execution receipt. | Reads the locked checkout archive, dependency/model identities, input pack, and child argv; writes the declared raw output(s) and a receipt. Provider credentials and dotenv variables are removed. | `--no-api` is mandatory, but the child process still requires an OS/container sandbox. The bridge does not invoke a shell and refuses conflicting or unsafe destinations. |
| [`convert_reacc_official_results.py`](convert_reacc_official_results.py) | Converts independently sealed ReACC input, dense, and sparse JSON into the strict v2 artifacts consumed by the runner plus a conversion receipt. | Reads three JSON inputs and their whole-file SHA locks plus reviewed backend/model identities; writes a dense artifact, sparse artifact, and receipt as one validated publication bundle. | No network, API, ReACC import, dotenv, or pickle. All destinations must be new; partial publication is rolled back. |
| [`convert_infercom_summary_results.py`](convert_infercom_summary_results.py) | Converts a sealed InferCom summary input pack and raw response file into immutable per-task summary artifacts and a conversion manifest. | Reads both JSON files, SHA locks, and expected model/backend identity; writes new artifacts below `--output-dir`. | No network, API, or pickle. Existing artifact names are rejected. `--fixture-mode` is explicitly non-formal. |
| [`validate_baseline_artifact.py`](validate_baseline_artifact.py) | Validates one strict baseline/interchange JSON artifact and optionally binds it to an expected repository revision and SHA-256. | Reads one artifact; writes nothing. | No network or API. Failures emit only sanitized type/status metadata. |
| [`build_baseline_artifact_lock.py`](build_baseline_artifact_lock.py) | Validates every configured task artifact for one upstream family and creates the canonical full-dataset SHA-256 coverage table. | Reads the formal config, complete dataset/repositories, task artifacts, and associated scope/draft evidence. Normal mode exclusively creates the configured lock manifest; `--check` compares an existing manifest without replacing it. | No network, API, credential read, or pickle. Partial datasets, symlinks, invalid artifacts, and overwrite attempts are rejected. |
| [`build_upstream_receipt_lock.py`](build_upstream_receipt_lock.py) | Validates and locks the complete set of ReACC producer and conversion receipts. | Reads the formal config, all task input packs/receipts/conversion receipts, and declared identities; writes one new configured receipt-lock JSON. | `--no-api` is required. No network or provider call, and the destination is exclusive. |

## Generated files

Python imports, pytest, mypy, Ruff, editable installation, and the explicit
`compileall` gate can create ignored cache directories. They are not experiment
artifacts and are never included in the source replication archive. Preview or
remove only the repository-owned cache allowlist with:

```bash
scripts/clean_workspace.sh
scripts/clean_workspace.sh --apply
```

Do not manually delete `runs/` when preserving an experiment. The run manifest
and provenance sidecars are the integrity index for its predictions, metrics,
timings, requests, and failures.
