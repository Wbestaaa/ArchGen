# Results guide

This guide explains where ArchGen writes results, which file to open first,
how metrics and timing are represented, and what may be shared publicly.

## Output layers

ArchGen has two result layers:

1. A **raw immutable run** under `runs/<timestamp>-<run-id>/`. It is the audit
   record for one language and one resolved experiment configuration.
2. A **derived report** under a user-selected directory, normally
   `runs/reports/<report-name>/`. It compares one or more validated raw runs.

Both directories use write-once publication. Do not edit a JSON/CSV file in
place: its `.provenance.json` sidecar binds the exact bytes by SHA-256.

## Current local diagnostic pilots

When the local pilot outputs are present, the completed API runs are:

| Language | Run directory | Mode | Tasks | Methods |
|---|---|---|---:|---:|
| Python | `runs/20260717T045037-d3bdbbc63b69/` | `api_pilot` | 5 | 9 |
| Java | `runs/20260717T045332-5230e591bc49/` | `api_pilot` | 5 | 9 |

Their comparison report is `runs/reports/pilot-5-20260717/`. These are
diagnostic native/adapted runs, not formal paper results. Five tasks per
language are far too few for a scientific conclusion; one exact match changes
EM by 20 percentage points.

The `runs/` tree is ignored by Git. A fresh clone will not contain these local
outputs; rerun the fixed pilot or obtain a separately reviewed release
artifact.

## Read a raw run

Open files in this order:

| File | What it answers |
|---|---|
| `run_manifest.json` | Did the run complete, in which mode, with how many failures and how much committed API cost? |
| `resolved_config.json` | Which scientific parameters and method profiles were used? |
| `resolved_execution.json` | Which tasks, repository revisions, implementation identity, safety protocol, and external artifacts were bound? |
| `dataset_manifest.json` | Which content-addressed dataset snapshot and task IDs were evaluated? |
| `environment.json`, `models.json` | Which Git/dependency/model/tokenizer/ENRE identities were observed? |
| `shared_architecture_timings.json` | What did the shared cold architecture preparation cost before method-specific work? |

Each method lives under:

```text
<run>/<language>/<method>/<config>/
├── predictions.json
├── metrics.json
├── timings.json
├── failures.json
├── task_records.jsonl
├── requests.jsonl
└── method_manifest.json
```

- `predictions.json` contains task-level status and completion plus prompt and
  evidence diagnostics. It may include benchmark-derived text; treat it as a
  restricted raw artifact.
- `metrics.json` contains aggregate and per-task EM, edit similarity (ES), and
  identifier precision/recall/F1.
- `timings.json` contains raw nested wall-clock events and aggregate count,
  mean, sample standard deviation, median, quartiles, and IQR.
- `failures.json` lists failed tasks. Failed tasks receive an empty prediction
  for evaluation rather than disappearing from the denominator.
- `requests.jsonl` is the append-only cache/network/retry/cost ledger. It stores
  request fingerprints and status, never an API key.
- `task_records.jsonl` is the resumable per-task source of truth.
- `method_manifest.json` binds the six method artifacts and their sidecars.

Example inspection commands:

```bash
jq '{status, execution_mode, failure_count, cost}' \
  runs/<timestamp>-<run-id>/run_manifest.json

jq '.metrics' \
  runs/<timestamp>-<run-id>/<language>/<method>/<config>/metrics.json

jq '.[] | {task_id, status, prediction}' \
  runs/<timestamp>-<run-id>/<language>/<method>/<config>/predictions.json
```

## Read a report

The main report files are:

| File | Contents |
|---|---|
| `metrics.csv` | One row per run/language/method with task count, fidelity, EM, ES, identifier precision/recall/F1, and source run reference. |
| `efficiency.csv` | One row per method and timing span with distribution statistics, cache hits, network calls, retries, and failures. |
| `efficiency.tex` | LaTeX rendering of the efficiency summary. |
| `report_manifest.json` | Report profile, selected metric, source run IDs, and artifact index. |
| `*.provenance.json` | SHA-256 and source-run lineage for the adjacent artifact. |

For readable terminal output:

```bash
column -s, -t < runs/reports/<report-name>/metrics.csv | less -S
column -s, -t < runs/reports/<report-name>/efficiency.csv | less -S
```

Metric values are percentages on `[0, 100]`. Always interpret them together
with `task_count`, language, method fidelity, and report profile.

## Generate a new report

Diagnostic subset/smoke report:

```bash
.venv/bin/python -m archgen --project-root . report \
  --runs \
    runs/<python-run>/run_manifest.json \
    runs/<java-run>/run_manifest.json \
  --output-dir runs/reports/<new-name> \
  --profile diagnostic
```

Formal main reporting uses `--profile formal-main` and rejects subset runs,
adapted fidelity, failures, incomplete datasets, unsealed provenance, missing
timing spans, or a noncanonical nine-method matrix. Formal ablation reporting
uses `--profile formal-ablation` and requires matched Python/Java evidence for
the selected `+ArchGen` method.

A report only emits lambda/K ablation tables and plots when the inputs contain
at least two distinct values for that parameter. A main or pilot run at the
single default `lambda=0.5`, `K=Auto` setting is not an ablation.

## Timing interpretation

The canonical spans are:

- Offline: `coarse_offline`, `fine_offline`, `total_offline`.
- Online: `task_view`, `intent_api`, `intent_embedding`, `module_ranking`,
  `coarse_retrieval`, `fine_retrieval`, `final_generation`, `total_online`.

`total_online` is measured as its own wall-clock span; it is not reconstructed
by subtracting or summing rounded components. Shared cold architecture timing
is stored once at the run root and must be reported with an explicit allocation
policy rather than silently charged to the first `+ArchGen` method.

## Integrity checks

Before using a result in a paper:

1. Confirm `run_manifest.status == "complete"` and `failure_count == 0`.
2. Confirm the intended `execution_mode` and every method's `fidelity`.
3. Use the appropriate report profile; never relabel `api_pilot` as formal.
4. Verify the source dataset, dependency, model, tokenizer, and implementation
   hashes in the run root.
5. Keep the run and report sidecars with their artifacts.
6. Run the formal reproducibility checklist in
   `docs/reproducibility_checklist.md`.

## Privacy and redistribution

Raw runs can contain local paths, benchmark source fragments, prompts,
retrieved evidence, and masked ENRE source mirrors. They remain ignored and
local by default. Do not commit or upload a raw run until both of these reviews
are complete:

- privacy review for host paths, user identifiers, and environment metadata;
- license review for CrossCodeEval and every included repository fragment.

Do not repair an old sealed run by editing it. Generate a separate curated
public export or rerun with the portable manifest/report generator. The
replication source archive built by `scripts/build_replication_package.sh`
contains only Git-tracked source, locks, schemas, tests, and documentation; it
excludes `.env`, `.git`, `.venv`, datasets, models, third-party worktrees, raw
runs, and reports.
