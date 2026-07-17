# Experiment configurations

This directory is the declarative control plane for every ArchGen run. YAML
files describe datasets, method fidelity, ArchGen intervention boundaries,
model/tool identities, runtime controls, and ablation sweeps. The strict schema
is implemented in [`src/archgen/config.py`](../src/archgen/config.py): unknown
fields, invalid combinations, duplicate methods, or a changed nine-method order
fail during configuration loading.

Configuration files never contain API keys. A zero cost value in a tracked
configuration is an intentional guard: live launchers require the operator to
provide a separately reviewed positive hard limit.

## Composition rules

An experiment entry point can contain an `include` list. Included paths are
resolved relative to the file that declares them. Mappings are merged
recursively from left to right, then the declaring file is applied last. Lists,
including `methods`, are replaced as complete values rather than concatenated.
Include cycles are rejected.

For example, the Python pilot includes the full Python configuration but
replaces its formal method list with nine native/adapted diagnostic rows. That
replacement is deliberate; it does not weaken the formal configuration.

Every resolved experiment is validated as one immutable model and receives a
SHA-256 configuration fingerprint. The resolved value, rather than the source
fragment alone, is written into each run.

## File map

### Dataset fragments

| File | Role |
|---|---|
| [`datasets/crosscodeeval_python.yaml`](datasets/crosscodeeval_python.yaml) | Declares the 2,665-task Python JSONL file, shared repository root, and content-addressed revision from `dataset-lock.json`. |
| [`datasets/crosscodeeval_java.yaml`](datasets/crosscodeeval_java.yaml) | Declares the 2,139-task Java JSONL file, shared repository root, and content-addressed revision from `dataset-lock.json`. |

These fragments are not runnable alone because they contain no method list.
Installation and byte-level verification are documented in
[`data/README.md`](../data/README.md).

### Baseline fragments

| File | Method and intended use |
|---|---|
| [`baselines/zero_shot.yaml`](baselines/zero_shot.yaml) | Native Zero-Shot using only the benchmark query prefix and no retrieval. |
| [`baselines/infile_only.yaml`](baselines/infile_only.yaml) | Native InFile-Only using the validated complete cursor prefix and no suffix. |
| [`baselines/random_all.yaml`](baselines/random_all.yaml) | Native deterministic Random-All sampling over non-target 300-whitespace-token blocks. |
| [`baselines/reacc.yaml`](baselines/reacc.yaml) | Python upstream ReACC artifact template. It requires reviewed dense/sparse artifacts and a full artifact-lock manifest before a formal run. |
| [`baselines/infercom.yaml`](baselines/infercom.yaml) | Python upstream InferCom template with live-verified drafts and sealed summary artifacts. |
| [`baselines/hcp.yaml`](baselines/hcp.yaml) | Adapted UniXcoder smoke profile for HCP; it is not the Python upstream embedding profile. |

These are reusable method fragments, not complete experiment entry points.
The implementation and fidelity labels are described in
[`src/archgen/baselines/README.md`](../src/archgen/baselines/README.md).

### ArchGen intervention fragments

| File | Visible intervention |
|---|---|
| [`archgen/scope_only.yaml`](archgen/scope_only.yaml) | Uses the recovered architecture to restrict fine retrieval to the selected candidate scope. Intent is not added to the retrieval query or final prompt. This is the main default. |
| [`archgen/scope_intent.yaml`](archgen/scope_intent.yaml) | Restricts scope and also exposes the safe inferred intent to the fine retriever. |
| [`archgen/full_archgen.yaml`](archgen/full_archgen.yaml) | Applies scope and intent, and exposes the allowed architecture context to final prompt construction. |

All three lock the main coarse defaults: `lambda=0.5`, Auto budget,
`alpha=0.5`, `B_min=1`, `B_max=5`, and `rho=0.5`. They require a dataset and
method list from another fragment.

### Main experiment entry points

| File | Protocol |
|---|---|
| [`full/crosscodeeval_python.yaml`](full/crosscodeeval_python.yaml) | Full Python nine-method matrix. ReACC, InferCom, and HCP are labelled `upstream`; unresolved producer receipts and reviewed artifact identities intentionally prevent a premature live formal run. |
| [`full/crosscodeeval_java.yaml`](full/crosscodeeval_java.yaml) | Full Java nine-method matrix. ReACC, InferCom, and HCP use explicit `faithful_port` profiles backed by the pinned local retriever, UniXcoder, Tree-sitter, and ENRE assets. |

Both files select `scope_only`, preserve the canonical method order, pin local
model/tool checksums, use seed 42, and leave `runtime.max_cost_usd` at zero so a
launcher must provide the approved live limit.

### Five-task diagnostic pilots

| File | Protocol |
|---|---|
| [`pilot/python_5.yaml`](pilot/python_5.yaml) | Five fixed Python tasks, one worker, fail-fast, and native/adapted method fidelity. |
| [`pilot/java_5.yaml`](pilot/java_5.yaml) | Five fixed Java tasks, one worker, fail-fast, and native/adapted method fidelity. |

The task IDs, selection rule, cost gate, and commands are recorded in
[`pilot/README.md`](pilot/README.md). Pilot output is diagnostic evidence only;
it must not be merged with formal main results.

### No-API smoke entry points

| File | Protocol |
|---|---|
| [`smoke/python_smoke.yaml`](smoke/python_smoke.yaml) | Python one-task acceptance profile with deterministic providers and ENRE execution disabled. |
| [`smoke/java_smoke.yaml`](smoke/java_smoke.yaml) | Java one-task acceptance profile with deterministic providers and ENRE execution disabled. |

Smoke configs retain all nine method rows so wiring, prompt construction,
retrieval boundaries, evaluation, timing, and artifact publication are tested.
They are not effect estimates.

### Ablation sweep specifications

| File | Sweep |
|---|---|
| [`ablations/lambda_sweep.yaml`](ablations/lambda_sweep.yaml) | Runs or estimates HCP+ArchGen at `lambda=0.0..1.0` in increments of 0.1 while keeping the budget Auto. |
| [`ablations/fixed_k_sweep.yaml`](ablations/fixed_k_sweep.yaml) | Runs or estimates HCP+ArchGen at `K=0..5` and Auto while fixing `lambda=0.5`; reports ID-F1 and Fine Retrieval efficiency. |

The sweep command estimates by default. It executes variants only when
`--execute` is supplied.

## Fidelity and comparison invariants

- Zero-Shot, InFile-Only, and Random-All always use their locked native
  profiles.
- `adapted` is a deterministic/local diagnostic profile, never an upstream
  claim.
- Python formal external baselines use `upstream` only when all exact artifacts,
  model/backend identities, conversion manifests, and receipts validate.
- Java uses `faithful_port` where the published upstream implementation is
  Python-only.
- Each `+ArchGen` row must match its baseline in profile, fidelity, retrieval
  limits, context/chunk budgets, and method options. Only the ArchGen
  intervention boundary may differ.
- Formal configurations reject `--limit` and `--task-ids`; those selectors are
  reserved for native/adapted diagnostics.

## Validation and dry runs

Validate one smoke task without a provider request:

```bash
PYTHONPATH=src .venv/bin/python -m archgen --project-root . run \
  --config configs/smoke/python_smoke.yaml \
  --task-ids project_cc_python/1590 \
  --no-api --validate-only
```

Estimate a full run without contacting any provider:

```bash
PYTHONPATH=src .venv/bin/python -m archgen --project-root . run \
  --config configs/full/crosscodeeval_python.yaml \
  --dry-run --no-api --max-cost 0
```

Estimate the ablations:

```bash
PYTHONPATH=src .venv/bin/python -m archgen --project-root . sweep \
  --config configs/ablations/lambda_sweep.yaml --no-api
PYTHONPATH=src .venv/bin/python -m archgen --project-root . sweep \
  --config configs/ablations/fixed_k_sweep.yaml --no-api
```

A successful no-API validation proves schema, dataset, and local structural
readiness. It does not prove that paid credentials, formal upstream artifacts,
or an approved cost ceiling are available.

## Editing a configuration safely

1. Change the smallest appropriate fragment instead of duplicating a full
   configuration.
2. Never place a credential, workstation-specific absolute path, or mutable
   model alias in YAML.
3. If dataset bytes change, rebuild and review `dataset-lock.json`, then update
   both dataset `source_revision` values together.
4. If a model, tool, or upstream source changes, update its reviewed lock and
   tests; do not change only the displayed revision.
5. Run the config unit tests and a no-API validation before starting a dry run.
