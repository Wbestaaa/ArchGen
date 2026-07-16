# Script entry points

## Main experiments

- `run_archgen.py`: Python launcher for the unified `archgen` CLI.
- `run_full_experiments.sh`: guarded formal launcher; do not run until external prerequisites are approved.
- `generate_reports.sh`: immutable-run report generation.

## Validation

- `run_checks.sh`: complete 11-gate acceptance suite.
- `run_smoke.sh`: Python and Java nine-method no-API smoke.
- `verify_dependency_lock.py`, `check_runtime_dependencies.py`, `scan_secrets.py`: reproducibility and security checks.

## Formal baseline preparation

- `stage_archgen_scopes.py`, `stage_infercom_drafts.py`: separately authorized preparation stages.
- `export_*`, `run_upstream_producer.py`, `convert_*`: strict JSON producer/conversion chain.
- `build_baseline_artifact_lock.py`, `build_upstream_receipt_lock.py`: immutable coverage locks.

Scientific stage services themselves live under `src/archgen/stages/`. Keeping provider ledgers, cost guards, resume, and artifact publication in the unified runner avoids five scripts silently implementing five different safety policies.
