# Script entry points

## Main experiments

- `bootstrap_environment.sh`: one-command exact environment, external asset and tokenizer setup; skips an already exact pip environment and supports offline `--verify-only`.
- `import_deepseek_env.py`: safely migrates only `DEEPSEEK_API_KEY` into a private one-key `.env`.
- `fetch_external_assets.py`, `fetch_pinned_tokenizer.py`: install/verify lock-pinned Git, ENRE and Hugging Face assets.
- `preflight_dependency_lock.py`: standard-library-only lock/target/hash check that runs before pip.
- `check_java_runtime.py`: verifies Java 17+ and loads the pinned ENRE JAR without starting an analysis.
- `run_archgen.py`: Python launcher for the unified `archgen` CLI.
- `run_full_experiments.sh`: guarded formal launcher; do not run until external prerequisites are approved.
- `generate_reports.sh`: immutable-run report generation.

## Validation

- `run_checks.sh`: complete 11-gate acceptance suite.
- `run_smoke.sh`: Python and Java nine-method no-API smoke.
- `verify_dependency_lock.py`, `check_runtime_dependencies.py`, `check_java_runtime.py`, `scan_secrets.py`: reproducibility and security checks.
- `lock_dataset_snapshot.py`: builds or verifies `dataset-lock.json` and the two content-addressed dataset revisions.

## Formal baseline preparation

- `stage_archgen_scopes.py`, `stage_infercom_drafts.py`: separately authorized preparation stages.
- `export_*`, `run_upstream_producer.py`, `convert_*`: strict JSON producer/conversion chain.
- `reacc_upstream_producer_adapter.py`: real strict-JSON ReACC producer that does not accept pickle interchange, for an externally built/reviewed GPU FAISS + BEIR/Elasticsearch environment; its trusted checksum-pinned `pytorch_model.bin` remains a pickle-capable Torch model format, not a safetensors claim. The shipped `environments/reacc-producer/environment-lock.template.json` is intentionally unreviewed and always rejected.
- `python -m archgen.infercom_summary_producer`: offline, pickle-free InferCom summary adapter and sealed fixture/adapted-local-model identity builder; it cannot establish upstream fidelity without the authors' checkpoint proof.
- `build_baseline_artifact_lock.py`, `build_upstream_receipt_lock.py`: immutable coverage locks.

The complete ReACC bridge argv (including the reviewed environment lock, local
checkpoint, parser library, and every child identity argument) is in
`docs/official_baselines.md`; the independent environment audit procedure is in
`environments/reacc-producer/README.md`. Do not replace that adapter command
with an entry point that exchanges pickle artifacts.

Scientific stage services themselves live under `src/archgen/stages/`. Keeping provider ledgers, cost guards, resume, and artifact publication in the unified runner avoids five scripts silently implementing five different safety policies.
