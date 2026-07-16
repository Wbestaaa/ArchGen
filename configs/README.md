# Experiment configuration map

- `datasets/`: Python and Java CrossCodeEval manifests.
- `baselines/`: Zero-Shot, InFile-Only, Random-All, ReACC, InferCom, and HCP profiles.
- `archgen/`: `scope_only`, `scope_intent`, and `full_archgen` intervention modes.
- `full/`: locked nine-method Python and Java main matrices.
- `pilot/`: paid five-task diagnostics using native/adapted fidelity only.
- `ablations/`: paper lambda (`0.0..1.0`) and K (`0..5 + Auto`) sweeps.
- `smoke/`: deterministic one-task Python and Java no-API acceptance runs.

Configuration composition is strict: unknown fields fail validation, and formal fidelity cannot silently fall back to a smoke/adapted profile.

`datasets/*.yaml:source_revision` is the language-specific content revision in
the tracked `dataset-lock.json`; it is not a manually chosen release label.
Formal preflight rehashes the task file and every referenced repository and
fails if either the lock or configured revision differs.

Main experiment dry-run:

```bash
PYTHONPATH=src .venv/bin/python -m archgen --project-root . run \
  --config configs/full/crosscodeeval_python.yaml --dry-run --no-api --max-cost 0
```

Ablation estimates:

```bash
PYTHONPATH=src .venv/bin/python -m archgen --project-root . sweep \
  --config configs/ablations/lambda_sweep.yaml --no-api
PYTHONPATH=src .venv/bin/python -m archgen --project-root . sweep \
  --config configs/ablations/fixed_k_sweep.yaml --no-api
```

The sweep command executes only when `--execute` is supplied.
