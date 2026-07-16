# Experiment configuration map

- `datasets/`: Python and Java CrossCodeEval manifests.
- `baselines/`: Zero-Shot, InFile-Only, Random-All, ReACC, InferCom, and HCP profiles.
- `archgen/`: `scope_only`, `scope_intent`, and `full_archgen` intervention modes.
- `full/`: locked nine-method Python and Java main matrices.
- `ablations/`: paper lambda (`0.0..1.0`) and K (`0..5 + Auto`) sweeps.
- `smoke/`: deterministic one-task Python and Java no-API acceptance runs.

Configuration composition is strict: unknown fields fail validation, and formal fidelity cannot silently fall back to a smoke/adapted profile.

Main experiment dry-run:

```bash
PYTHONPATH=src .venv/bin/python -m archgen --project-root . run \
  --config configs/full/crosscodeeval_python.yaml --dry-run --no-api --max-cost 25
```

Ablation estimates:

```bash
PYTHONPATH=src .venv/bin/python -m archgen --project-root . sweep \
  --config configs/ablations/lambda_sweep.yaml --no-api
PYTHONPATH=src .venv/bin/python -m archgen --project-root . sweep \
  --config configs/ablations/fixed_k_sweep.yaml --no-api
```

The sweep command executes only when `--execute` is supplied.
