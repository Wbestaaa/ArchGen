# Repository structure

The repository contains one canonical implementation. Historical prototype directories are intentionally excluded from this standalone code repository.

```text
src/archgen/
  stages/
    step1_architecture_recovery/   Stage 1 service
    step2_module_indexing/         Stage 2 service
    step3_coarse_retrieval/        Stage 3 service
    step4_fine_retrieval/          Stage 4 service
    step5_code_generation/         Stage 5 service
    contracts.py                   evaluator-free hand-off types
    registry.py                    fixed stage order and metadata
  baselines/                       discoverable six-family/nine-method facade
  runner.py                        transactions and five-stage orchestration
  methods.py                       nine-method implementation registry
  models.py                        shared LLM/embedding providers and cost guards
  evaluation.py                    evaluator-only labels and official metrics
  artifacts.py, timing.py          immutable runs, resume and wall-clock spans

configs/
  full/                            main nine-method matrices
  baselines/                       six baseline profiles
  ablations/                       locked lambda and K sweeps
  smoke/                           deterministic Python/Java checks

scripts/
  run_archgen.py                   unified CLI launcher
  run_full_experiments.sh          guarded main experiment launcher
  run_smoke.sh, run_checks.sh      no-API smoke and acceptance gates
  stage_*.py, export_*.py,
  convert_*.py, build_*.py         formal artifact preparation tools

runs/                              immutable outputs from the new runner
data/, utils/                      ignored external datasets/tools/models
```

## Five-stage ownership

1. Architecture Recovery owns target-safe static/directory/semantic graph recovery and directed module dependency evidence.
2. Module Indexing owns stable module records, representative paths, summaries, vectors, and neighbors.
3. Coarse Retrieval owns intent/vector scoring and `CandidateScope` selection.
4. Fine Retrieval owns method-specific evidence retrieval for Random-All, ReACC, InferCom, and HCP.
5. Code Generation owns final prompt construction and generation; it does not evaluate predictions.

The application runner may call all five services in one transaction, but stage scientific logic belongs in `src/archgen/stages/`. Cross-stage provider setup remains shared because DeepSeek and embedding providers are used by several stages.

## Repository policy

- New experiments use `python -m archgen` or `scripts/run_archgen.py` with `configs/**`.
- No new code may import a private `runner.py` helper when a public stage or artifact service exists.
- Artifact schemas and run paths are independent of the Python package layout, so this refactor does not invalidate existing immutable runs.
- Datasets, model weights, ENRE installations and upstream baseline checkouts stay outside Git and are verified against lock manifests at runtime.
