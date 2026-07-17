# `archgen` package map

The package separates scientific logic from experiment orchestration.

| Module or directory | Responsibility |
|---|---|
| `stages/` | Public five-stage services and evaluator-free hand-off contracts. |
| `baselines/` | Discoverable baseline family façade and method naming. |
| `runner.py` | Transactional orchestration, validation, resume, timing, cost guards, and immutable commits. |
| `config.py` | Strict Pydantic configuration models and YAML composition. |
| `types.py` | Task-visible domain types, evaluation-only labels, scopes, modules, evidence, and predictions. |
| `task_view.py` | Shared path-only repository and prefix-only task overlays. |
| `recovery.py`, `indexing.py`, `coarse.py` | Core architecture recovery, module indexing, and coarse retrieval algorithms. |
| `fine_retrieval.py`, `methods.py` | ReACC, InferCom, HCP, Random-All, and method-level evidence construction. |
| `models.py` | DeepSeek, UniXcoder, optional embedding providers, retries, ledgers, and hard cost limits. |
| `evaluation.py` | Vendored CrossCodeEval-compatible metrics; the only layer allowed to receive labels. |
| `artifacts.py`, `timing.py`, `reporting.py` | Write-once provenance, nested wall-clock spans, formal admission, tables, and plots. |
| `dataset_lock.py`, `dependency_lock.py`, `git_provenance.py` | Content-addressed input, environment, and implementation identity. |
| `leakage.py` | Fail-closed statement/suffix/canary audits. |
| `*_input_pack.py`, `*_results.py`, `*_pipeline.py` | Strict external baseline preparation and conversion contracts. |
| `_vendor/` | Small vendored evaluator compatibility surface with upstream provenance. |

Use `python -m archgen --help` for the CLI. Internal modules are not separate
experiment entry points; scripts under `scripts/` provide the supported human
workflows.
