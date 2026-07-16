# ArchGen five-stage services

This directory is the canonical, evaluator-free implementation boundary for the five paper stages.  New code should import these packages instead of reaching into `runner.py` private methods.

| Order | Package | Input | Output |
|---:|---|---|---|
| 1 | `step1_architecture_recovery` | safe paths, directed relations, masked skeletons | `ArchitectureRecoveryOutput` |
| 2 | `step2_module_indexing` | `ArchitectureRecoveryOutput` | `ModuleIndexOutput` |
| 3 | `step3_coarse_retrieval` | method-visible task, module index, safe intent/vector | `CandidateScope` |
| 4 | `step4_fine_retrieval` | method-visible task, task repository, optional scope | immutable evidence tuple |
| 5 | `step5_code_generation` | method-visible task, evidence, optional scope | prompt and `Prediction` |

The stable flow is:

```text
ArchitectureRecoveryOutput
  -> ModuleIndexOutput
  -> CandidateScope
  -> tuple[EvidenceFragment, ...]
  -> Prediction
```

`EvaluationLabel`, `groundtruth`, and `right_context` are intentionally absent from every stage contract. Evaluation remains an outer application concern.

The root modules such as `archgen.recovery`, `archgen.coarse`, and `archgen.pipeline` remain compatibility surfaces for existing scripts and tests. The unified runner owns transactions, timing, provider ledgers, resume, cost limits, and artifact commits; stage services own scientific transformations and must not duplicate those application concerns.
