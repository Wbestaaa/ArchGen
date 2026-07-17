# Documentation map

The documentation is organized by the decision a replicator needs to make.

| Document | Purpose |
|---|---|
| `environment_setup.md` | Install and verify the exact Python, Java, model, tokenizer, and third-party environment. |
| `experiment_protocol.md` | Scientific protocol, leakage boundary, five stages, methods, timing, and ablations. |
| `official_baselines.md` | Prepare and validate formal ReACC, InferCom, and HCP evidence without unsafe pickle interchange. |
| `reproducibility_checklist.md` | Pre-run, run-time, and publication acceptance checklist. |
| `results_guide.md` | Locate, validate, read, report, and safely share experiment outputs. |
| `run_artifact_schema.md` | Immutable run/report structure and formal reporting admission rules. |
| `repository_structure.md` | Source ownership and directory responsibilities. |
| `paper_code_traceability.md` | Map paper claims, equations, stages, and metrics to code and tests. |
| `baseline_implementation_notes.md` | Fidelity-specific implementation details and declared deviations. |
| `implementation_gap_analysis.md` | Historical gap analysis and resolved/open implementation risks. |

Start with the root `README.md`, then follow `environment_setup.md`,
`experiment_protocol.md`, and `results_guide.md` in that order. Formal Python
baseline preparation additionally requires `official_baselines.md`.
