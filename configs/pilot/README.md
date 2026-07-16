# Five-task API pilots

These configurations run the complete five-stage pipeline and the locked
nine-method matrix on five tasks per language. They are diagnostic pilots,
not formal paper experiments: ReACC, InferCom, and HCP use the local
`adapted` profile.

Each subset comes from one small repository and covers five distinct target
files. Selection minimizes ordinary source files visible through the safe
repository view, then uses stable path/task-ID ordering; it never reads labels
or scores. The launcher passes IDs explicitly so later file reordering cannot
silently change the sample:

- Python (`crowdgames-sturgeon-pub-a235e6d`):
  `project_cc_python/7530`, `project_cc_python/7547`,
  `project_cc_python/7510`, `project_cc_python/7561`,
  `project_cc_python/7603`
- Java (`OrangoMango-Chess-c4bd8f5`): `project_cc_java/4292`,
  `project_cc_java/4285`, `project_cc_java/4324`,
  `project_cc_java/4278`, `project_cc_java/4276`

Estimate without any provider request:

```bash
scripts/run_pilot_experiments.sh python --dry-run
scripts/run_pilot_experiments.sh java --dry-run
```

A paid run requires both an explicit confirmation and a positive per-language
hard limit:

```bash
CONFIRM_PILOT_EXPERIMENT=YES MAX_COST_USD=0.40 \
  scripts/run_pilot_experiments.sh python
CONFIRM_PILOT_EXPERIMENT=YES MAX_COST_USD=0.40 \
  scripts/run_pilot_experiments.sh java
```

The hard limits above are examples based on the current conservative dry-run;
re-run the estimator and approve the current amount before executing.
