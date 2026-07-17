# Python source tree

`src/` uses the standard Python package layout. The installable project is
`archgen-experiments`; its only source package is `archgen`.

- `archgen/` contains the experiment implementation, CLI, evaluator adapters,
  immutable artifact logic, provider clients, timing, and five-stage services.
- `archgen_experiments.egg-info/` may appear after an editable installation.
  It is generated package metadata, is ignored by Git, and can be safely
  removed with `scripts/clean_workspace.sh --apply`. The next
  `pip install -e .` recreates it.

Scientific stage logic should live in `archgen/stages/`; cross-stage
transactions, resume, cost accounting, and final artifact publication belong
to `archgen/runner.py`.
