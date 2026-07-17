# Runtime outputs

Every experiment creates a write-once directory named
`<timestamp>-<run-id>/`. Generated runs are ignored by Git because they may be
large, contain benchmark-derived prompt/evidence text, and record local
machine paths. Keep them for local audit; do not publish raw runs without a
dataset/source-license and privacy review.

Start with `run_manifest.json`. It records completion status, execution mode,
cost, language, configuration, and the nine method records. Method directories
then contain predictions, metrics, timing, failures, request ledgers, task
state, and an immutable `method_manifest.json`. Files are accompanied by
`.provenance.json` checksums.

Aggregated tables belong under `runs/reports/<report-name>/`. See
`docs/results_guide.md` for exact navigation, reporting commands, metric
interpretation, and public-sharing guidance.
