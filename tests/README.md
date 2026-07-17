# Test suite

The test suite is divided by the guarantee being checked.

| Directory | Guarantee |
|---|---|
| `unit/` | Algorithms, configuration, locks, cost guards, metrics, stable ordering, and artifact invariants. |
| `integration/` | End-to-end miniature Python/Java repositories through all five stages and nine methods. |
| `regression/` | Official evaluator parity, deterministic seeds, resume behavior, and schema compatibility. |
| `leakage/` | Ground-truth, suffix, right-context, and canary content never cross the method/provider boundary. |
| `fixtures/` | Synthetic repositories, ENRE output, task files, and sealed test artifacts only. |

Run the complete acceptance sequence with `scripts/run_checks.sh`. For a fast
local loop, run `PYTHONPATH=src:. .venv/bin/pytest -q tests/unit`. Tests must
never use a live provider credential; paid calls are permitted only through
explicitly guarded experiment/staging launchers.
