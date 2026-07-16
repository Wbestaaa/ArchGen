# External datasets

Datasets and repository snapshots are intentionally not committed. Install the CrossCodeEval task files and repositories under the paths declared by `configs/datasets/*.yaml`.

Formal validation checks the declared task counts, dataset revision and repository availability. Do not lower the expected counts or filter missing repositories to make an incomplete dataset appear complete.

The tracked `dataset-lock.json` identifies the external snapshot by content. It
contains the task-file SHA-256 and a canonical tree SHA-256 for every repository
referenced by each language. Recheck an installed snapshot with:

```bash
.venv/bin/python scripts/lock_dataset_snapshot.py --verify
```

Use `--write` only after intentionally replacing the dataset, then review and
commit the resulting lock and both `configs/datasets/*.yaml` revisions together.
