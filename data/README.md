# External CrossCodeEval data

This directory is the installation point for the external CrossCodeEval task
files and repository snapshots used by ArchGen. Dataset content is deliberately
excluded from Git and from the source replication archive. Only this guide,
the language configurations, and the content-addressed
[`dataset-lock.json`](../dataset-lock.json) are versioned.

Do not commit benchmark labels, repository snapshots, generated indexes, or
local paths. Obtain the dataset from its authorized distribution and preserve
the licenses and notices shipped with each repository snapshot.

## Required layout

Install the snapshot with exactly this project-relative structure:

```text
data/
├── README.md
├── completion_tasks/
│   ├── python/
│   │   └── line_completion.jsonl
│   └── java/
│       └── line_completion.jsonl
└── repositories/
    ├── <repository-id-1>/
    ├── <repository-id-2>/
    └── ...
```

The directory directly below `repositories/` must exactly match the
`metadata.repository` value in a task. Both languages share this root.
Repository names are treated as opaque dataset identifiers; do not rename or
normalize them.

The locked snapshot contains:

| Language | Tasks | Referenced repositories | Configuration |
|---|---:|---:|---|
| Python | 2,665 | 471 | [`configs/datasets/crosscodeeval_python.yaml`](../configs/datasets/crosscodeeval_python.yaml) |
| Java | 2,139 | 239 | [`configs/datasets/crosscodeeval_java.yaml`](../configs/datasets/crosscodeeval_java.yaml) |

All 710 referenced repository directories must be present for complete formal
validation. Extra unreferenced directories do not contribute to the lock, but
keeping unrelated material in this root makes audits harder and is discouraged.

## Task JSONL contract

Each non-empty line must be one UTF-8 JSON object. Duplicate JSONL task IDs,
unknown metadata fields, malformed types, or unsupported paths are rejected.

| Field | Type | Visibility and meaning |
|---|---|---|
| `prompt` | string | The benchmark query prefix. This becomes method-visible `CompletionTask.prefix`. |
| `cursor_prefix` | optional string | A complete prefix from file start to cursor. If supplied, it must end with `prompt`. It is used by InFile-Only without reading the target file. |
| `groundtruth` | string | Evaluator-only reference completion. It never crosses the method boundary. |
| `right_context` | string | Evaluator-only suffix/context. Retrieval, summaries, embeddings, and prompts cannot access it. |
| `metadata` | object | The strict metadata object described below. |

Allowed metadata keys are:

| Metadata key | Required by the loader | Method visibility |
|---|---|---|
| `task_id` | Yes; must be non-empty and unique | The stable task identifier is visible. |
| `repository` | Yes for execution | The repository identifier is visible. |
| `file` | Yes for execution | The target path is visible, but its full content is withheld. |
| `context_start_lineno` | Optional | Visible; when it is `0`, the loader can prove that `prompt` is already the complete safe cursor prefix. |
| `groundtruth_start_lineno` | Optional | Visible only as a cursor-location integer. |
| `right_context_start_lineno` | Optional | Evaluator-owned. |
| `groundtruth_end_lineno` | Optional | Loader-accepted evaluator metadata; not exposed to methods. |

The loader immediately splits every row into a method-visible
`CompletionTask` and an evaluator-owned `EvaluationLabel`. Code under
`archgen.methods`, all five stage services, retrievers, prompt builders, and
providers receive only the former. See
[`docs/experiment_protocol.md`](../docs/experiment_protocol.md) for the full
leakage boundary.

## Repository safety view

Every path that is a benchmark target anywhere in the selected dataset is an
opaque path-only node during shared architecture recovery. Its complete source,
ENRE relations, summary, and embedding are not loaded into shared artifacts.
For an individual task, the current target is exposed only through the safe
prefix overlay. Fine-grained caches exclude the current target before shard
lookup or parsing.

This means repository snapshots must remain byte-identical to the lock. Do not
edit a target file to insert the prompt, delete a suffix, or “prepare” a
repository for a task; masking is an execution-time responsibility.

## Installation checklist

1. Obtain the authorized CrossCodeEval task release and raw repository snapshots
   outside this repository. The
   [official CrossCodeEval repository](https://github.com/amazon-science/cceval)
   asks researchers who need raw data to contact its maintainers; do not treat a
   collaborator's local snapshot as a public redistribution source.
2. Create `data/completion_tasks/python/`,
   `data/completion_tasks/java/`, and `data/repositories/` as ordinary
   directories, not symlinks.
3. Place each language's line-completion JSONL at the exact path above.
4. Copy each referenced repository directory into the shared repository root
   without changing file bytes, relative paths, or symbolic-link targets.
5. Verify the complete snapshot before running any experiment.

The task files and repository root themselves cannot be symlinks. Ordinary
symbolic links inside a repository snapshot are preserved as link targets in
the content lock. Special filesystem entries are rejected.

## Verify the installed snapshot

After the managed environment is ready, run:

```bash
.venv/bin/python scripts/lock_dataset_snapshot.py --verify
```

Verification performs all of the following:

- parses every task with the strict loader;
- checks the exact expected task count for both languages;
- checks that every referenced repository exists;
- hashes each task JSONL file;
- hashes every regular file path and byte sequence in each referenced
  repository;
- includes internal symbolic-link paths and targets in the repository digest;
- compares the result with `dataset-lock.json` and the configured
  `source_revision` values.

The command is read-only but can take time because it intentionally rehashes
the full external snapshot. A valid summary reports `verified: true`, 2,665
Python tasks/471 repositories, and 2,139 Java tasks/239 repositories.

Environment bootstrap also runs complete no-API dataset validation:

```bash
scripts/bootstrap_environment.sh --verify-only
```

## Intentionally replacing the dataset

Use `--write` only after deliberately installing a different reviewed
snapshot:

```bash
.venv/bin/python scripts/lock_dataset_snapshot.py --write
```

This atomically replaces `dataset-lock.json`. It does not automatically update
the two YAML `source_revision` fields. Review the new lock, copy each canonical
revision into the matching dataset configuration, rerun `--verify`, run the
test suite, and commit the lock plus both configuration changes together.

Never lower `expected_tasks`, filter missing repositories, or relabel an
incomplete snapshot to make formal validation pass.

## What is and is not published

The source replication package includes this documentation, dataset
configurations, and byte-level lock metadata. It excludes:

- task JSONL contents and evaluator labels;
- all repository snapshots and their nested Git data;
- generated masks, ENRE reports, indexes, embeddings, prompts, and predictions;
- local absolute paths and credentials.

Raw runs can contain benchmark-derived prompts or evidence and remain ignored
under `runs/`. Publish only a separately reviewed, license-compatible result
bundle. The repository privacy check intentionally scans the tracked
publication surface rather than opening this ignored external dataset.

## Common failures

| Failure | Likely cause | Resolution |
|---|---|---|
| Task count mismatch | Wrong CrossCodeEval release or partial task file | Restore the exact locked JSONL; do not change `expected_tasks`. |
| Missing repository | A `metadata.repository` directory was not installed | Copy the exact snapshot under the matching identifier. |
| Task or tree SHA mismatch | A file was edited, normalized, or taken from another revision | Reinstall the locked bytes and rerun verification. |
| Dataset path traverses a symlink | `completion_tasks`, a task file, or `repositories` is linked elsewhere | Materialize ordinary directories and files inside `data/`. |
| InFile-Only prefix unavailable | The row has neither `cursor_prefix` nor `context_start_lineno: 0` | Use the official compatible task record; never reconstruct the prefix by reading the target file. |
