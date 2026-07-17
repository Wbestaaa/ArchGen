# Environment setup

ArchGen does not depend on remembering whichever package release is newest.
Python distributions are version-pinned in `requirements.lock`; third-party
source, ENRE, UniXcoder, the ReACC retriever, and the DeepSeek tokenizer are
bound to reviewed revisions and SHA-256 values in `third_party.lock.json`.

## Host requirements

The supported replication host is Linux x86-64 with:

- CPython 3.12;
- Git;
- a Java 17 or newer runtime;
- approximately 30 GiB of free disk space for the environment, models,
  datasets, and temporary artifacts.

ENRE uses a prebuilt JAR, so `javac` is not required. GPU acceleration is
optional; local embedding works on CPU but is slower. The Conda definition in
`environment.yml` installs OpenJDK 17 when a suitable host runtime is not
already available.

## Recommended bootstrap

From the repository root:

```bash
scripts/bootstrap_environment.sh
```

If a private dotenv file already contains the DeepSeek credential, import only
that one key without evaluating the source file as shell code:

```bash
scripts/bootstrap_environment.sh \
  --import-deepseek-env <path-to-existing-env>
```

The bootstrap performs these operations in order:

1. Uses only the Python standard library to validate lock shape, declared file
   hashes, and target-platform compatibility before invoking pip or a build
   backend.
2. Creates or strictly validates an isolated CPython 3.12 `.venv`; it rejects
   system-site packages, symlinked environments, fake environments, and
   unknown nonempty destinations.
3. Installs `pip==24.3.1`, every exact version in `requirements.lock`, and an
   editable no-dependency ArchGen package. A repeated bootstrap skips pip when
   the installed environment is already exact.
4. Installs or verifies clean pinned checkouts of ReACC, InferCom, HCP-Coder,
   ENRE-Python, and ENRE-Java.
5. Installs or verifies the official ENRE-Java 2.0.1 release JAR.
6. Downloads or verifies the pinned UniXcoder checkpoint, ReACC retriever, and
   DeepSeek tokenizer snapshot.
7. Verifies parser behavior, Java 17+ class loading, Git archive checksums,
   model weights and trees, and tokenizer resolved-tree SHA-256.
8. Runs no-API validation against the installed Python and Java datasets.

Bootstrap never invokes a paid inference API. Download subprocesses do not
inherit provider credentials. Exact existing resources are reused; a
nonempty directory with a different revision or checksum is rejected rather
than overwritten.

PyPI is the default package index. An audited mirror can be selected with
`ARCHGEN_PIP_INDEX_URL`; changing the download location does not change the
locked package versions.

## Manual pinned installation

The minimal Python-only sequence is:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install 'pip==24.3.1'
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/python -m pip check
.venv/bin/python scripts/verify_dependency_lock.py --project-root .
```

This does not install the external data, models, ENRE, or upstream baseline
checkouts; use the bootstrap or follow `data/README.md` and `utils/README.md`.

For development, `pip install -e '.[models,evaluation,dev]'` is convenient but
uses compatible version ranges from `pyproject.toml`. It is not a replacement
for the exact replication lock.

## Credentials

The repository-root `.env` may contain exactly one assignment:

```dotenv
DEEPSEEK_API_KEY=replace-with-a-rotated-key
```

Protect it with `chmod 600 .env`. The file is ignored by Git. The safe executor
`scripts/exec_with_deepseek_env.py` parses the literal assignment, rejects all
other keys or syntax, and passes the value to an argv-only child process. It
does not print, hash, or persist the credential.

Python HCP upstream uses a separate service and credential:

```bash
export HCP_EMBEDDING_API_KEY='<separately-approved-key>'
```

Do not place this key in the DeepSeek dotenv file. Rotate any credential that
has ever appeared in source, terminal history, a remote URL, or an uploaded
artifact; deleting a local string does not revoke it at the provider.

## Offline verification

After bootstrap, force a read-only offline verification:

```bash
scripts/bootstrap_environment.sh --verify-only
```

This sets Hugging Face, Transformers, and Git lazy-fetch offline controls. It
does not install packages, access the network, or rewrite project/model caches.

Then run the acceptance suite:

```bash
scripts/run_checks.sh
```

## Why locks and verification both exist

A lock answers *which identity is required*. Verification answers *whether the
bytes currently on disk have that identity*. A Git tag, model name, or package
version alone cannot prove that a weight, JAR, tokenizer, or source tree has
not drifted.

`requirements.lock` fixes distribution versions but currently does not pin the
download hash of every wheel. It provides exact-version reproduction, not
wheel-byte reproduction. Model trees, ENRE releases, tokenizer snapshots, and
third-party archives have separate content hashes.

`src/archgen_experiments.egg-info/` is generated by editable installation. It
is not source or an experiment stage, is ignored by Git, and can be removed
with `scripts/clean_workspace.sh --apply`; the next editable install recreates
it. Python `__pycache__`, pytest, Ruff, and mypy caches are similarly
recreatable. See the cleanup section in the root README before deleting them.

## Dataset verification

`dataset-lock.json` binds the task JSONL and every referenced repository tree
by content. Verify the installed snapshot independently:

```bash
.venv/bin/python scripts/lock_dataset_snapshot.py --verify
```

Do not delete or rewrite files inside `data/repositories/` merely because they
look generated: the canonical dataset tree includes every locked path and
byte, including any cache file distributed in the snapshot.

## Inputs bootstrap cannot invent

The following require an explicit owner decision or externally generated
evidence. Bootstrap fails closed rather than substituting placeholders:

- confirmation that previously exposed credentials were rotated;
- the separate HCP embedding credential and current reviewed price;
- formal Python ReACC/InferCom strict-JSON artifacts, producer receipts, and
  artifact-lock manifests from isolated environments;
- a verifiable revision/checksum and environment proof for the InferCom
  authors' private summary checkpoint (the adapted local producer is not an
  upstream substitute);
- approved paid staging and SHA-256 identities for ArchGen scope replay and
  InferCom drafts;
- a positive, reviewed cost ceiling for each real provider run.

The required formal baseline order is documented in
`docs/official_baselines.md`.
