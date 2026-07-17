# External tools and model checkpoints

`utils/` is the local installation root for third-party source trees, model
checkpoints, and executable analysis artifacts. Its contents are excluded from
Git; only this installation guide is part of the ArchGen source package.

Every formal run verifies these resources against the exact revisions,
archives, files, and SHA-256 values in `third_party.lock.json`. Never replace a
pinned asset with a similarly named release or a locally rebuilt binary.

## Directory map

| Path | Pinned source | Purpose |
|---|---|---|
| `ReACC-official/` | `microsoft/ReACC@5d998ff…` | Official ReACC algorithm source used by isolated preparation. |
| `InferCom-official/` | `ZJU-CTAG/InferCom@423e8c6…` | Sanitized official InferCom source and provenance evidence. |
| `HCP-Coder/` | `Hambaobao/HCP-Coder@b267a7c…` | Official HCP algorithm source. |
| `ENRE-py/` | `xjtu-enre/ENRE-py@684ceb2…` | Python static relation extractor. |
| `ENRE-java/` | `xjtu-enre/ENRE-java@2.0.1` | Java source checkout and official release JAR. |
| `unixcoder/` | `microsoft/unixcoder-base@02583b5…` | Local ArchGen and InferCom embedding checkpoint. |
| `ReAcc/reacc-py-retriever/` | `microsoft/reacc-py-retriever@de6f2dd…` | Dense ReACC retriever checkpoint used by the Java faithful port. |

Linux paths are case-sensitive. `ReACC-official/` is algorithm source;
`ReAcc/reacc-py-retriever/` is a model checkpoint. They are intentionally
different directories and must not be merged.

## Preferred installation

Install and verify all pinned resources with:

```bash
scripts/bootstrap_environment.sh
```

The bootstrap is idempotent for exact resources and rejects nonempty mismatched
destinations. Use `scripts/bootstrap_environment.sh --verify-only` for an
offline read-only audit.

## Manual source checkout

The commands below illustrate the reviewed identities. The bootstrap also
checks archive hashes and clean-tree rules that a plain `git checkout` does
not prove.

```bash
git clone https://github.com/microsoft/ReACC.git utils/ReACC-official
git -C utils/ReACC-official checkout --detach 5d998ffdf5599cbd1ed36bf56adeadb573eb8c78

git clone https://github.com/ZJU-CTAG/InferCom.git utils/InferCom-official
git -C utils/InferCom-official checkout --detach 423e8c63ce16ca7122f27bc8a03659b4ccfa268d

git clone https://github.com/Hambaobao/HCP-Coder.git utils/HCP-Coder
git -C utils/HCP-Coder checkout --detach b267a7cd5d50ac562a395647457f55ca00f3e1b9

git clone https://github.com/xjtu-enre/ENRE-py.git utils/ENRE-py
git -C utils/ENRE-py checkout --detach 684ceb2233d96c98949991438183dcf5405fb627

git clone --filter=blob:none --sparse https://github.com/xjtu-enre/ENRE-java.git utils/ENRE-java
git -C utils/ENRE-java checkout --detach 059b20d41c17b5e447f0b0273394d5cddf94a97f
git -C utils/ENRE-java sparse-checkout set --skip-checks docs enre-java-test scripts src
curl -fL https://github.com/xjtu-enre/ENRE-java/releases/download/2.0.1/enre_java_2.0.1.jar \
  -o utils/ENRE-java/enre_java.jar
```

Formal Java execution uses the official 2.0.1 release JAR. A local Maven build
is not byte-equivalent: JDK versions, dependency resolution, build plugins,
and ZIP timestamps can all change the artifact.

## Manual Hugging Face model installation

Install the locked Python environment before downloading checkpoints:

```bash
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install -e . --no-deps
```

Download into the Hugging Face cache, then dereference only the reviewed file
allowlist into a clean regular-file tree. Do not use a cache snapshot or its
symlinks directly as the formal checkpoint directory.

```python
from pathlib import Path
from shutil import copy2

from huggingface_hub import snapshot_download

specs = (
    (
        "microsoft/unixcoder-base",
        "02583b53b9290e674a43b6b74e89f98a71b2d22a",
        Path("utils/unixcoder"),
        ("config.json", "merges.txt", "pytorch_model.bin", "tokenizer_config.json", "vocab.json"),
    ),
    (
        "microsoft/reacc-py-retriever",
        "de6f2dd28daea74432154cb14d78859e4bda6198",
        Path("utils/ReAcc/reacc-py-retriever"),
        (
            ".gitattributes",
            "README.md",
            "added_tokens.json",
            "config.json",
            "merges.txt",
            "pytorch_model.bin",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "vocab.json",
        ),
    ),
)

for model_id, revision, destination, files in specs:
    if destination.exists() and any(destination.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty {destination}")
    snapshot = Path(snapshot_download(repo_id=model_id, revision=revision, allow_patterns=list(files)))
    destination.mkdir(parents=True, exist_ok=True)
    for relative in files:
        copy2(snapshot / relative, destination / relative, follow_symlinks=True)
```

## Independent verification

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from archgen.artifacts import is_regular_tree, sha256_file, sha256_tree

checks = (
    (
        Path("utils/unixcoder"),
        "6732b60037b086557e4c731c3748c99b4fec735d9ffe3c4c70061fd142e6b9d9",
        "3ac15e4d2a1f67fbf649b3b91f2d256c45b663c79add792b69f7c889cea8c8a8",
    ),
    (
        Path("utils/ReAcc/reacc-py-retriever"),
        "6c72a096067987d4d092b8ac0f3156b4a38974a446e3225d09f01a7a4ad1dbdd",
        "94778f2404f27174dcc9bc930ea1b40565cc61721792b68984176f778aa9b476",
    ),
)
for root, expected_weight, expected_tree in checks:
    assert is_regular_tree(root)
    assert sha256_file(root / "pytorch_model.bin") == expected_weight
    assert sha256_tree(root) == expected_tree
assert sha256_tree(Path("utils/ENRE-py")) == "df459e7f1c15bdd89811ee76c2d72154a7b846d3b90e0a0848acdbdcbb2c923f"
assert sha256_file(Path("utils/ENRE-java/enre_java.jar")) == "a2aab980dd58156902eb7d958feeb122a555b0a48490f6bc5a942f168b59b26d"
print("external assets verified")
PY
```

`scripts/fetch_external_assets.py` and the bootstrap implement additional
checkout cleanliness, archive, whitelist, and platform checks. Manual hash
commands are useful for diagnosis but do not replace the complete verifier.

## Storage and cleanup policy

These external resources are large but required locally. They are not part of
the Git replication archive. Do not delete nested `.git` metadata: current
source verification uses it to prove the checked-out revision and archive.

`scripts/clean_workspace.sh --apply` may remove Python bytecode caches under
`utils/` because ArchGen's reviewed source-tree hash excludes those generated
cache directories. It never removes the source trees, JARs, checkpoints, or
nested Git metadata.

Never place `.env`, API keys, provider logs containing headers, or other
credentials in this directory or in a model cache.
