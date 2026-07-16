# 外部工具与模型

`utils/` 只存放第三方源码、模型和可执行制品；这些大文件由 `.gitignore` 排除，不进入 ArchGen 主仓库。所有正式实验都必须使用 [third_party.lock.json](../third_party.lock.json) 中的固定提交、模型 revision 和 SHA-256。

## 目录含义

| 路径 | 来源 | 用途 |
|---|---|---|
| `ReACC-official/` | `microsoft/ReACC@5d998ff…` | ReACC 官方算法源码 |
| `InferCom-official/` | `ZJU-CTAG/InferCom@423e8c6…` | InferCom 官方算法源码 |
| `HCP-Coder/` | `Hambaobao/HCP-Coder@b267a7c…` | HCP 官方算法源码 |
| `ENRE-py/` | `xjtu-enre/ENRE-py@684ceb2…` | Python 静态关系提取器 |
| `ENRE-java/` | `xjtu-enre/ENRE-java@2.0.1` | Java ENRE 源码和固定 release JAR |
| `unixcoder/` | `microsoft/unixcoder-base@02583b5…` | ArchGen/InferCom 本地嵌入模型 |
| `ReAcc/reacc-py-retriever/` | `microsoft/reacc-py-retriever@de6f2dd…` | ReACC dense retriever checkpoint |

注意 Linux 路径大小写：`ReACC-official/` 是算法源码，`ReAcc/reacc-py-retriever/` 是模型，二者不能合并。

## 获取固定源码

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

Java 正式运行使用官方 `2.0.1` release JAR；不要用一次本地 Maven 构建替代它，因为本地 JDK、依赖解析和 ZIP 时间戳可能产生不同字节。

## 获取固定 Hugging Face 模型

正式环境先安装锁定依赖和当前项目：

```bash
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install -e . --no-deps
```

用 `snapshot_download` 下载到 Hugging Face cache，再将白名单文件解引用复制到干净目录。不要直接把 HF cache 或其 symlink 当成正式 checkpoint tree。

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

## 验证

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from archgen.artifacts import is_regular_tree, sha256_file, sha256_tree

checks = (
    (Path("utils/unixcoder"), "6732b60037b086557e4c731c3748c99b4fec735d9ffe3c4c70061fd142e6b9d9", "3ac15e4d2a1f67fbf649b3b91f2d256c45b663c79add792b69f7c889cea8c8a8"),
    (Path("utils/ReAcc/reacc-py-retriever"), "6c72a096067987d4d092b8ac0f3156b4a38974a446e3225d09f01a7a4ad1dbdd", "94778f2404f27174dcc9bc930ea1b40565cc61721792b68984176f778aa9b476"),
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

不要在这些目录或任何模型 cache 中存放 API key。
