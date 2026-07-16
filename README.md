# ArchGen 论文实验系统

本仓库提供 ArchGen 的模块化、泄漏安全实验实现：五阶段流水线、九种方法、三种 ArchGen 干预模式、CrossCodeEval 兼容评测、嵌套 wall-clock 计时、成本硬限制、断点恢复和可追溯报告统一由 `src/archgen/` 驱动。五个阶段的推荐入口集中在 `src/archgen/stages/step1_*` 至 `step5_*`；`runner.py` 只负责跨阶段事务、计时、resume、成本与 artifact commit。

五阶段、九方法的统一入口与 lint、type-check、unit、integration、regression、leakage、secret scan、两个 `--no-api` smoke 门禁已实现。迁移前源码快照在 2026-07-16 通过全部 11 项门禁；本独立代码仓库不附带 CrossCodeEval 数据、模型权重或第三方工作树，因此固定数据集 smoke 需要先按 `data/README.md` 和 `utils/README.md` 安装外部资源。尚未运行全量 Python/Java 实验，也未发起付费 API 请求。不得据论文表格或历史结果伪造新结果。

## 系统边界

新实现按以下五个阶段组织：

1. Architecture Recovery：将目录结构、原始有向 ENRE 关系和文件语义融合为稀疏文件图，以 CNM greedy modularity 恢复模块，并从原始有向关系聚合模块依赖。
2. Module Index：生成稳定 module ID、成员/代表路径、安全文件职责、入/出邻居、模块摘要与向量，并保留原始证据和 provenance。
3. Coarse Retrieval：在模块层混合语义与结构分数，支持 Auto/K 预算、稳定排序，以及 `scope_only`、`scope_intent`、`full_archgen` 三种模式。
4. Fine Retrieval：在任务可见仓库和 `CandidateScope` 内运行 Random-All、ReACC、InferCom 或 HCP；每个 method/repository 分别共享非当前 300-token chunk shard 与 `(language,path)` function-record shard，当前目标在任何 cache lookup/解析前排除。只有带进程内 dense embedder 的 profile 批量预热向量；Python ReACC upstream 重放任务/候选 scope 隔离的 v2 sparse/FAISS 精确返回集合，InferCom upstream 用 sealed draft 准备 FSR summary，并在正式运行中 `live_verify`。ReACC+ArchGen 还采用两阶段 scope 协议：先独立封存 exact `CandidateScope`，正式运行再真实生成 intent/scope 并逐字段验证，不用 replay 延迟冒充在线时间。
5. Code Generation：使用同一生成接口构造最终 prompt 并输出补全。评测不属于生成阶段；只有外层 evaluator 能访问 `EvaluationLabel` 并计算固定 CrossCodeEval EM、ES、ID-F1。

主实验方法顺序固定为：

1. Zero-Shot（`zero_shot`）
2. InFile-Only（`infile_only`）
3. Random-All（`random_all`）
4. ReACC（`reacc`）
5. InferCom（`infercom`）
6. HCP（`hcp`）
7. ReACC + ArchGen（`reacc_archgen`）
8. InferCom + ArchGen（`infercom_archgen`）
9. HCP + ArchGen（`hcp_archgen`）

`+ArchGen` 与对应 baseline 共用相同细检索器、prompt 预算和生成参数，差异只发生在配置声明的 ArchGen 干预边界。Python 的上游 profile 与 Java 的 `faithful_port` 会在 manifest 中保留 fidelity 标签；adapted smoke 结果不能冒充上游复现结果。

## 泄漏安全协议

加载器将数据拆成方法可见的 `CompletionTask` 和仅评测器可见的 `EvaluationLabel`。`groundtruth`、`right_context`、suffix 及其派生内容不得进入方法、检索器、摘要器、嵌入器或 provider prompt。

- 共享仓库视图把所有 benchmark 目标路径当作 path-only 不透明节点，不读取其完整内容、ENRE 细节、摘要或向量。
- 每个任务建立 prefix-only overlay；当前文件只暴露光标前内容。`CompletionTask.prefix` 是 benchmark 原始 query prefix，`cursor_prefix` 是从文件开头到光标的完整安全前缀，两者是独立能力。
- Zero-Shot 只使用原始 `prefix`；InFile-Only 必须获得显式 `cursor_prefix`，或由方法可见的 `context_start_lineno=0` 证明原始 prefix 已从第一行开始。证明缺失时验证 fail closed，不读目标文件来补齐上文。
- 共享 Architecture Recovery/Module Index 只为非 benchmark-target 文件生成完整内容产物；细粒度分片缓存则按任务安全视图在加载前排除当前任务目标。某个 benchmark target 在另一任务中是非当前文件时，可以进入该 method/repository 的细粒度分片缓存；当前任务的 prefix-only overlay 永不入缓存。resume 要求原 resolved config，请求 ledger 以载荷、模型、解码配置和安全 metadata 指纹命中。
- canary/statement/suffix 审计 fail closed。发现泄漏时任务失败，不以清洗后的结果继续运行。
- provider 只能接收 `CandidateScope` 和 `TaskVisibleRepository`，评测标签不会穿过该边界。

完整协议见 [experiment_protocol.md](docs/experiment_protocol.md) 和 [reproducibility_checklist.md](docs/reproducibility_checklist.md)。

## 目录

```text
src/archgen/stages/          推荐入口：五个有序阶段与 evaluator-free 契约
src/archgen/baselines/       六类 baseline 与九方法的清晰公共入口
src/archgen/                 统一 runner、provider、artifact 与评测
configs/datasets/            Python / Java 数据定义
configs/baselines/           六种 baseline 配置片段
configs/archgen/             三种 ArchGen 模式
configs/ablations/           lambda 与固定 K sweep
configs/smoke/               两个单任务、无 API smoke
configs/full/                正式 Python / Java 九方法配置
tests/                       unit / integration / regression / leakage
scripts/                     检查、smoke、正式运行和报告入口
vendor/cceval/               固定提交的官方评测源码、许可证与 provenance
runs/                        新系统的不可覆盖 run（运行时创建且不入 Git）
data/、utils/                外部数据、工具和模型的安装位置（不入 Git）
third_party.lock.json        第三方源码 commit 与校验信息
```

完整所有权见 [repository_structure.md](docs/repository_structure.md)。查看机器可读的五阶段顺序和输入/输出契约：

```bash
PYTHONPATH=src .venv/bin/python -m archgen stages --json
```

正式 `official_cceval` profile 直接调用固定提交的 vendored 评测语义：Python
statement post-processing 必须使用可工作的 Tree-sitter grammar，ES 必须使用
FuzzyWuzzy。依赖缺失或 ABI 不兼容会终止评测，不会改用词法或
`SequenceMatcher` fallback；历史算法只能显式选择 `legacy_v0`。逐样本回归会把
wrapper 与 `vendor/cceval/upstream/` 中未经改写的官方源码进行对照。

本仓库只包含重构后的论文主实现，不包含旧 `src/step*`、`baseline/code` 或历史结果。正式论文 artifact 只能追溯到本仓库生成的 `runs/**/run_manifest.json`。

## 安装

一键复现目标为 Linux x86-64，需要基础命令 CPython 3.12、Git 和 Java Runtime 17+；ENRE 只执行锁定 JAR，不需要 `javac`。GPU 可选；本地嵌入在 CPU 上也可运行，但较慢。Conda 路径会安装 OpenJDK 17；本机一键脚本会验证已有 Java runtime 能实际加载 ENRE JAR。

推荐一键配置（包含锁定依赖、第三方源码、ENRE、模型、tokenizer，并可从旧仓库只迁移 DeepSeek key）：

```bash
scripts/bootstrap_environment.sh \
  --import-deepseek-env /home/wjw/postgraduate/gen-arch/Code/OurMethod2/.env
```

依赖已经精确匹配时，重复执行会跳过 pip。完全断网复核使用 `scripts/bootstrap_environment.sh --verify-only`；它不下载或改写项目/模型缓存。完整说明见 [环境配置文档](docs/environment_setup.md)。该脚本不调用任何付费模型 API。

正式复现使用锁定依赖，而不是让 pip 重新选择最新版：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install 'pip==24.3.1'
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/python -m pip check
.venv/bin/python scripts/verify_dependency_lock.py --project-root .
```

`pip install -e '.[models,evaluation,dev]'` 适合开发，但它遵循 `pyproject.toml` 的兼容版本范围，不保证与论文复现锁完全相同。

或使用 Conda：

```bash
conda env create -f environment.yml
conda activate archgen
```

本地资源必须与 [third_party.lock.json](third_party.lock.json) 一致。新 run 在根目录的 `models.json` 中记录模型/工具配置及实测校验和，并从 `run_manifest.json` 链接该文件。正式验证同时锁单个关键权重与完整目录树，防止只核对一个文件却遗漏 tokenizer/config 或旁路文件：

- `utils/unixcoder/`：`microsoft/unixcoder-base@02583b53…`；CLS pooling、512 tokens、L2 normalization、float32；同时锁 `pytorch_model.bin` 与完整 regular-tree。
- `utils/ReAcc/reacc-py-retriever/`：`microsoft/reacc-py-retriever@de6f2dd2…`；Java faithful-port 使用该 checkpoint，同时锁权重和完整 regular-tree。Python upstream 的 dense model/backend identity 由逐任务外部制品另行锁定。
- `utils/ENRE-py/`：`xjtu-enre/ENRE-py@684ceb22…` 的 regular source-tree；`utils/ENRE-java/enre_java.jar`：`xjtu-enre/ENRE-java` release `2.0.1` 的普通 JAR 文件。
- DeepSeek tokenizer：`deepseek-ai/DeepSeek-V4-Pro`，revision `b5968e9190ef611bbf34a7229255be88a0e937c1`；正式 API 运行要求固定 revision 在本地可用，并校验受控 Hugging Face snapshot 的 resolved-tree SHA-256，不能退化为近似预算。该算法只允许 snapshot 内指向同一受控 cache 容器普通文件的 symlink，拒绝逃逸链接、目录链接和特殊文件。

源码 checkout、模型文件白名单和验证命令见 [utils/README.md](utils/README.md)。

只下载固定 tokenizer/config（不下载模型权重、不调用推理 API）：

```bash
.venv/bin/python scripts/fetch_pinned_tokenizer.py
```

ReACC、InferCom、HCP-Coder 和 CrossCodeEval evaluator 的 archive checksum 均已写入 lock。正式 InferCom 使用外部安装的 sanitized 官方 checkout `utils/InferCom-official`，固定到可由上游验证的 revision `423e8c63ce16ca7122f27bc8a03659b4ccfa268d` 和已验证 archive SHA-256；未锁定的历史快照不属于本仓库。

源码 commit/checksum 锁定不等于已有正式制品。Python ReACC `upstream` 要求先用 `stage_archgen_scopes.py` 封存 ReACC+ArchGen 的 exact scope，再由 `export_reacc_input_pack.py` 导出安全整数-ID input pack，在隔离 upstream 环境生成受控 dense/sparse JSON，最后由 `convert_reacc_official_results.py` 转成每个 `(task-visible repository revision, task)` 的 v2 `faiss-index-flat-ip-max8` 与 `beir-elasticsearch-bm25` artifact。它们封存 query/scoped-corpus identity、candidate depth、实际返回数量与顺序，不由主 runner 从全量 score 猜 top-k。Python InferCom 还要求 sealed draft replay JSON；`export_infercom_summary_input_pack.py` 与 `convert_infercom_summary_results.py` 将固定 upstream summary 输入、受控 raw JSON、逐任务 function/FSR-query summary 和 conversion manifest 串成完整 SHA 链。正式 `live_verify` 会在 Fine Retrieval 内实际生成 draft，并要求 post-processed 结果与 seal 完全相同。

主 runner 不加载 pickle，也不直接启动 ReACC/InferCom upstream runtime。逐任务制品由 canonical artifact-lock manifest 绑定到 repository/task/revision/path/完整 SHA-256，manifest 自身以及 dense/sparse/summary model/backend identity 也必须锁定。隔离 producer 还必须提供成功 execution receipt：ReACC 逐任务 receipt 与 raw→v2 conversion receipt 由 `build_upstream_receipt_lock.py` 锁成完整覆盖表；InferCom 使用一份全集 producer receipt 与 conversion manifest。runner/report 分别闭合 input→raw→runtime SHA 链并保存独立 external Fine-Offline wall time，不把它伪装成每任务 Fine Retrieval。制品缺失、scope/hash/revision/backend/dependency/receipt 不符会在最终 provider 访问前成组失败。格式、隔离生成、scope/draft staging 和验收命令见 [official_baselines.md](docs/official_baselines.md)。`faithful_port` 和 `adapted` 只能按自身标签单独报告。

InferCom 官方源码只公开作者机器上的私有 `llama3-8b-instruct` 路径，没有公开可核验的 checkpoint revision/checksum。因此仓库内 local-Transformers summary producer 明确标为 `adapted_local_transformers`，正式 `fidelity: upstream` 会拒绝其 backend；`upstream_author_checkpoint` 在取得作者 checkpoint 与独立环境证明之前始终 fail closed。不能通过任选一个 Llama 权重来补齐这一证据链。

`run_upstream_producer.py --no-api` 只保证 ArchGen 包装器不注入或读取 API 凭据；它不是 OS sandbox，也不能证明子进程安装并实际使用了声明的 dependency lock。正式 producer 必须由运行所有者置于独立、禁止网络且仅挂载审核输入/模型/输出的 filesystem/network namespace 或等价容器中，并归档环境镜像、依赖安装证明和隔离日志。外部 receipt 的总 wall time 只属于准备 provenance；在获得 instrumented upstream 的 task/phase timing 前，不得把 artifact replay 延迟或 receipt 总和用于论文效率比较。

这里的 Python `upstream` 只描述被锁定的算法、源码和外部制品 fidelity，不会取消统一泄漏边界。每个 `resolved_execution.json` 都封存 machine-checked `archgen.safety-protocol.v1`，每个 method record/commit 都写入 `safety_deviations`：ReACC corpus 排除当前任务目标内容且 query 只用可见 prefix；InferCom function database 排除当前任务目标内容且 draft/UER/FSR query 只用可见 prefix；HCP 移除 suffix/query-after-cursor，依赖提取只用任务可见仓库。正式报告拒绝缺失或不一致的披露，不能让 `upstream` 标签掩盖必要的安全修正。

## 模型与密钥

主生成模型固定为官方 OpenAI-compatible endpoint：

```text
base URL: https://api.deepseek.com
model:    deepseek-v4-pro
thinking: disabled
```

生成参数固定为 `temperature=0`、`top_p=1`、单候选、8K 输入预算和 32 输出 tokens。根目录 `.env` 只放 DeepSeek 密钥，不要保存 endpoint、模型名或其他服务凭据：

```dotenv
DEEPSEEK_API_KEY=replace-with-a-rotated-key
```

```bash
chmod 600 .env
```

`.env` 已被 Git 忽略；任何代码、日志、ledger、hash 或异常输出都不应包含密钥。正式启动脚本会在本地加载该文件，但不会打印其值。

HCP upstream profile 仍使用独立的 `text-embedding-ada-002` 服务，因此还需在进程环境中显式提供 `HCP_EMBEDDING_API_KEY`，并单独确认该服务的可用性、价格和费用上限。不要把它加入本仓库的 `.env`。两个 HCP row 当前记录 2026-07-16 官方价格快照 `$0.10 / 1M input tokens`；正式运行前仍须重新核对，正式脚本会在任何 API 请求前检查正数价格。当前 profile 显式锁定 60 秒 timeout、最多 4 次 retry、1–20 秒退避区间；SDK 内建 retry 被关闭，runner 记录实际 network/cache/retry 诊断，provider 已成功响应后的持久化/记账异常不会盲目重发。为满足统一泄漏协议，该 profile 对上游 query window 施加必需的安全修正：只使用最后 10 行可见 prefix，绝不使用 suffix/query-after-cursor，并在 metadata 中记录 `safe_query_deviation`。HCP 账单 token 由 `tiktoken` 的 `text-embedding-ada-002` encoding 独立计数，不使用 DeepSeek tokenizer 估算；encoding 不可用时正式验证在网络请求前 fail closed。没有这些条件时，只能运行使用确定性本地 surrogate 的 adapted no-API smoke；两种 fidelity 不得混用。

仓库审计曾发现源文件硬编码凭据和嵌套 Git remote 的 credential-bearing URL。工作区清理不能撤销已暴露凭据；相关 DeepSeek/历史 provider/Git 凭据必须在各自服务端轮换。这里不会自动重写 Git 历史。

## 配置与 CLI

配置采用严格 YAML schema，未知字段会失败。默认主协议为 `scope_only`，融合权重均为 `1/3`，语义 union-kNN 为 `k=10`/cosine threshold `0.2`，粗检索为 `lambda=0.5`、`alpha=0.5`、`B_min=1`、`B_max=5`、`rho=0.5`。

五阶段之间只传递 `ArchitectureRecoveryOutput → ModuleIndexOutput → CandidateScope → EvidenceFragment[] → Prediction`。阶段逻辑写入 `archgen.stages` 公共服务，不直接调用 `runner.py` 私有方法。

先验证单个安全任务；该命令不调用 API：

```bash
PYTHONPATH=src .venv/bin/python -m archgen --project-root . run \
  --config configs/smoke/python_smoke.yaml \
  --task-ids project_cc_python/1590 \
  --no-api --validate-only
```

在全量运行前生成调用量、tokens、启发式耗时和 DeepSeek 费用估算。dry-run 不发送请求；可用仓库不完整会显示在估算/验证告警中。InferCom draft staging 与 ArchGen scope staging 的调用量、tokens 和费用分别作为一次性准备项列出，不混入正式实验 subtotal；end-to-end 规划值仍会显式包含它们：

```bash
PYTHONPATH=src .venv/bin/python -m archgen --project-root . run \
  --config configs/full/crosscodeeval_python.yaml \
  --dry-run --no-api --max-cost 0
```

`--validate-only --no-api` 与 `--dry-run --no-api` 是结构/容量审计：它们有意不要求付费服务凭据或逐任务 upstream 制品，因此通过不代表 formal readiness。真实 provider 的 validation 会在网络前额外要求完整任务/仓库、非占位 dataset revision、clean Git、精确 tokenizer/weight/tree locks、第三方/逐任务制品/lock-manifest/draft/scope SHA、model/backend identity、ArchGen scope 与 InferCom draft 的 `live_verify`、凭据和正费用上限。

`--max-cost` 是硬上限而非预算建议：每个真实请求提交前都会检查；未设置正数时，真实 API 模式拒绝启动。`--workers`、`--seed`、`--output-dir` 可以覆盖配置。`--task-ids` 和 `--limit` 只应用于 native/adapted smoke；任何 formal 配置使用它们都会失败，不能生成子集“正式结果”。

lambda/K 消融默认只估算，显式 `--execute` 才运行：

```bash
PYTHONPATH=src .venv/bin/python -m archgen --project-root . sweep \
  --config configs/ablations/lambda_sweep.yaml --no-api
```

## 检查与无 API smoke

运行完整门禁：

```bash
scripts/run_checks.sh
```

门禁依次执行 `pip check` 与精确 Tree-sitter parser contract、compile、Ruff、mypy、unit、integration、regression、leakage 和脱敏 secret scan，然后在外部数据安装完成时固定运行以下两个任务：

- `project_cc_python/1590`
- `project_cc_java/102`

也可以只跑两个 smoke：

```bash
scripts/run_smoke.sh
```

smoke 始终传入 `--no-api`，不会运行 2,665/2,139 全集，也不会产生付费调用。代码仓库本身不分发这两个任务或仓库快照；资源缺失时 smoke 会明确失败。缺少 Ruff 或 mypy 时，检查脚本会给出安装命令并失败，不会静默跳过门禁。

## 正式 baseline 制品准备

本仓库未附带正式 ReACC/InferCom 制品。完整数据和隔离 upstream 环境就绪后，先按 [official_baselines.md](docs/official_baselines.md) 生成/审核 strict JSON。ReACC+ArchGen 必须先独立 staging exact scope；该步骤会重建安全共享架构并真实生成 intent，只有正 `--max-cost` 与 `CONFIRM_ARCHGEN_SCOPE_STAGE=YES` 同时存在才允许请求。之后才能导出 ReACC input pack、在固定 upstream 环境产生受控 JSON，并转换为 v2 artifact。正式 run 配置必须使用同一 scope artifact 的 SHA 与 `mode: live_verify`，再次真实计算并逐字段比对，因此 staging 成本与正式在线/离线成本独立。若进程在 scope artifact 已发布、`stage_complete.json` 尚未写入时崩溃，`--resume` 只接受重建后字节完全相同的既有 artifact 并补写完成标记；不同内容、symlink 或非 resume 覆盖一律拒绝。

InferCom 必须先单独 staging draft，再据 seal 导出 summary input pack、由固定 summary 环境生成受控 raw JSON，并转换成逐任务 summary；draft staging 只有正 `--max-cost` 与 `CONFIRM_INFERCOM_DRAFT_STAGE=YES` 同时存在才允许请求。当前仓库提供的 summary producer 只能产生 adapted 制品，不能满足 full config 的 upstream 行；在作者 checkpoint 身份未补齐前，不应先付费 staging InferCom draft。`--no-api`/adapted 产物只能用于 fixture、诊断或单独标注的实验。

所有逐任务制品就绪后，以下命令只做本地校验和不可覆盖的 lock publication，不调用模型 API：

```bash
PYTHONPATH=src .venv/bin/python scripts/build_baseline_artifact_lock.py \
  --config configs/full/crosscodeeval_python.yaml --family reacc
PYTHONPATH=src .venv/bin/python scripts/build_baseline_artifact_lock.py \
  --config configs/full/crosscodeeval_python.yaml --family infercom
```

将输出的两个 manifest SHA-256、scope/draft artifact SHA-256，以及经审核的 ReACC dense/sparse 与 InferCom summary model/backend locks 填入正式配置。特别是顶层 `archgen_scope_replay` 必须填入已审核的 artifact 路径、完整 SHA-256、`mode: live_verify` 和 provider ID。默认 full config 故意不提供这些未经确认的外部值，所以真实 formal validation 会 fail closed；不要用占位 hash 绕过。

## 正式实验与恢复

本阶段不要执行以下命令。数据、凭据和 dry-run 全部确认后，正式一键入口还要求两个显式环境门禁：

```bash
export MAX_COST_USD='<approved-per-language-usd>'  # 先按最新 dry-run 人工审批
export CONFIRM_FULL_EXPERIMENT=YES
export HCP_EMBEDDING_API_KEY=...       # 仅 Python upstream HCP；在外部确认
scripts/run_full_experiments.sh python
```

Java faithful-port run 不需要 HCP upstream embedding 凭据：

```bash
export MAX_COST_USD='<approved-java-usd>'
export CONFIRM_FULL_EXPERIMENT=YES
scripts/run_full_experiments.sh java
```

脚本一次只接受 `python` 或 `java`，避免把一个费用上限误解为跨两个 run 的共享上限。默认不设置门禁时只报错并退出。

中断后使用目录名最后的 run ID 恢复。相同配置和请求指纹已成功的调用会从 append-only ledger 复用，不会重复请求：

```bash
PYTHONPATH=src .venv/bin/python scripts/exec_with_deepseek_env.py \
  --env-file .env -- .venv/bin/python -m archgen --project-root . run \
  --config configs/full/crosscodeeval_java.yaml \
  --resume --run-id '<run-id>' --max-cost '<same-original-approved-usd>'
```

resume 仍需原始正费用上限和同一份 resolved config；已完成且写出 `run_manifest.json` 的 run 不可再次覆盖。任务状态逐条 append+fsync，并绑定 task/view/config execution fingerprint；恢复时会重算指标并重做泄漏审计。每个方法只有在六个 leaf artifact/ledger 都已封存、且最后写入的 `method_manifest.json` 绑定其精确 SHA-256 后才算完成。中断在发布窗口内时，只允许补齐字节完全相同的文件/sidecar/commit；任何漂移都 fail closed。历史失败尝试保留在 raw timing 中，但正式 summary 只计成功尝试或最终失败尝试。

## Run 与报告

每次执行创建新的 `runs/<timestamp>-<run-id>/`，其下按 language/method/config 分组，并包含：

```text
resolved_config.json
resolved_execution.json
environment.json
models.json
dataset_manifest.json
validation.json
shared_architecture_timings.json
<language>/_shared/<config>/...
<language>/<method>/<config>/
  predictions.json
  metrics.json
  timings.json
  failures.json
  task_records.jsonl
  requests.jsonl
  method_manifest.json
run_manifest.json
```

实际文件均带 provenance/checksum sidecar；run 目录和报告输出都采用 write-once 语义。正式 ENRE 还封存 masked raw report、执行 receipt 和 exact skeleton summary inputs。安全共享架构在方法循环前只冷构建一次，并单独写入 `shared_architecture_timings.json`；各 `+ArchGen` 方法随后读取同一封存 artifact，避免“第一个增强方法承担冷缓存、后续方法只命中缓存”的顺序偏置。共享预处理成本与方法自己的 Fine Offline/online timing 分开保留，报告时必须显式声明分摊策略。`run_manifest.status=complete` 只表示所有方法零失败，否则写 `complete_with_failures`。报告器默认使用严格 `formal-main` 准入：

```bash
scripts/generate_reports.sh reports/main-20260716 \
  runs/<python-run>/run_manifest.json \
  runs/<java-run>/run_manifest.json
```

CLI 也可显式选择 `--profile formal-ablation`（单个 `+ArchGen`/run，Python+Java 按 evaluator task count 加权）或 `--profile diagnostic`（仅调试 smoke/subset）。设置 `PLOTS=1` 可同时生成 lambda/K 图；目标报告目录必须不存在或为空。报告器验证 manifest 自身 sidecar、所有链接 artifact、完整数据/九方法/官方指标/计时/fidelity/零失败，并拒绝把旧 `results/` 当作输入。完整 schema 见 [run_artifact_schema.md](docs/run_artifact_schema.md)。

## 当前数据状态与结束条件

当前本地工作区已安装并验证完整 CrossCodeEval 快照：Python 2,665 个任务/471 个仓库，Java 2,139 个任务/239 个仓库。根目录 `dataset-lock.json` 对任务 JSONL 和每个被引用仓库的规范内容树逐字节锁定；正式 preflight 会重新哈希，任务、仓库或配置 revision 任一漂移都会在 provider 请求前失败。可用 `.venv/bin/python scripts/lock_dataset_snapshot.py --verify` 独立复核。数据正文仍由 `.gitignore` 排除，因此新 clone 必须另行安装与该 lock 完全一致的快照，不能通过修改 expected count 或过滤任务伪装完整实验。

正式全量实验前仍需确认：

- 当前数据快照仍与 `dataset-lock.json` 完全一致；
- 第三方 checkout、commit 与 archive SHA-256 仍与 `third_party.lock.json` 完全一致；
- 审计发现的所有泄漏凭据已在服务端轮换；
- 已批准并配置 Python HCP upstream embedding profile、实际价格和 credential；adapted no-API 结果仅作单独标注的 smoke/消融；
- 已从 InferCom 作者处取得原摘要 checkpoint 的可核验 revision/checksum 与运行环境证明；当前 adapted local-Transformers backend 不得用于 upstream 表格；
- Python ArchGen scope replay、ReACC input/raw/v2 exact-return JSON、InferCom sealed draft/input/raw/exact summary JSON 已在真正固定的 upstream/staging 环境生成和独立审核；
- scope/draft、逐任务 baseline lock manifests、conversion manifests、model/backend identities 及所有完整 artifact SHA-256 已由运行所有者填入正式配置；仓库不会替用户猜测或自动填这些值；
- ArchGen scope staging 与 InferCom draft staging 费用已分别批准；正式配置保持 scope/draft `live_verify`，不以 replay latency 代替 Coarse/Fine Retrieval 时间；
- dry-run 的 API 调用量、费用上限和预计时长已获批准；
- 当次 lint、type-check、unit、integration、regression、leakage 和两个 no-API smoke 的完整门禁日志与退出码均证明通过。

更多实现依据见 [implementation_gap_analysis.md](docs/implementation_gap_analysis.md)、[baseline_implementation_notes.md](docs/baseline_implementation_notes.md) 和 [paper_code_traceability.md](docs/paper_code_traceability.md)。
