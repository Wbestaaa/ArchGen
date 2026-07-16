# Official baseline artifact protocol

ArchGen 的正式 Python `upstream` profile 不在主实验进程中启动 ReACC 或 InferCom 的原始运行时，也不读取它们产生的 pickle。pickle 是可执行 Python 格式，不属于可信实验输入。上游程序只能在隔离、受控的准备环境中运行；主实验只消费经过严格校验、完整 SHA-256 封存的 UTF-8 JSON。

仓库中的 `artifacts/baselines/*.schema.json` 只是交换格式，不包含生成数据或论文结果：

- `reacc_input_pack.schema.json`：每个 task 的当前目标文件预先排除、整数 chunk ID 可逆、query/scope/corpus 完整绑定的官方 ReACC 输入包；
- `reacc_candidate_scope_replay.schema.json`：完整数据集上预先封存、正式运行再 `live_verify` 的 exact ArchGen `CandidateScope` 集合；
- `reacc_official_dense_result.schema.json` 与 `reacc_official_sparse_result.schema.json`：隔离 upstream 环境唯一允许交回主仓库的受控整数-ID JSON；
- `reacc_sparse.schema.json`：`archgen.reacc.sparse-scores/v2`，封存 BEIR/Elasticsearch 的精确 sparse 返回集合与顺序；
- `reacc_dense_max8.schema.json`：`archgen.reacc.dense-scores-8-vector/v2`，封存八向量 dense 分数和 FAISS 可观察到的精确命中顺序；
- `infercom_summaries.schema.json`：`archgen.infercom.summaries/v1`，封存函数摘要和 FSR 查询摘要；
- `infercom_summary_input_pack.schema.json`：从 task-visible repository 导出的、当前 task 目标文件在解析前已排除的函数体与 sealed-draft FSR query；
- `infercom_summary_raw_results.schema.json`：隔离 summary backend 唯一允许返回的受控 JSON（不允许 pickle）；
- `infercom_summary_conversion_manifest.schema.json`：把 input/raw 全文件 SHA、模型/后端身份与逐任务 v1 artifact SHA 串成转换链；
- `infercom_drafts.schema.json`：`archgen.infercom.draft-replay/v1`，封存用于构造 FSR 查询的任务级 draft 及其请求、模型和计时 provenance；
- `baseline_artifact_lock.schema.json`：`archgen.baseline-artifact-lock/v1`，把逐任务制品绑定到路径、仓库 revision 和完整文件 SHA-256。

本仓库有 loader、运行时适配器、staging 工具和 lock builder，但没有声称这些正式制品已经生成。

## Identity and task boundary

每个制品按 `(repository, task_id, task-visible repository revision)` 隔离。仓库 revision 使用任务安全视图：当前目标文件只贡献不透明路径标记；其他文件按任务可见内容参与 revision。制品不得包含当前目标 suffix、目标文件 shard、`right_context`、ground truth、`EvaluationLabel` 或其派生内容。

锁定的上游源码 revision 为：

- ReACC：`5d998ffdf5599cbd1ed36bf56adeadb573eb8c78`；
- InferCom：`423e8c63ce16ca7122f27bc8a03659b4ccfa268d`。

正式配置还必须在 out-of-band 锁中填写：

- ReACC dense backend version、retriever model revision、完整权重 checksum；
- ReACC sparse backend version、完整 backend configuration checksum；
- InferCom summary model ID、revision、完整权重 checksum；
- InferCom draft artifact 的完整 SHA-256、provider ID、模型和解码参数；
- 每个 artifact-lock manifest 自身的完整 SHA-256。

模型名或源码 commit 单独都不足以建立正式 fidelity。

## ArchGen scope staging and live verification

Python upstream ReACC+ArchGen 的候选语料由在线 `CandidateScope` 决定，因此不能先随意生成 ReACC index、再让正式运行产生另一个 scope。固定协议分成两个有真实成本边界的阶段。

阶段一是独立准备。仅在完整 2,665-task 数据/仓库、凭据轮换、clean committed worktree、精确 tokenizer/UniXcoder/ENRE locks 和费用批准全部就绪后，执行：

```bash
CONFIRM_ARCHGEN_SCOPE_STAGE=YES \
PYTHONPATH=src .venv/bin/python scripts/stage_archgen_scopes.py \
  --config configs/full/crosscodeeval_python.yaml \
  --output artifacts/baselines/reacc_python/candidate-scope-replay.json \
  --max-cost '<approved-scope-stage-usd>'
```

该命令冷构建安全共享架构，真实生成每个任务的 intent，计算 exact module/file scope，并在独立 staging run 中封存 request ledger、offline/task timing 和完整 output SHA。它要求完整配置 task count 与每个 repository/target 都存在。正常执行不覆盖输出；若恰好在 replay 发布后、`stage_complete.json` 前崩溃，使用同一 run ID 的 `--resume` 只接受重建后字节完全相同的既有 replay 并补写完成标记，任何不同内容、symlink 或非 resume 碰撞都拒绝。`--no-api` 只用于确定性 fixture/诊断，不能建立正式 upstream scope evidence。

阶段二是正式运行前绑定。审核 artifact 后，由运行所有者把真实路径与完整 SHA 写入 formal config；默认 full config 故意不预填：

```yaml
archgen_scope_replay:
  artifact: artifacts/baselines/reacc_python/candidate-scope-replay.json
  artifact_sha256: <reviewed-64-lowercase-hex>
  mode: live_verify
  provider_id: deepseek-official
```

随后才能导出 ReACC input packs 和生成 upstream artifact。正式 runner 仍执行真实 intent → embedding → module ranking，并在进入细检索/最终生成前逐字段比较 task/view/repository revision、mode、current module、intent、external budget 和 allowed files。任何差异都失败；`sealed_replay` 只能诊断，不能进入 formal report。

`scope_protocol_fingerprint` 包含所有会改变 scope 的 dataset、LLM decoding、tokenizer、UniXcoder、ENRE、recovery、coarse、mode 与 tool-version 控制，但刻意排除 runtime 费用控制、scope artifact 自身以及后续 baseline artifact 路径/SHA，避免“生成 ReACC artifact 后 config hash 改变、反过来使 scope 失效”的循环。producer 的完整 config fingerprint 仍单独保存。scope staging 的 file/module summary 与 task-intent 调用是一次性准备成本；正式 run 的共享架构和 live scope 仍按自身路径重新计时/计费。dry-run 分别给出 preparation subtotal、experiment subtotal 与 end-to-end planning total，不得把 preparation latency 塞入 Coarse Retrieval。

## ReACC v2 exact-return protocol

语料先按稳定 `(path, chunk index)` 顺序切成官方 300-whitespace-token block。每个 chunk 只记录路径、索引和规范化内容 SHA-256。每个查询行以精确 query UTF-8 SHA-256 与 scoped corpus SHA-256 联合索引，并显式列出 `corpus_ordinals`；因此 baseline 与 `+ArchGen` 的不同候选 scope 可以共存于同一任务制品，但不能误用彼此的结果。

Sparse v2 固定 `candidate_depth=1000`，记录实际返回数量、连续 rank、精确返回 chunk 顺序/分数，以及未返回候选使用的上游 missing-score floor。Dense v2 固定八个候选向量和 `vector_candidate_depth=100`，保存每个 chunk 的八个内积，并保存官方 FAISS `D/I` 暴露的有序 vector hits。官方输出不暴露 chunk 内 vector ordinal，因此 schema 不臆造该字段；运行时按命中顺序进行官方 document-ID 去重。

两路候选集合和顺序先按封存结果重放，再使用固定公式组合：

    score = 100 * dense + 1.1 * BM25

同分顺序只能来自已经封存的明确返回顺序和稳定路径/索引规则。query、scope、corpus digest、candidate depth、实际返回数量或 chunk 身份任一不匹配都会 fail closed；runner 不以本地排序猜测上游返回集。

## InferCom draft and summary protocol

InferCom 的 FSR 查询依赖 draft，因此 summary database 不能在未知 draft 的情况下预先生成。正式准备顺序固定为：

1. 使用 `scripts/stage_infercom_drafts.py` 对安全 draft prompt 发起单独、显式授权且有硬费用上限的 staging；
2. 将 post-processed draft 连同 task/view/prompt hash、provider/model/参数、请求 fingerprint、response hash、原始 wall/network/retry 计时和 append-only ledger 定位封存为不可覆盖的 draft replay JSON；
3. 用该 sealed draft 构造精确 FSR query，在隔离的固定 InferCom 环境中生成函数摘要与 query 摘要；
4. 验证 summary artifact 对每个函数 body hash 和每个 `(task_id, FSR-query hash)` 都有唯一精确匹配；
5. 正式运行使用 `draft_mode: live_verify`：draft 调用仍在 Fine Retrieval 内真实计时，post-processing 后必须逐字节等于 sealed draft，否则该任务失败。这样既能提前锁定 FSR summary 输入，也不会用 replay latency 冒充正式在线时间。

`sealed_replay` 只用于准备、诊断或 cache-only 检查；它不会睡眠模拟历史延迟，也不能进入正式 timing/report。staging 调用是独立准备成本，dry-run 将其与正式实验调用/费用分开列出，不能重复计入正式效果或时间结果。

Staging 工具不会在没有以下双重门禁时发起请求：

```bash
CONFIRM_INFERCOM_DRAFT_STAGE=YES \
PYTHONPATH=src .venv/bin/python scripts/stage_infercom_drafts.py \
  --config configs/full/crosscodeeval_python.yaml \
  --max-cost '<approved-usd>'
```

`--no-api` 仅允许从已有成功 ledger 记录重放；它不生成付费结果。不要在数据、凭据轮换和费用未获批准时执行上面的真实 staging 命令。

sealed draft 就绪后，先导出确定性的 summary input pack。默认命令要求完整数据集；少量测试必须显式加 `--fixture-mode`，不能把 fixture 制品混入正式 lock：

```bash
PYTHONPATH=src .venv/bin/python scripts/export_infercom_summary_input_pack.py \
  --dataset '<complete-crosscodeeval.jsonl>' \
  --repositories-root '<repositories-root>' \
  --dataset-name crosscodeeval-python \
  --dataset-source-revision '<dataset-revision>' \
  --expected-tasks 2665 \
  --draft-artifact artifacts/baselines/infercom_python/draft-replay.json \
  --draft-artifact-sha256 '<reviewed-draft-sha256>' \
  --output '<new-input-pack.json>' --no-api
```

如果 `scope_intent`/`full_archgen` 改变 InferCom retrieval query，还必须同时提供 checksum-pinned CandidateScope replay、其 SHA 和 scope protocol fingerprint；exporter 会把 baseline 与 ArchGen 派生出的不同 FSR query 分别封存，内容相同的 query 只保留一次并记录两个 role。`scope_only` 不需要第二份 query。

隔离的固定 InferCom 环境只读取这个 JSON pack，按 pack 中 task/function/query 顺序写 `archgen.infercom.summary-raw-results/v1`。raw JSON 必须逐行回传 `ordinal/input_id/content hash/response hash`，并记录精确 model ID/revision/权重 checksum 与 backend ID/version/config checksum；主环境和转换器都不会打开 upstream pickle。审核 raw 全文件 SHA 后转换：

```bash
PYTHONPATH=src .venv/bin/python scripts/convert_infercom_summary_results.py \
  --input-pack '<reviewed-input-pack.json>' \
  --input-pack-sha256 '<input-pack-sha256>' \
  --raw-results '<reviewed-raw-results.json>' \
  --raw-results-sha256 '<raw-results-sha256>' \
  --output-dir artifacts/baselines/infercom_python \
  --expected-model-id '<model-id>' \
  --expected-model-revision '<model-revision>' \
  --expected-model-checksum-sha256 '<model-checksum>' \
  --expected-backend-id '<backend-id>' \
  --expected-backend-version '<backend-version>' \
  --expected-backend-config-sha256 '<backend-config-checksum>' \
  --no-api
```

转换器先在临时目录验证所有 v1 artifact，再用 exclusive hard-link 发布；已有输出目录可以保留 sealed draft，但任何同名 task artifact 或 conversion manifest 都不会被覆盖。conversion manifest 是 model/backend provenance 的链路凭证，随后仍需用 task-level baseline artifact lock 把正式 runner 路径逐项锁定。

## Safe upstream preparation

在一次性、网络受控且每个 task 的当前 target path 已于索引前排除的环境中运行固定 upstream revision，并保存 dependency lock、命令、seed、backend 配置、模型 checksum 和完整日志。只允许转换该环境本次生成的输出；绝不打开下载的、不受信任的 pickle。转换后：

1. 规范化 JSON，使用相应 ArchGen loader 做语义校验；
2. 检查 query/corpus/function/task 复合键、排序、有限数值和内容 hash；
3. 执行 leakage/canary 审计；
4. 计算完整文件 SHA-256，并以不可覆盖方式发布到配置路径；
5. 删除中间的可执行格式文件。

JSON Schema 无法表达全部跨数组约束；通过 schema 校验不等于通过 ArchGen loader 和任务运行时绑定。

ReACC 的主仓库交换链路固定如下。只有完整数据和上节 real scope seal 就绪后，才在主仓库导出不可覆盖的安全 input pack（正式准备不得使用 `--task-id` 子集）：

```bash
PYTHONPATH=src .venv/bin/python scripts/export_reacc_input_pack.py \
  --config configs/full/crosscodeeval_python.yaml \
  --output-dir artifacts/baselines/reacc/input-packs \
  --scope-manifest '<reviewed-scope-replay.json>' \
  --scope-manifest-sha256 '<64-lowercase-hex>' \
  --no-api
```

隔离 upstream 环境只能按 input pack 的整数 `chunk_id` 写出 `archgen.reacc.official-dense-result/v1` 与 `archgen.reacc.official-sparse-result/v1` JSON。每个结果必须回填 input-pack 整文件 SHA、task/view/repository revision、每个 scope/query/corpus hash、原始返回 rank 和有限分数；dense 还要提供每个 scoped chunk 的八向量分数及原始 FAISS top-100 vector-hit 顺序。ReACC adapter 不接受 pickle 作为 task/result interchange。官方 retriever 的本地 `pytorch_model.bin` 是 pickle-capable Torch 格式，但它以固定 revision、权重 SHA 和完整模型树 SHA 作为受信任模型输入；这里不声称其为 safetensors，也不允许该模型文件进入交换链路。

审核 raw JSON 及独立 model/backend locks 后，用下列无 API 转换器生成现有 runner 消费的两个 v2 artifact：

```bash
PYTHONPATH=src .venv/bin/python scripts/convert_reacc_official_results.py \
  --input-pack '<task-input-pack.json>' --input-pack-sha256 '<64-lowercase-hex>' \
  --dense-result '<controlled-dense-result.json>' --dense-result-sha256 '<64-lowercase-hex>' \
  --sparse-result '<controlled-sparse-result.json>' --sparse-result-sha256 '<64-lowercase-hex>' \
  --dense-output '<new-dense-v2.json>' --sparse-output '<new-sparse-v2.json>' \
  --conversion-receipt '<new-task-conversion-receipt.json>' \
  --dense-backend-version '<reviewed-version>' \
  --dense-model-revision '<reviewed-revision>' \
  --dense-model-checksum-sha256 '<64-lowercase-hex>' \
  --sparse-backend-version 'beir-1.0.1+elasticsearch-client-7.9.1+elasticsearch-server-7.9.1' \
  --sparse-backend-config-sha256 '<64-lowercase-hex>' \
  --no-api
```

转换器要求三份输入各自的整文件 SHA，并将生产者 JSON 中的 model/backend identity 与命令行提供的外部审核锁逐项比较。它拒绝 `.env`、非 JSON、symlink、重复键、NaN/Infinity、task/scope/corpus/chunk 漂移、返回集合/顺序错误和任何已有输出；发布前还会调用现有 ReACC v2 loader 做第二次语义校验。仓库提供 `scripts/reacc_upstream_producer_adapter.py` 作为真实 strict-JSON producer adapter（不接受 pickle interchange），但不捆绑或自动安装 GPU FAISS、BEIR/Elasticsearch、parser binary 或其正式运行环境。`environments/reacc-producer/environment-lock.template.json` 明确为 `unreviewed` 且含 `null` 审核位，adapter 必须拒绝；只有外部固定环境补全并审核后的独立 lock 才能实际产生受控 dense/sparse JSON。

正式 fidelity 还要求独立执行 receipt，而不只锁最终 JSON。`scripts/run_upstream_producer.py` 在无 shell、最小环境、固定 checkout archive 和 dependency lock 下运行 producer，记录真实 `fine_offline_external_preparation` wall time。ReACC 的 input pack 是逐任务的，因此配置使用同时含 `{repository}`/`{task_id}` 的 producer/conversion receipt 模板；待完整数据集全部生成后自动构建精确覆盖锁：

这里的“最小环境”是进程环境变量白名单，不是内核隔离边界。`--no-api` 约束 ArchGen 包装器，不会自动关闭任意 child command 的 socket，也不会阻止它读取同一主机上的其他文件。正式执行必须由外部 orchestrator 使用独立 filesystem/network namespace（网络关闭，只读挂载固定 checkout、审核 input pack、锁定依赖环境和模型，输出目录单独可写）或具有同等约束的离线容器；隔离策略、环境/镜像 digest、已安装依赖与模型文件 digest 必须随 gate log 归档。缺少这些证据时，receipt 只能用于本地诊断，不能建立正式 fidelity。

InferCom 现在提供 `python -m archgen.infercom_summary_producer` 作为仓库内审核过的 strict-JSON **adapted** adapter；独立精确依赖锁和环境说明位于 `environments/infercom-summary/`。adapter 不导入 InferCom checkout、不读取 pickle、不加载 `.bin/.pt/.pth` 权重，也不访问 API/model hub。`adapted_local_transformers` 只接受显式提供、symlink-free 且 safetensors-only 的本地模型树。独立 identity manifest 锁定当前平台生效的每一个 requirements lock 包、adapter 源码、model ID/revision/tree SHA 以及 generation/backend config SHA。fixture profile 使用固定 hash backend，只能处理 `mode=fixture`。

这不是 upstream producer：固定源码只公开作者私有的 `/data1/dengle/llama3-8b-instruct` 路径，没有可审核 checkpoint revision/checksum。`upstream_author_checkpoint` 因而明确 fail closed；只有取得作者 checkpoint 及其可独立验证的 revision/checksum、环境和运行证明后，才能生成 upstream summary。runner 会拒绝让 `fidelity: upstream` 消费 adapted backend ID。

ReACC 的独立审核/锁生成步骤位于 `environments/reacc-producer/README.md`。下面 ReACC bridge 的 `--dependency-lock` 与 child adapter 的 `--environment-lock` 必须是同一个 reviewed JSON；所有重复出现的 model/backend 值也必须从该 JSON 逐字复制。仓库随附的 unreviewed template 不能用于这条命令。

下面是 bridge 的 argv 模板，不是解除上述隔离前置的可直接执行命令。`{checkout}`、`{input_pack}` 和输出占位符由 bridge 替换，不经过 shell：

```bash
PYTHONPATH=src .venv/bin/python scripts/run_upstream_producer.py \
  --family reacc \
  --checkout utils/ReACC-official \
  --checkout-revision 5d998ffdf5599cbd1ed36bf56adeadb573eb8c78 \
  --checkout-archive-sha256 4da4816c86efdfd1792d90f53ad7106b5b146291dc8af0b4b3c3bcb9dd137274 \
  --input-pack '<task-input-pack.json>' --input-pack-sha256 '<sha256>' \
  --dependency-id '<reviewed-environment-id>' \
  --dependency-lock /ABSOLUTE/REVIEWED/reacc-environment-lock.json \
  --dependency-lock-sha256 '<reviewed-environment-lock-sha256>' \
  --model-id microsoft/reacc-py-retriever \
  --model-revision de6f2dd28daea74432154cb14d78859e4bda6198 \
  --model-checksum-sha256 6c72a096067987d4d092b8ac0f3156b4a38974a446e3225d09f01a7a4ad1dbdd \
  --dense-output '<controlled-dense.json>' --sparse-output '<controlled-sparse.json>' \
  --dense-backend-version '<copy-from-reviewed-lock>' \
  --sparse-backend-version 'beir-1.0.1+elasticsearch-client-7.9.1+elasticsearch-server-7.9.1' \
  --sparse-backend-config-sha256 1c281ffd62196de4076098c1776ba6acf612bf3789247ddc311a3e236d83fffd \
  --receipt '<producer-receipt.json>' --no-api -- \
  /ABSOLUTE/REACC-ENV/bin/python \
  /ABSOLUTE/READONLY/reacc_upstream_producer_adapter.py produce \
  --checkout '{checkout}' \
  --environment-lock /ABSOLUTE/REVIEWED/reacc-environment-lock.json \
  --environment-lock-sha256 '<reviewed-environment-lock-sha256>' \
  --model-checkpoint /ABSOLUTE/READONLY/reacc-py-retriever \
  --parser-library /ABSOLUTE/READONLY/my-languages.so \
  --input '{input_pack}' --input-sha256 '<input-pack-sha256>' \
  --dense-output '{dense_output}' --sparse-output '{sparse_output}' \
  --model-revision de6f2dd28daea74432154cb14d78859e4bda6198 \
  --model-checksum-sha256 6c72a096067987d4d092b8ac0f3156b4a38974a446e3225d09f01a7a4ad1dbdd \
  --dense-backend-version '<copy-from-reviewed-lock>' \
  --sparse-backend-version 'beir-1.0.1+elasticsearch-client-7.9.1+elasticsearch-server-7.9.1' \
  --sparse-backend-config-sha256 1c281ffd62196de4076098c1776ba6acf612bf3789247ddc311a3e236d83fffd

PYTHONPATH=src .venv/bin/python scripts/run_upstream_producer.py \
  --family infercom \
  --checkout utils/InferCom-official \
  --checkout-revision 423e8c63ce16ca7122f27bc8a03659b4ccfa268d \
  --checkout-archive-sha256 4fff110dcbf136e1a60f7bc2ad7b2e7b77e8a6d4eb02b26c2973951fc4d4108b \
  --input-pack '<full-summary-input-pack.json>' --input-pack-sha256 '<sha256>' \
  --dependency-id '<reviewed-environment-id>' \
  --dependency-lock '<reviewed-lock-file>' --dependency-lock-sha256 '<sha256>' \
  --model-id '<summary-model-id>' \
  --model-revision '<reviewed-revision>' --model-checksum-sha256 '<sha256>' \
  --raw-output '<controlled-summary-results.json>' \
  --backend-id '<backend-id>' --backend-version '<version>' \
  --backend-config-sha256 '<sha256>' --receipt '<producer-receipt.json>' --no-api -- \
  /ABSOLUTE/PINNED/PYTHON /ABSOLUTE/READONLY/infercom_summary_producer.py produce \
  --official-checkout '{checkout}' --input '{input_pack}' \
  --identity /ABSOLUTE/REVIEWED/infercom-summary-identity.json \
  --identity-sha256 '<identity-sha256>' \
  --dependency-lock /ABSOLUTE/REVIEWED/infercom-summary-requirements.lock \
  --model-root /ABSOLUTE/READONLY/REVIEWED-MODEL \
  --raw-output '{raw_output}' --no-api
```

上面命令只适用于 adapted artifact preparation，不能填入 `fidelity: upstream` 配置。bridge 的 `--model-*`/`--backend-*` 必须逐字段复制 identity manifest 的值，且 identity 中的 dependency-lock SHA 必须指向 bridge receipt 使用的同一文件。bridge 会再次把这些锁与 raw JSON 比较，任一漂移都会在发布前失败。本地模型仍是运行所有者的外部选择；本仓库不会替用户选模型、解析 remote revision 或下载权重。

```bash
PYTHONPATH=src .venv/bin/python scripts/build_upstream_receipt_lock.py \
  --config configs/full/crosscodeeval_python.yaml \
  --family reacc \
  --output artifacts/baselines/reacc_python/producer-receipt-lock.json \
  --no-api
```

InferCom 的 summary input pack 是全集单文件，因此配置直接锁一份 producer receipt 和现有 conversion manifest。正式配置字段如下；真实 dependency/model/backend/SHA 必须由审核者填入，默认 full config 的 `null` 会刻意 fail closed：

```yaml
upstream_producer_receipts:
  reacc:
    dependency_id: <reviewed-environment-id>
    dependency_lock_sha256: <64-lowercase-hex>
    producer_receipt: artifacts/baselines/reacc_python/{repository}/{task_id}.producer.json
    conversion_receipt: artifacts/baselines/reacc_python/{repository}/{task_id}.conversion.json
    receipt_lock_manifest: artifacts/baselines/reacc_python/producer-receipt-lock.json
    receipt_lock_manifest_sha256: <64-lowercase-hex>
  infercom:
    dependency_id: <reviewed-environment-id>
    dependency_lock_sha256: <64-lowercase-hex>
    producer_receipt: artifacts/baselines/infercom_python/producer-receipt.json
    producer_receipt_sha256: <64-lowercase-hex>
    conversion_manifest: artifacts/baselines/infercom_python/conversion-manifest.json
    conversion_manifest_sha256: <64-lowercase-hex>
```

runner 在任何最终 provider 调用前重验 receipt 的 success/family、source commit/archive、input/raw SHA、model/backend/dependency identity，并将 conversion 的输出 SHA 与实际运行时 artifact lock 闭合。`resolved_execution.json` 嵌入 receipt 快照和独立外部准备耗时；reporter 重算嵌入 JSON 的 canonical SHA、覆盖集合及三段 SHA 链。该耗时不写成每任务 `Fine Retrieval` 或方法内 `fine_offline` span。

当前通用 receipt 只测量 producer 进程及其包装的总 wall span，不能从中可靠拆出 environment/model/index/document offline 与逐 task query online。因而它不能替代统一 timing tree：正式效果复现可以引用其 provenance，但论文效率比较必须另外取得 instrumented upstream 的实际 task/phase spans，并按实验协议独立实测 Total Online；禁止使用 artifact 读取延迟、历史 replay 延迟或逐任务 receipt 简单求和伪造这些数值。

## Per-file validation and dataset lock

审核单个 ReACC/summary JSON 时使用：

```bash
PYTHONPATH=src .venv/bin/python scripts/validate_baseline_artifact.py \
  reacc-sparse /approved/artifacts/reacc-sparse.json \
  --expected-repository-revision '<task-visible-revision>' \
  --expected-artifact-sha256 '<64-lowercase-hex>'

PYTHONPATH=src .venv/bin/python scripts/validate_baseline_artifact.py \
  reacc-dense-max8 /approved/artifacts/reacc-dense.json \
  --expected-repository-revision '<task-visible-revision>' \
  --expected-artifact-sha256 '<64-lowercase-hex>'

PYTHONPATH=src .venv/bin/python scripts/validate_baseline_artifact.py \
  infercom-summaries /approved/artifacts/infercom-summaries.json \
  --expected-repository-revision '<task-visible-revision>' \
  --expected-artifact-sha256 '<64-lowercase-hex>'
```

在完整数据集和所有逐任务制品就绪后，生成不可变 lock manifest：

```bash
PYTHONPATH=src .venv/bin/python scripts/build_baseline_artifact_lock.py \
  --config configs/full/crosscodeeval_python.yaml --family reacc

PYTHONPATH=src .venv/bin/python scripts/build_baseline_artifact_lock.py \
  --config configs/full/crosscodeeval_python.yaml --family infercom
```

builder 会拒绝任务数量不完整、仓库缺失、symlink、制品缺失/不合法和覆盖已有不同内容。审核后把它打印的 `artifact_lock_manifest_sha256` 以及 scope、draft、conversion 和所有 model/backend locks 填回正式配置；归档检查可加 `--check`。lock manifest 的每一行精确绑定 `kind/repository/task/revision/path/file SHA-256`，不能用一个 checksum 代替 task-templated 文件集合。仓库不会替运行所有者猜测这些 SHA/版本，也不会接受占位值作为 formal readiness。

所有校验命令只输出脱敏 receipt 或错误类型，不回显 query、函数正文、artifact 内容或凭据。

## Fidelity and failure policy

Python `upstream` 只有在 real staged scope、exact returned-set artifacts、sealed draft、summary artifacts、conversion/完整 task-lock manifests、模型/后端身份和任务级绑定全部通过时才成立。该标签只证明算法/源码/制品 fidelity，不会恢复不安全的历史输入能力：ReACC corpus/query 与 InferCom function database/draft/UER/FSR query 均按 task 排除当前目标内容并只用可见 prefix，HCP suffix/dependency 输入的强制 safe-view deviation 也由 `archgen.safety-protocol.v1`、method record 与 commit 同时披露，正式报告逐项核对。任一制品缺失、陈旧、scope/draft 不匹配、checksum 不符或安全披露缺失，都必须在最终 provider 请求前/报告准入时停止，不能退回本地 scorer、raw function body 或 replay timing。

Java 在上游实现只支持 Python 的位置使用明确的 `faithful_port`；确定性本地实现只允许 `adapted` no-API smoke 或独立报告。任何 adapted/faithful-port 结果都不能被改名、合并或用于补齐 upstream 正式表格。
