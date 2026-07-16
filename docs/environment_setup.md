# ArchGen 环境一键配置

本仓库不依赖“记住最新版”。Python 包版本由 `requirements.lock` 固定，第三方源码、ENRE、UniXcoder、ReACC Retriever 和 DeepSeek tokenizer 由 `third_party.lock.json` 固定到完整 revision 与 SHA-256。

基础前提是 Linux x86-64 上已有 CPython 3.12、Git、Java Runtime 17+ 和约 30 GiB 可用空间。ENRE 运行预编译 JAR，所以不要求 `javac`；当前机器的 Java 21 已通过锁定 ENRE JAR 的实际类加载检查。Conda 用户也可由 `environment.yml` 安装 OpenJDK 17。

## 本机一键配置

从旧仓库只迁移 DeepSeek key，同时安装全部锁定依赖和外部资源：

```bash
scripts/bootstrap_environment.sh \
  --import-deepseek-env /home/wjw/postgraduate/gen-arch/Code/OurMethod2/.env
```

脚本会依次：

1. 在执行 pip/build backend 前，仅用 Python 标准库核对 lock、声明文件 SHA 和目标平台；
2. 创建或严格验证隔离的 CPython 3.12 `.venv`，拒绝 system-site、伪虚拟环境、符号链接和非空未知目录；
3. 安装 `pip==24.3.1`、`requirements.lock` 精确版本和 editable ArchGen；完全匹配时重复运行会跳过 pip；
4. 安装或验证 ReACC、InferCom、HCP-Coder、ENRE-Python 和 ENRE-Java 的固定、干净源码；
5. 安装或验证 ENRE-Java `2.0.1` 官方 release JAR；
6. 下载或验证 UniXcoder、ReACC Retriever 与 DeepSeek tokenizer 固定快照；
7. 校验 Python/parser、Java 17+ 类加载、Git archive、模型权重/目录树和 tokenizer SHA；
8. 对完整 Python/Java 数据执行 `--no-api --validate-only`。

该命令不会调用 DeepSeek、OpenAI 或其他付费推理 API。下载子进程不会继承 provider API key。已验证资源会跳过下载；已有但 revision 或 SHA 不同的目录会被拒绝，不会被静默覆盖。

Python 包默认从 `https://pypi.org/simple` 下载；需要使用审核过的镜像时可设置 `ARCHGEN_PIP_INDEX_URL`。这只改变下载源，不改变 lock 中的精确版本。

## DeepSeek 密钥

导入器只从旧 `.env` 提取 `DEEPSEEK_API_KEY`。旧 Ark 配置不会迁移。新 `.env` 只含一个赋值、权限为 `0600`，值不会输出、散列或写入 manifest。

也可以手动复制 `.env.example` 并只填写 DeepSeek key。正式启动通过 `scripts/exec_with_deepseek_env.py` 安全加载它，不执行 shell 语法。

Python HCP upstream 需要另一份独立凭据：

```bash
export HCP_EMBEDDING_API_KEY='<separate-approved-key>'
```

该 key 不在旧仓库中，也不应写入 DeepSeek `.env`。

## 只读复核

配置完成后可以执行强制离线检查。该模式设置 Hugging Face、Transformers 和 Git lazy-fetch 的离线开关，不安装依赖、不访问网络，也不改写项目或模型缓存：

```bash
scripts/bootstrap_environment.sh --verify-only
```

随后执行完整代码与泄漏门禁：

```bash
scripts/run_checks.sh
```

## 锁与校验的区别

锁文件回答“应该安装哪个确切版本”；校验回答“磁盘上实际拿到的内容是否就是该版本”。校验不会重新选择或重复下载版本：第二次普通 bootstrap 在依赖完全匹配时跳过 pip；`--verify-only` 则只检查本地内容。Git tag、模型名称或包版本号本身不能证明权重/JAR/源码字节没有漂移，因此首次下载后仍会核对完整 commit、archive SHA、关键权重 SHA 与目录树 SHA。

`requirements.lock` 固定包版本，但目前没有为每个 wheel 固定下载哈希；因此它提供精确版本复现，不应表述为 wheel 字节级复现。模型、ENRE release 和第三方源码则另有内容 SHA 锁。

`src/archgen_experiments.egg-info/` 是 editable 安装自动生成的本地包元数据，不是实验阶段脚本，也不会提交到 Git；删除后再次执行 editable 安装会重新生成。

## 一键配置不会伪造的外部输入

CrossCodeEval 快照已经由根目录 `dataset-lock.json` 逐文件锁定；正式预检会重新哈希任务文件及所有被引用仓库，任何字节漂移都会 fail-closed。可单独执行：

```bash
.venv/bin/python scripts/lock_dataset_snapshot.py --verify
```

以下内容仍必须由实验负责人审核，脚本不会用占位值绕过：

- 已泄漏凭据是否已在服务端轮换；
- Python HCP 独立凭据与实际 embedding 单价；
- Python ReACC/InferCom 隔离 producer 生成的正式 JSON、receipt 和 artifact locks；
- InferCom 作者私有摘要 checkpoint 的可核验 revision/checksum 与环境证明；仓库内 adapted producer 不能替代 upstream；
- ArchGen scope replay 与 InferCom draft 的真实 staging 费用及 SHA；
- 每个正式语言 run 的费用上限。

这些正式基线制品的顺序见 `docs/official_baselines.md`。
