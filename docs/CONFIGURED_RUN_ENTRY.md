# 配置启动入口

`rsiplat-run <config.json>` 把已有 Task Package、算力后端、配置评测器、Monitor 和真实 Harness 进程装配起来。Host 初始化一次；样本、源码、执行请求、评测请求与后续研究 prompt 由 Agent 产生。

当前入口支持显式 `local_process` transport 和 `dev-open` 任务。它与 Host 共用文件系统；不能用作管理凭据隔离或私有测试集保护证据。远端 GPQA 仍走现有 CPU worker launcher，容器准备/任务插件的统一装配还未完成。不会把不支持的 transport 降级成本地进程。

## 本地开源库示例

安装平台后，先检查配置：

```bash
rsiplat-run examples/run_configs/library_arc_cpu.json --check
```

未安装 console script 时可用 `python -m rsiplat.run_config ...`。`--check` 检查配置、任务包与插件名称，不导入第三方插件、不申请算力、不解析密钥，也不证明模型服务或 evaluator 环境可用。

示例通过原生 EleutherAI lm-evaluation-harness CLI 评测完整 `final_model`，ARC Easy test 两题、seed23；Agent 合成数据并执行两次训练后评测。控制模型来自用户自己的 OpenAI-compatible serve，与被训练的 `sshleifer/tiny-gpt2` 分开。

实际运行前：

1. 准备 DSH Harness 及 evaluator 环境，按 `examples/task_packages/library_arc_cpu/requirements-evaluator.txt` 安装直接依赖。示例 evaluator 默认使用启动进程的 Python；独立环境可在 Task Package 的 `evaluator_runtime.python` 填入明确路径。
2. 将配置中的 `driver.base_url/model` 改为可用服务；driver 也可用 `kind=openai_compatible` 接远程 API。两类服务使用同一 Agent Runtime。设置 `RSI_DRIVER_KEY`；无认证的本地兼容服务也需为 DSH 提供其接受的占位值。
3. 指定新 `run_dir`，运行同一命令且去掉 `--check`。配置路径均相对于配置文件；backend options 支持 `{run_dir}`、`{config_dir}`。

样例 fingerprint 是 LF 规范化的直接依赖文件 SHA256，标识声明的依赖；不保证本机已安装这些版本，也不是完整传递依赖锁或镜像摘要。部署者应核查并记录实际环境。当前新样例仅通过配置检查；历史真实 ARC 库/Agent 证据是另一条运行记录，不能替代这份配置的实际模型验证。

## 用户自有算力和 evaluator

在自己的 Python 包中声明 entry point：

```toml
[project.entry-points."rsiplat.backends"]
my-cluster = "my_package.compute:backend_factory"

[project.entry-points."rsiplat.adapters"]
"evaluation_backend/my-evaluator" = "my_package.evaluation:backend_factory"
```

运行配置显式选择 `plugins.compute=["my-cluster"]`、`plugins.adapters=["evaluation_backend/my-evaluator"]`，`compute.backend` 选择 `my-cluster`，Task Package 的 target.adapter 选择 `my-evaluator`。backend factory 接收 `compute.options`；evaluator factory 接收目标配置。两者分别实现已有 ComputeBackend 和 Evaluation Backend 契约。只有列出的已安装 entry point 会导入，缺失或歧义名称在导入前失败，算力插件不能覆盖内置后台名称。`AdapterRegistry` 的 Python 接入方式仍可用于需要 Host 上下文的任务插件。

密钥只通过 `driver.api_key_env` 引用运行进程环境，不写进 `agent.env` 或配置快照。Host 在 `control/run_config.json` 保存启动选择，RunIntent 继续承载任务权威配置；此快照不等同于硬权限控制。

## 当前限制与验证

非空 `run_dir` 拒绝重启，避免覆盖旧证据或重置预算；该入口尚未提供恢复。统一容器 transport、私有资产准备、多 target 装配和五任务迁移仍需继续。

相关检查覆盖路径解析、未知字段/transport 拒绝、凭据引用、显式插件加载、配置留存、一次真实 command evaluator 评分/最终选择，以及旧目录保护。测试中的 Agent transport 是脚本替身，仅证明装配，不证明模型自主性。
