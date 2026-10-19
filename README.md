# rsi-platform

配置驱动的 RSI 研究平台。主 Agent 自己决定修改内容、执行请求、评测请求、下一轮研究和最终候选；Host 提供资源执行、固定评测、权限、预算与 Monitor。

当前处于整理和验证阶段，五项任务尚未完成最新平台版本的完整实跑验收。

## 正式入口

```bash
pip install -e .
rsiplat-run examples/run_configs/library_arc_cpu.json --check
```

`--check` 只检查配置，不调用模型或创建资源。实际运行需要配置好 Driver、环境、评测依赖和资产。示例中的模型、镜像和地址都是环境配置，平台不自动选择集群镜像。

训练、推理和评测库可通过 `rsiplat-images resolve/prepare` 按配置准备独立镜像，
生成含镜像摘要、依赖版本与启动探针的回执，再由运行配置的 `framework_images`
绑定。首批 LlamaFactory＋vLLM＋lm-evaluation-harness 已通过镜像准备和独立
小模型制品互通；正式 Agent 配置运行和五项复现仍待验收。详见
[框架镜像准备](docs/FRAMEWORK_IMAGE_PREPARATION.md)。Agent 每次运行的自由度（角色权限、直接 ssh、
推理服务、可见指标）见[运行级访问策略](docs/RUN_ACCESS_POLICY.md)。

- [配置说明](examples/run_configs/README.md)
- [启动与插件接口](docs/CONFIGURED_RUN_ENTRY.md)
- [架构职责图](docs/PLATFORM_ARCHITECTURE.md)
- [整理清单](docs/REPOSITORY_RESTRUCTURING.md)
- [研究验收状态](docs/CURRENT_VALIDATION_STATUS.md)
- [开发接手入口](docs/DEVELOPER_HANDOFF.md)

## 当前执行路径

```text
运行配置 + Task Package
  → Host 初始化、绑定插件、准备 Agent 工作区
  → Agent Runtime（Driver + Harness）
  → Agent 发起 Compute / Evaluation 请求
  → 后端执行、Monitor 审计、允许的反馈返回
  → Agent 决定继续研究或提交最终选择
  → 固定终评与资源回收
```

Driver 模型与被训练/评测的 Target 独立配置。ComputeBackend 接入用户的物理环境；EvaluationBackend/现代库适配器接入自定义评测、lm-eval、Inspect 等实现。平台不把任务名写进研究循环。

## 模块

| 目录或模块 | 职责 |
|---|---|
| run_config / task_package / run_intent | 配置、装配、冻结与任务权威 |
| runner / agent_worker / agent_gate | Agent 会话、统一工具和执行边界 |
| compute | 租约、政策和算力后端 |
| evaluation_backend / evaluators / eval_broker | 评测生命周期、候选冻结和反馈 |
| task_setups / score_backends | 任务适配和固定评测实现 |
| monitor / budget / execution_accounting | 轨迹、审计、预算和资源归属 |
| layers / child_runs / task_evaluations.layer | 多层 RSI：每层一个 Agent 的分层栈，按 L0 轮次自上而下改进下层 harness（docs/MULTILAYER_RSI.md） |

ThreeBlockKernel 保留领域无关的执行/观察/反思协议，不提供 Host 研究规划器。

## 配置与删除的旧接口

Agent worker 镜像在 `agent.worker.image`；Agent 资源的角色镜像在 `TaskSpec.extra.lease_images`。`extra.train_image` 已移除。私有评测和本地 Driver 服务分别配置。

旧 Host 循环、旧 scorer/policy 注册表、旧 answer-session、历史 workspace collector 和旧评测源码加载已删除，没有 legacy 入口或迁移器。当前 resume manifest 与 Broker 状态使用 v2；旧格式拒绝恢复。实验目录和 Git 历史不删除。

## 验证范围

本地测试覆盖协议、权限、预算、恢复和插件装配；不能替代真实 Agent 研究闭环、GPU 训练、物理隔离或论文复现。现有完整实跑证据和缺口请以验证状态文档为准。

MIT
