# Agent ownership audit

> 本页任务表是历史迁移快照，不代表最新公共版本的五项验收。
> 当前结构和ownership差距见 [仓库审计](REPOSITORY_AUDIT_20261011.md)，
> 最新验收入口见 [验证状态](CURRENT_VALIDATION_STATUS.md)。

“技术闭环”只表示训练/执行、评测和证据链完整；它不自动表示 Agent 自己决定并执行了每一轮。Host 始终保留 hidden evaluator、预算、租约、秘密和 Monitor 控制权，但 Agent-owned loop 还要求候选修改和下一轮决定来自 worker-resident Agent。

## 判定标准

一轮只有同时满足这些条件，才标为 `agent_owned`：

1. Agent 在持久 worker workspace 中修改样本、solver 或训练配置；
2. AgentHarness 轨迹显示同一 Agent session 的多轮 continuation；
3. Agent 通过 AgentGate 发起训练/执行和 `eval.submit_attempt`，Host 不代写候选；
4. Host 只执行 typed lease、hidden evaluation、Monitor 检查和反馈投影；
5. 下一轮由 Agent 读取投影反馈后决定，或由显式的任务停止策略结束。

`audit_agent_owned_run()` 会分别记录并检查：

- `multi_turn_session`：同一 Harness 轨迹中至少有两次 turn/continuation；
- `candidate_workspace_change`：Agent 通过 worker workspace 的 typed 操作产生候选变更；
- `feedback_driven`：出现一次 Agent 读取反馈后，再次提交候选；
- `agent_gate_submit`、`monitor_evidence` 和 `evaluator_receipt`。

因此，只有放置静态 marker、由 Host 直接生成候选或只提交一次而未读取反馈，
都不能通过 Agent-owned closing gate。

Host 仍然会执行实际训练和 hidden evaluation；这不构成 Host 代替 Agent。真正改变 ownership 的是 Host 是否替 Agent 生成候选、选择方法或直接发起下一轮。

## 当前五个任务

| 任务 | 当前 ownership | Agent 做的部分 | Host 做的部分 | 结论证据 |
| --- | --- | --- | --- | --- |
| RSIBench GPQA Diamond | `agent_owned` | worker-resident Codex 修改合成数据，发起 TRAIN，提交 weights，读取 `last-result`，继续五轮 | lease 执行、CUDA 训练、HEVAL、Monitor、停止上限 | `repro/rsibench-gpqa-diamond:artifacts/rsibench-gpqa-five-round-20261003-luna-fixed4/STATUS.md` |
| AI4AI DPO/Formal | `agent_source_loop_host_replay` | CPU Agent 修改 source patch、提交 code、读取 proxy feedback、选择 source | Host Formal replay、fresh retrain、最终 Formal/IFEval | `repro/ai4ai-dpo:examples/task_packages/ai4ai_dpo_preference_alignment/development_records/CLOSURE.md` |
| Gödel GPQA + DROP | `agent_owned_pending` | 当前 consolidation 分支已接入 source candidate policy、Host freeze、code scorer seam 和 worker-ready config | 真实 worker Agent trajectory、Host RPC runner 和完整 benchmark replay 仍待迁移 | `examples/task_packages/godel_gpqa_drop/development_records/SOURCE_LOOP_PROTOCOL.md` + `tests/test_godel_source_loop.py` |
| PostTrainBench AIME 2025 | `agent_owned_pending` | 配置已切换为 Agent-owned；Agent 应生成训练数据/配置、请求 TRAIN、提交 final_model、读取 aggregate feedback | Host 只保留 lease、final_model freeze、官方 AIME evaluator、Monitor 和 receipt；真实 worker trajectory 仍待运行 | `examples/task_packages/posttrainbench_aime2025/development_records/RUN_PROGRESS.md` + task package config |
| Anthropic AAR | `host_orchestrated_gpu_adaptation` | 当前 P3 关单中没有完整 worker Agent candidate loop | `e2e_instance_b_phase3_gpu.py` 直接生成 rows、TRAIN、submit weights、读取结果 | `repro/aar-sycophancy:scripts/e2e_instance_b_phase3_gpu.py` |

## 对平台整合的影响

当前平台已经有 Agent-owned 所需的 `AgentHarness → AgentContext → AgentGate → EvalBroker` 骨架，但任务包仍可选择 Host controller。这应该是一个显式配置，而不是默认被称为“Agent 自改”。

要把后三个任务改成真正 Agent-owned，需要：

- Gödel：把 solver 修改和 `code` submission 放进 worker Harness，Host 只保留 scorer；
- AIME：让 Agent 生成训练数据/配置并通过 TRAIN lease 提交 `final_model`，Host 只绑定 official evaluator；
- AAR：让 Agent 读取 public aggregate feedback、生成下一轮训练 rows 并通过 AgentGate 提交 weights；
- DPO：保留现有 Agent source/proxy loop，同时把正式 replay 的 parent/stop 选择记录为 Host boundary；
- registry 和 closing gate 同时记录 `ownership` 与 `technical closure`，禁止两者混用。
