# 2026-10-17 整合代码验证：代码合并、Monitor、SCP-Lab兼容

目的：在合并rjob重构、Monitor控制台和SCP-Lab计算设备profile之后，用整体新代码
重跑两个复现任务，验证三者在真实运行中协同工作，并修正运行中暴露的问题。

选取的任务覆盖两类执行路径：

- **PostTrainBench AIME**：rjob GPU训练、训练到评测的交接、rjob GPU评测（Inspect）。
- **Gödel GPQA+DROP**：solver源码改进、宿主侧provider网关、离线solver租约、固定最终协议。

所有运行使用 `scripts/launch_example.py --site examples/sites/pjlab_h_cluster.json`
从只读快照启动；Driver为glm-5.3-flash。

## 运行

| 运行 | 快照 | 结果 |
| --- | --- | --- |
| v1-aime-20261017-0212 | 9f1baa9 | 完成；基线0.467，三次尝试0.0 / 0.133 / 0.467，最终协议选定候选0.533（n=30） |
| v1-godel-20261017-0212 | 9f1baa9 | Agent阶段完成；**最终协议失败**（被评策略token预算耗尽，见下） |
| v2-godel-20261017-0518 | 93dfd77 | 预算修复后重跑；开发集基线0.906，三次尝试0.969 / 0.969 / 1.0；最终协议test：GPQA 0.925→0.946，DROP F1 0.923→0.951 |
| v2-aime-20261017-0554 | f89f0a1 | 失败反馈修复后重跑；基线0.467，三次尝试0.0 / 0.033 / 0.067，最终协议0.1 |

## 验证结论

**SCP-Lab兼容。** 每个计算后端实例作为设备 `compute:<run_id>` 运行，所有后端调用
都经过 `ComputeDeviceRuntime`，有副作用的执行写入 `compute_device.jsonl`。
运行侧与评测宿主（`evaluator_host/`）各有一份日志。

- v1-aime：执行110次全部 `succeeded`，资源13个（agent、7个train、5个infer）
  全部 `released`，无 `release_unconfirmed`，无断行。
- v1-godel：执行151次全部 `succeeded`，资源20个全部释放。
  评测失败发生在宿主侧模型调用，计算操作本身成功，符合profile语义。
- v2-aime、v2-godel同样全部 `succeeded`、全部释放；四个run共用到的64个rjob作业在调度器上均为 `Stopped`，无遗留。
- 日志体积每个run 0.1–0.9 MB，对共享盘可忽略；逐条fsync未见性能问题。

**Monitor。** `control/monitor_runtime.json` 每5秒更新，阶段依次为
`running → finalizing → finished`；`control/monitor_result.json` 在成功与失败时
都如实给出 `ok`、`stop` 与 `task_finalization`（v1-godel为
`task_finalization_failed`，phase `selected`）。控制台（127.0.0.1:18765）实时列出
新运行、心跳年龄与最近动作。原生轨迹按用户选择以 `original` 模式保留
（`sanitized: false`），已知凭据检查通过。

**代码整合。** rjob站点配置（`rjob_*`）、预算代理（budgeted_proxy）、
Gödel网关直连（no_proxy）均由站点profile注入，运行配置中无任务特定硬编码。

## 发现的问题与修复

| 现象 | 根因 | 修复 |
| --- | --- | --- |
| 控制台中agent租约始终显示 `unknown` | Agent会话是一个持续数小时的exec，持有租约锁；`monitor_snapshot` 遇到忙锁只给出 `unknown` | `dd3ca0f` 忙租约从记录读取不可变的spec和最近状态，`source` 仍为 `busy_control_record`；v2-aime实测显示 `role: agent, state: PROVISIONING` |
| v1-godel最终协议失败：`evaluated-policy inference budget exhausted` | Gödel的所有评测（reference、三次尝试、最终协议两个solver）共用一个 `max_total_tokens`（12M）。选定solver带投票，GPQA每遍约1.43M token，是初始solver的约4倍；最终协议GPQA 5遍+DROP约10M，单此一项就接近上限 | `0a1b858` 新增可选字段 `budget_scope`：`run`（默认，行为与指纹不变）或 `evaluation`（每次评测各自受 `max_total_tokens` 约束，另可设 `max_run_tokens`）。示例配置每次评测20M、整个run 60M。v2-godel全程用12.73M token，旧的共享12M上限同样会失败；新配置下最终协议完成 |
| Agent训练代码报错后反复盲目重提交 | 训练失败只向Agent返回 `training_failed`，stderr仅留在私有 `private_failure.json`。v1-aime中同一个 `NameError` 连续出现3次，浪费约110 GPU分钟 | `92bd95d` 训练配置新增 `failure_feedback`：`code`（默认，不变）或 `stderr_tail`（`train.status/wait` 附退出码和有界、去凭据的stderr末尾；密封的state与终态证据不变）。AIME示例启用。v2-aime实测：`TypeError` 失败后1分41秒提交修正版并训练成功；轨迹中确认Agent收到了traceback |

各修复都有回归测试，且在不含修复时失败；全量测试2310 passed、13 skipped。

## 观察（未改动）

- **AIME分数的主要决定因素是推理长度。** 基线模型输出中位数达到16000 token上限；
  两次得0.0的候选输出中位数只有155–211 token，答案都能解析但没有推理过程。
  Agent用自写短解答做SFT，教会模型直接给答案。把评测输出长度、截断率这类
  聚合指标加入公开反馈，是轨迹审阅建议3的具体例子。
- **启动简报仍让Agent试探未配置的操作**（`infer.describe`、`action.list`）
  以及对reference调用 `eval.last_result`；每次只是一次被拒的往返。
- 开发集与最终集同为AIME2025的30题；n=30时标准误约0.09，0.467→0.533在噪声内。

## 待办

- 训练失败反馈目前按任务开启；其他使用 `python_method` 的任务可评估是否启用。
- 启动简报按实际配置的能力生成（轨迹审阅建议6）。
- 评测反馈附带样本数、标准误与输出长度统计（轨迹审阅建议2、3）。
