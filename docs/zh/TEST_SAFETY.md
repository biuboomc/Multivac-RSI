# 测试安全规范 —— 真实 rjob / 统一门控（AgentGate）

明确谁可以在何处运行何种任务，以及如何避免触碰生产资源池。

## 谁可以运行什么

| 执行方（Actor） | 允许的操作 | 禁止的操作 |
|---|---|---|
| 经由 AgentGate 的智能体 | `agent_requestable` 中的角色（ENV/TRAIN/INFER/WORKER） | HEVAL、JUDGE、归属宿主（Host）所有的租约 |
| 宿主 / 冒烟测试操作员 | 上述全部 + 用于环境准备的宿主请求方（Host requester） | 超出书面授权范围扩大 GPU 数量或挂载路径 |
| 智能体开发机上的 CI | 仅限 `mock-rjob` / 本地执行 | 真实 `rjob`（无 kubebrain 环境） |

## 在何处运行真实 rjob

* **控制平面：** `control-host`（专属账号）。智能体开发机无法可靠解析 `cluster.example`；切勿从 Cursor 所在机器直接运行真实 `rjob`。
* **网络环境：** 沿用 `control-host` 上已配置好的 mihomo / 集群出站网络。
* **密钥管理：** 仅允许存放在控制平面的 `~/.ssh/` 目录下（或通过 `MULTIVAC_RSI_RJOB_SSH_IDENTITY` 指定）。严禁将其拷贝至 `artifacts/`、智能体工作区或 git 仓库中。

## 已授权红线（2026-09-18 GPU=1 阶段，重新授权前持续有效）

```text
--charged-group=project_gpu
--gpu=0|1   (single lease ≤1; concurrent occupying GPUs ≤1)
zero --mount (no GPFS / real workspace)  — still mandatory
--image=registry.example/project-gpu/account_images:ROLL_0722
--enable-sshd
default: release = rjob stop (record kept); delete_job_on_destroy default off
hold (keep_job_on_destroy) requires group approval first
```

适配器如实声明的能力上限（Capabilities）：`max_gpu_per_lease=1`（本阶段由 0→1 上调）。网关 `BudgetSpec` 上限维持 **1 / 1**；超限请求将直接触发硬性 `resource_limit` 拒绝（绝不静默截断降级）。挂载操作（mounts）依然一律拒绝。任何开启挂载、申请 `gpu>1`、并发占用第二张显卡，或在未获审批情况下保留常驻任务（hold）的操作，均需**重新获取书面授权**。

## 避免误触生产资源

1. 作业名称优先采用 `rsi-` 前缀加时间戳；严禁复用正式训练作业的名称。
2. 务必在 `finally` 块中执行 `lease release` / `destroy`。适配器的默认释放动作为 `rjob stop`（保留集群记录），资源分配失败后的清理流程同样遵循此默认动作。仅当显式设置 `delete_job_on_destroy=True`（默认关闭）时才会执行 `rjob delete`。这属于适配器层配置，而非 Harness 或内核策略。
3. 切勿以“只是为了调试”为由传入 `--mount` 或 GPFS 路径。
4. 切勿将 AgentGate 指向 HEVAL 镜像或宿主持有的 HEVAL 租约 ID。
5. 审计留痕：完整保留 `gate_audit.jsonl` 与账本记录（ledger）；对外分享前必须脱敏清除所有密钥与敏感信息。
6. 既有常驻工作节点（hold worker）`rsi-connect-hold-20260917-153609-70634649` **不在删除范围内**，除非 PM 或 Dean 明确指示删除。

## 冒烟测试路径（切勿混为一谈）

| 路径 | 脚本与产物目录 | 验证内容 |
|---|---|---|
| **Host CLI** | `scripts/e2e-real-rjob-gate-smoke.sh` → `artifacts/real-rjob-gate-smoke/` | 操作员 / 宿主调用 `multivac_rsi.agent_cli` → AgentGate → 真实 rjob |
| **Harness 主路径**（gpu=0） | `scripts/e2e-real-rjob-harness-smoke.sh` → `artifacts/real-rjob-harness-smoke/` | `HarnessExecutor` 逐步 CLI → AgentGate → 真实 rjob（gpu=0） |
| **Harness 主路径**（gpu=1） | `scripts/e2e-real-rjob-harness-smoke-gpu1.sh` → `artifacts/real-rjob-harness-smoke-gpu1/` | 与上同路径，但申请 **gpu=1** 并执行 NVIDIA 显卡可见性探测；依然保持零挂载 |
| 方案 A（本地） | *（本仓库无对应脚本）* | 仅验证 `HarnessExecutor` + `LocalProcess` —— **并非**真实 rjob。此行过去曾引用的 `scripts/e2e-option-a-nonstub-smoke.sh` **并不存在**；`scripts/` 下未附带方案 A 运行脚本，因此此处无对应命令可运行。 |

跑通 Host CLI **并不**代表 Harness 主路径已经验证完成。唯有在持有真实租约的前提下，同时满足 `summary.path=harness_executor` 与 `model_initiated_gate_ops=true`，方可宣称跑通了 Harness 主路径。


## 资源上限（测试默认值）

宿主 / 网关 `BudgetSpec` 默认值（Dean 2026-09-19 批准）：

```text
max_gpu_per_lease = 1
max_concurrent_gpus = 4   # sum across occupying leases; never >4
```

超出上限将直接触发硬性拒绝（`resource_limit`），绝不静默截断。日常运行应尽量少占 GPU；宿主在执行服务交接（handover）时可同时持有多个 `Role.DEPLOY` 租约（双租约短暂重叠属常见情况），但并发占用总量最高不超过 4 张 GPU。智能体依然无权申请部署（deploy）角色。真实 rjob 的 Harness 冒烟测试可在单租约上使用 **gpu=0** 或 **gpu=1**（参见 `scripts/e2e-real-rjob-harness-smoke-gpu1.sh` → `artifacts/real-rjob-harness-smoke-gpu1/`）。在未获得新的书面授权前，依然严格禁止挂载路径、密钥外泄或在单个租约上申请 `gpu≥2`。

当某次运行刻意设置 `max_concurrent_gpus=1` 时，同一 RSI 任务内部的 `deploy→deploy` 交接重叠可能会短暂将实际有效上限抬升至 2；而在默认上限为 4 的情况下，该豁免条款通常不会产生额外影响。

详见 `docs/ADAPTER_CONTRACT.md`、`tests/test_resource_limits.py` 与 `tests/test_deploy_handover.py`。

## Mock 与真实后端对比

详见 `docs/MOCK_PJLAB.md` 与 `docs/ADAPTER_CONTRACT.md`。两者的 CLI 与统一门控（`Agent Gate`）接口表面完全一致，唯一区别仅在于宿主背后的调度后端（`mock-rjob` 对比 `rjob`）。

## rjob stop 与 delete 行为说明（2026-09-18）

真实 rjob 适配器在释放租约时会停止作业并保留集群侧记录，而不会删除该记录。仅在 `control-host` 上通过 CLI 帮助信息核实确认如下：

```text
rjob stop   positional job_names; optional --force (adapter does not pass it)
rjob delete positional job_names
```

当时并未提交任何新作业来实测 `rjob stop`，请勿将本条说明视作一次在线启停/删除实测记录。常驻工作节点 `rsi-connect-hold-20260917-153609-70634649` 依然保持在操作范围之外（已由 Dean 关闭；切勿将其删除或视作在线活跃资源）。


## 泄漏检查无法识别纯单词站点值（2026-11-08）

`scripts/site_leak_check.py` 会读取站点配置文件（site profile），收集其中的所有字符串，并在受版本控制的代码树中搜索这些字面量。在正式搜索前，有两道过滤规则会收窄待查字符串集合（见 `site_values` 函数，约第 178 行）：

```text
len(value) >= MIN_LENGTH        drop values too short to be distinctive
any(sep in value for sep in "/.:-_")   keep only values that look like a path,
                                       a host, a URL or an id
```

第二道过滤规则是有意为之的。如果某个站点配置值是不含任何上述分隔符的纯单词，那么它往往也会同时出现在操作员主目录下的每一条路径以及每一个运行 ID 之中；一旦直接全局搜索该词，就会命中代码树中的绝大部分文件，导致泄漏检查彻底失去实用价值。然而，维持检查可用性的代价是，此类纯单词值**对泄漏检查脚本而言是完全隐形的**：检查脚本零报错退出仅代表“未携带除纯单词以外的站点配置值”，并不代表“未携带任何站点配置值”。

当前部署环境中恰好存在这样一个字段（`rjob_ssh_cluster_user`）。2026-11-08 当天，人工排查在三个受跟踪文件的正文叙述中发现了该值的 7 处残留，并已在提交 `7276d465` 中彻底清理；随后针对全部 1860 个受跟踪文本文件对全部 37 个敏感字面量进行了完整扫描，确认残留数为 0。那次清理依靠的是人工排查，而非泄漏检查脚本的自动捕获。

**对任何向站点配置文件新增字段人员的硬性要求：** 如果新增字段的值不包含 `/ . : - _` 中的任何字符，泄漏检查脚本将永远不会报告它的泄漏。因此，在首次推送代码前必须手动在整个受跟踪代码树中执行 `grep` 排查；同时，在命名设计上应优先采用带有分隔符的值形态，以便泄漏检查脚本能够自动纳入监控。

作为开放事项 R15c 跟进：后续究竟是为泄漏检查补充针对纯单词的词边界（word-boundary）匹配规则（但这恰恰可能在原过滤规则旨在规避的路径与运行 ID 上引发误报），还是继续保留本节所述的人工排查步骤，仍有待权衡决定。
