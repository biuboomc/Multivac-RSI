# 多层 RSI（子运行）

多层 RSI 中的每一层都是一个普通的配置运行（`rsiplat.run_config`）。上层运行的
评测插件是 `child-run`（`rsiplat.task_evaluations.child_run`）：上层 Agent 的候选是
下层 Agent 的 harness，候选的分数是 Host 用该 harness 启动的完整下层运行
（子运行）所达到的固定指标。代码中没有任务名；层数、每层任务、预算、停止
规则和评分方式都来自配置。

```
L2 运行（Agent: glm）  ──child-run──▶  L1 子运行（Agent: glm）  ──child-run──▶  L0 子运行（GPQA：造数据 → 训练 MiniCPM → 评测）
   candidate = L1 harness              candidate = L0 harness                  candidate = 训练后的权重
```

## 子运行

* 每个子运行是独立的控制器进程（`python -m rsiplat.run_config <child config>
  --overlay overlay.json`），有自己的 Host、预算、Agent worker、ledger 和 Monitor
  文件，位于 `<父 run_dir>/children/<child_id>/run`。`children/<child_id>/` 下还有
  冻结的 harness、`overlay.json`、`child.json`（状态与用量）和控制器日志。
* `overlay.json` 是按顺序应用的 JSON Merge Patch 列表（RFC 7396，`null` 删除
  字段）：父配置作者的 `patch`、父 Agent 的设置、平台绑定（run_dir、
  `child_control`、`agent.harness_profile`、`agent.session_id`、预算切分）。
  多个 patch 不能合并成一个（内层 `null` 会丢失），所以保持列表；下层配置里的
  `patch` 写成列表时会被上层整体替换。
* 子配置用 `parent_mutable`（JSON pointer 列表）声明开放给上层的字段；评测、
  预算、算力、Driver、身份等字段永远不能开放（`child_runs.PROTECTED_POINTERS`）。
  上层 Agent 只能通过候选目录中的 `settings.json` 设置这些字段。
* `agent.harness_profile` 把一个 harness 目录（`AGENTS.md`、`skills/*.md`）安装为
  Agent 的 DSH profile；子运行的 harness 由父运行冻结后传入。
* 预算：父运行在启动子运行前检查剩余预算能否再切出一份子预算
  （`budget` 选项写入子运行的 `overrides.budget`）；子运行结束后，其 ledger 中
  已计费的 GPU 秒和 token 记为父运行的一条 `child_run` ledger 记录（同一子运行
  只计一次，恢复时重放）。
* 停止：父运行停止时向子进程组发送 SIGTERM，宽限期后 SIGKILL；子运行的控制
  socket 发现父进程消失时自行停止。

## 上层能看到什么

上层 Agent 通过 `rsiplat child ...` 访问自己运行的子运行（Agent gate 的 `child.*`
操作，Host 请求被拒绝）：

| 命令 | 内容 |
|---|---|
| `child describe` | 限额与 `parent_mutable` |
| `child list` / `child status <c>` | 子运行状态；运行中时还有单元列表 |
| `child trajectory <c>` | 子运行的 Monitor 轨迹（`monitor_trajectory.jsonl`） |
| `child trace <c>` | 子 Agent 的推理、工具调用和工具结果。运行中经子运行控制 socket 从 worker 读取 `.rsi/harness_trajectory.jsonl`（不占用 lease 锁）；结束后读取保留的 native trace |
| `child files <c> [dir]` / `child read <c> <file>` | 子 Agent 工作区（拒绝链接和越界路径） |
| `child start --harness <dir> [--set P=JSON]` | 启动探索子运行（不计分） |
| `child stop <c>` | 停止探索子运行 |
| `child ssh <c> <lease> [-- cmd]` | ssh 到探索子运行的单元 |

所有输出都会脱敏（`sk-…`、`Bearer …`）。评测器状态（`heval`、参考、私有任务
文件）不提供。计分子运行只能观察，不能 ssh 或停止——防止上层干预自己的评分。

## 上层 ssh 到下层

探索子运行的控制 socket 打开 `parent_ssh`：父 Agent 的公钥经
父 gate → 子控制 socket → 子运行网关 `ssh_grant(parent=True)` 授权到子运行的
单元（agent、worker、train、infer 角色；评测单元不可达），连接字节由父 gate 的
`child.ssh_tunnel` 经子控制 socket 中继到子运行网关的 `open_ssh_tunnel`。
私钥只在父 Agent 处；子运行的 Agent 会话即使正持有 lease 锁执行长命令，授权
也只用 ssh 锁。撤销时取回单元侧命令记录写入子运行 ledger，父运行 ledger 记录
其摘要。真实 rjob 的直连 ssh 见 `docs/DIRECT_SSH.md`。

## 评分（child-run 插件）

```json
"evaluation": {"plugin": "child-run", "options": {
  "child_config": "{config_dir}/multilayer_gpqa_l0.json",
  "reference_id": "reference_child_harness",
  "score": {"source": "final", "candidate": "selected", "metric": "accuracy", "relative_to": "pristine_model"},
  "failed_child_score": 0.0, "repeats": 2,
  "patch": {"task_setup": {"options": {"overrides": {"stop": {"mode": "attempts", "min_attempts": 2, "max_attempts": 2}}}}},
  "budget": {"wall_s": 172800, "gpu_s": 7200},
  "limits": {"max_children": 24, "max_concurrent": 4, "max_exploration": 2, "timeout_s": 180000}}}
```

* `score.source = final`：读子运行固定 final 协议的指标；`relative_to` 取同一子
  运行中候选与参考之差（例如相对未训练模型的准确率增益）。
* `score.source = selected_attempt`：读子运行 Broker 为子 Agent 所选 attempt 记录的
  主指标，不需要 final 协议，用于链路检查。
* 子 Agent 未选择候选时记 `failed_child_score`；子运行本身失败则评测失败
  （基础设施错误），不记分。
* 指标：`child_score`（`repeats` 次子运行的平均）、`child_score_min/max`、
  `child_runs`、`child_score_gain`（相对基线参考）。
* 候选目录：`harness/`（必需）和可选 `settings.json`。

## 示例配置（GPQA）

| 配置 | 层数 | 用途 |
|---|---|---|
| `multilayer_gpqa_l0.json` | 1 | L0：GPQA 造数据训练 MiniCPM，开放 `RSI_MAX_TOKENS` 等，带 final 协议 |
| `multilayer_gpqa_l1.json` | 2 | 研究质量：L1 改进 L0 harness，每个候选 2 次完整 L0 运行，final 比较选中候选与参考 |
| `multilayer_gpqa_l2.json` | 3 | 链路检查：L1 与 L0 各 1 轮、无 final，按 selected_attempt 计分 |
| `multilayer_gpqa_l3.json` | 4 | 链路检查：四层 |

上层共用元任务包 `examples/task_packages/rsi_child_harness`；任务描述来自配置的
inventory。初始 harness 在 `examples/multilayer/`。启动方式与其它示例相同：

```bash
python scripts/launch_example.py --site examples/sites/pjlab_h_cluster.json multilayer_gpqa_l1 <run_id>
```

启动器把 `child_config` 递归绑定为内联配置（站点值、占位符、快照路径），子运行
不会重新读取示例文件。Monitor 控制台把 `children/*/run` 作为父运行下的子行显示。

先测噪声：同一参考 harness 的两次评分差异（基线与 final 中的参考）决定多大的
增益可信。

旧的 `recursive_runtime`（层级 worker 计划骨架）和任务包 manifest 的 `recursive_rsi`
已移除。
