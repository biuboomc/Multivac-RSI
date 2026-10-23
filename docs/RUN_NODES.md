# 运行节点（run nodes）：从已跑过的运行的节点开始

日期：2026-10-22。代码：`src/rsiplat/run_nodes.py`。

## 目标

新运行不必从头准备：如果另一个运行已经跑过同一份配置，新运行可以从它记录的
节点继续。要求是结果等价：从节点继续的运行，与一开始就跑完的运行，在节点之后
看到的状态相同（reference 评测结果、已计入的用量、已用的墙钟时间）。

不支持“任意时刻停下再续”。只在少数方便的节点上记录，节点处所有后续依赖的
东西都已是封存证据。

## 阶段 A：启动节点 `startup`

位置：worker 已绑定、`baseline_before_agent` 的 reference 评测已完成、Agent
尚未启动。这是一次运行中最贵的准备步骤（例如 AIME26 基线：serve 一个模型、
跑满 Harbor 评测）完成后的第一个点。

记录内容（`<run_dir>/control/nodes/startup/`）：

| 文件 | 内容 |
| --- | --- |
| `node.json` | 身份（配置、task authority、评测指纹、Agent 起始材料、平台快照）、reference 的 attempt 与候选摘要、阶段墙钟、阶段内计入的用量行、证据文件摘要、父节点；整体有 sha256 封印 |
| `references/<rid>/backend_state.json`、`receipt.json` | 完成的 reference 评测的后端状态与回执 |

以下情况不记录，只在轨迹中写一条 `run_node_skipped`（运行本身照常继续）：

- 评测插件不能采纳 reference（`evaluation_cannot_adopt`）；
- 没有已完成的 reference（`no_completed_reference`）；
- 除 Agent worker 外还有租约未释放（`leases_held`）；
- 卷可用空间低于 `storage.min_free_bytes`（`storage_floor`）；
- 仍有未结束的 token 请求（`open_token_requests`）；
- 节点证据超过 `nodes.max_node_bytes`（`node_bytes_cap`）。

## 从节点开始（fork）

新运行重放启动中确定性的部分（布置 Agent 材料、绑定 worker、冻结 reference），
采纳节点中昂贵的部分：

1. 采纳完成的 reference 评测：attempt id、指标、回执与原运行一致，Agent 查询
   reference 得到的响应与直跑相同；
2. 继承阶段内计入的用量（租约、LLM、子运行），以 `inherited:` 引用写入本运行
   账本，预算剩余与直跑相同；
3. 继承阶段墙钟：预算起点、评测 broker 的已用时间、Agent 会话截止时间都按节点
   阶段时长前移。

采纳前逐项核验，任一不符即拒绝，且不创建任何算力：

- 节点封印与证据文件摘要；
- 源运行不是本运行，不是 self-iteration / 子运行；
- 规范化后的配置相同（只允许 `run_dir`、`agent.session_id`、
  `worker.runtime_source_root`、`nodes`、`fork`、`storage` 不同，值中出现的运行
  目录与运行 id 视为占位符）；节点记录后源运行的配置也不得改变；
- 平台快照相同（同一提交的快照路径相同），除非 `fork.allow_platform_change`；
- task authority 指纹相同；
- Agent 起始材料（`agent_stage`）摘要相同；
- reference 冻结候选摘要相同，评测目标相同，回执通过评测后端校验。

fork 自身也记录 `startup` 节点（`parent` 指向源节点，用量与阶段时长一并带上），
因此可以从 fork 再 fork。

## 配置

```json
"task_setup": {"options": {"baseline_before_agent": true}},
"nodes": {"record": ["startup"], "keep": {"startup": true, "latest": 2}, "max_node_bytes": 2147483648},
"fork": {"source_run": "../rsibench-aime26-a", "node": "startup", "allow_platform_change": false}
```

- `nodes` 与 `fork` 只用于 `compute_worker` 运行；fork 要求任务启动支持
  `before_agent`、评测插件声明 `supports_reference_adoption`（当前：Harbor）。
- `examples/config_fragments/startup_node.json` 打开 `baseline_before_agent` 并
  记录启动节点。源运行与 fork 都要使用这个 fragment（配置必须相同）。
- `nodes.keep`：保留启动节点和最近 `latest` 个其他节点；被 pin 的节点不会被清理
  （`python -m rsiplat.storage pin RUN --node startup`）。

启动命令：

```bash
# 源运行：记录启动节点
python scripts/launch_example.py --site examples/sites/SITE.json \
    rsibench_aime26_configured RUN_A --patch startup_node
# 新运行：从 RUN_A 的启动节点开始
python scripts/launch_example.py --site examples/sites/SITE.json \
    rsibench_aime26_configured RUN_B --patch startup_node --from-node RUN_A
```

## 行为变化

`agent_cpu` 的 Agent 会话时长从 worker READY 开始计算：READY 之后的启动工作
（包括 `baseline_before_agent` 的评测，或 fork 继承的阶段时长）计入
`agent.timeout_s`。`RSI_SESSION_DEADLINE_AT` 与会话 exec 超时用同一个剩余值。

## 未实现

- 阶段 B：Agent 轮次边界节点（需要 worker 本地状态打包、token 请求静止点）；
- worker 本地打包大小上限（只在阶段 B 需要）；
- 真实环境验证启动（需占用 GPU 与沙箱配额，待确认后进行）。
