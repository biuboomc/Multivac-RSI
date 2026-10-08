# 多层 Recursive RSI

当前 `RecursiveSubject` 支持同一 Host/上下文内的 L0→L1→L2 嵌套；它可以驱动子 `Improver`，读取子工作区的 `.rsi/cycles.jsonl`，并受 `max_depth` 和父预算限制。它原本不等于“每层一个独立 Agent worker”。

现在新增 `rsiplat.recursive_runtime`：

1. 运行开始前加载 `rsiplat.recursive_run.v1`，用 `levels` 明确层数；每个 level 对应一个唯一 worker；
2. `build_worker_plan()` 为 Host 生成父子 worker 关系和 Monitor journal/replay 路径；
3. `RecursiveWorkerCoordinator` 接收 Host/compute backend 的 `spawn` 实现，按 level 启动和停止 worker；
   `ComputeAdapterWorkerSpawner` 提供 backend-neutral 实现，把每层的
   `resources`、`image`、`worker_id` 和 `level` 转成 ComputeAdapter request，
   并统一执行 READY wait 和 release，不假设 rjob、Slurm 或容器 CLI；
4. 子 worker 的 `monitor_trajectory.jsonl` 通过 `replay_monitor_trajectory()` 投影给上一层；
5. 投影只保留 aggregate、method/evidence decision、cycle、stop 和错误摘要，丢弃路径、argv、gold、逐题 scores、secret 和 payload；
6. Task Package 可以在 manifest 中声明 `recursive_rsi`，安全的 `recursive_plan` 会进入 AgentContext 的 `TaskSpec.extra`、inventory 和 opening brief，作为启动时的层级目标。

## 配置例子

```json
{
  "schema_version": "rsiplat.recursive_run.v1",
  "config_id": "my-rsi-3-levels",
  "feedback": "aggregate",
  "max_depth": 2,
  "levels": [
    {"level": 0, "worker_id": "rsi-l0", "harness": "codex"},
    {"level": 1, "worker_id": "rsi-l1", "harness": "codex"},
    {"level": 2, "worker_id": "rsi-l2", "harness": "codex", "resources": {"cpu": 2, "mem_gb": 8}}
  ]
}
```

```text
L2 worker (改进 L1 的 RSI 流程)
       ↑ parent-safe Monitor replay
L1 worker (改进 L0 的 Agent/训练流程)
       ↑ parent-safe Monitor replay
L0 worker (改进具体模型、solver 或数据)
       ↓ AgentGate
Host Monitor + EvalBroker + TRAIN/INFER/DEPLOY workers
```

这条路径仍然保留 Host 的控制边界：Host 创建 worker、分配 lease、运行 hidden evaluator 和 Monitor；上一层 Agent 只看到下层被允许投影的轨迹。`scripts/e2e_recursive_workers_smoke.py` 已在本地 fake spawner 上验证三层启动、两条 replay event 和 bottom-up stop；`tests/test_recursive_runtime.py` 还验证了 ComputeAdapter spawner 的资源透传和幂等 release。rjob、Slurm、Kubernetes 等后端只需实现 ComputeAdapter，即可复用同一套 recursive worker lifecycle。

`scripts/e2e_recursive_compute_adapter_smoke.py` 进一步经过真实的
`Host → PolicyGateway → ComputeClientAdapter → LocalProcessBackend`，验证
两层 worker 的 provision、exec、wait 和 release；该 smoke 固定 GPU=0，
不连接远程集群。
