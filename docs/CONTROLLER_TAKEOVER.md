# 控制器接管与续跑（第 0 层：所有权、在册租约、维护 tick）

正式运行一次 30 个评测尝试、墙钟 39–93 小时。控制器进程或控制机一旦出事，有两件事必须先成立，
之后才谈得上"接着跑"：**能判定前任是不是真的没了**，以及**前任占着的算力先被释放，successor 才去租新的**。
这两件事在第 0 层之前都判定不了：

* 活性靠读 `/proc/<pid>/cmdline` 里有没有 run 目录（`rsiplat.run_resume`）——控制器用相对路径启动时
  argv 里根本没有 run 目录，pid 复用也骗得过去；
* **磁盘上没有任何东西说这次运行握着哪些租约**：`ledger.jsonl` 只在租约**结算**时写行，
  `control/compute_leases/` 的哈希链日志只在 backend 声明 `retained_resources` 时才写，
  而树里没有任何 backend 声明它（`run_facts` 自己就写着"运行结束后 control/compute_leases 是个空目录"）；
* `PolicyGateway.sweep()` 在平台里**没有任何调用方**，超时和空闲放卡只会在有人问网关
  （`wait`/`exec`/`state`）时顺带发生。等 Agent 会话的控制器几个小时不问网关，死掉的控制器永远不问，
  于是唯一会放掉卡的是 backend 自己的占位寿命 `sleep(timeout_s + 600)`。

## 这一层加的三件事

### 1. 运行所有权凭证 + 心跳（`rsiplat.run_takeover`）

`control/owner.json`：`{pid, host, boot_id, pid_start_ticks, started_at_wall, heartbeat_at_wall,
heartbeat_interval_s}`，原子写（写 tmp → fsync → replace）。
`control/resume_history.jsonl` 是追加写的台账，每次认领、每次接管、每次回收租约各一行。

判定表（`owner_verdict`）：

| 情形 | `owned` | `reason` | 含义 |
|---|---|---|---|
| 没有 owner 记录 | False | `no_owner` | 新运行 |
| 心跳新鲜，且进程在 | True | `heartbeat_fresh` | 有人在跑，第二个控制器被拒 |
| 心跳新鲜，但**同机**上那个进程**可证**已没了 | False | `process_gone` | 两次心跳之间被 kill |
| 心跳过期，**同机** | False | `heartbeat_expired` | 可以接管 |
| 心跳过期，**另一台机器** | True | `other_machine_needs_force` | **拒绝**——见下 |
| 心跳过期，另一台机器，`force=True` | False | `forced_takeover` | 运维说了算，这个决定写进台账 |

进程身份不看命令行，看 **`boot_id` + `/proc/<pid>/stat` 的 start_ticks**
（和 `rsiplat.driver_services.process_identity` 给部署进程做指纹用的是同一套字段），
这才区分得开"活着的控制器"和"复用的 pid"。`/proc` 读不到时（非 Linux）退回只看心跳。

**跨机不做自动仲裁**：另一台机器的心跳过期什么都不能证明——可能机器死了，也可能只是网络不通。
所以默认拒绝，要接管必须显式 `force`，而这是这个模块唯一自己做不了的判断，所以它被当作人工决定记进台账。

### 2. 在册租约（`rsiplat.compute.held_leases`）

`control/compute_leases/open/<lease_id>.json`，一个租约一个文件，原子写：
`{lease_id, state, role, gpu, cpu, mem_gb, timeout_s, requester, backend, handle, resolved_sha256,
task_id, run_id, recorded_at_wall}`。

* 写入点：backend 返回 handle 的那一刻（`PolicyGateway` provision 之后）和转到 READY 时；
* 删除点：租约结算时（`_receipt` 里 `charge_lease` 之后）；
* 失败时不拖垮运行，但也不沉默：ledger 里会有一条
  "held lease records unavailable; a successor cannot release this run's leases"。

`reclaim_open_leases(run_dir, backend)` 是 successor 侧：逐条 `backend.destroy(handle)`，成功就删记录，
返回回收掉的 lease id；**幂等**（第二次什么都不回收），这才让"重复接管"安全。
backend 调不通的那几条留在原地、记进台账的 `failed`，不影响其余。

**回收不是复活**：这一层不复活租约，释放完让 successor 重新租。
"把活着的租约接回来"那条路（`Capabilities.retained_resources` / `attach_resource` /
`restore_persisted_lease` / `research_recovery=tracked`）在这棵树里**有 Protocol、有哈希链日志、
有 conformance 测试、有配置开关，但没有任何生产 backend 实现它**——按设计评审的决定，
它现在的状态是**未支持（只有 conformance stub）**，不要在正式运行的配置里选 `research_recovery=tracked`。
见 `docs/RESEARCH_OPERATION_RECOVERY.md`、`docs/TRACKED_COMPUTE_EXECUTIONS.md`。

### 3. 维护 tick（`Host.start_maintenance`）

一个 daemon 线程，默认每 `HEARTBEAT_INTERVAL_S`（30 s）做两件事：`gateway.sweep()` 和写心跳。
于是"这个控制器还活着"和"这个控制器还在管它的租约"是**同一个事实**——心跳新鲜就意味着
超时租约正在被回收。控制器（`run_config._run_from_config`）在 Host 建好、拿到所有权之后立刻启动它，
`Host.close()` 停掉它。tick 里任何一步出错，ledger 里记一条
"maintenance tick failed; leases are not being swept"（每种步骤只记第一次），不让线程悄悄死掉。

**默认不开**：`Host.create` 不会自己起线程，必须显式 `start_maintenance()`。
这样 7900 条测试里那些"自己调 sweep 才应该发生"的断言不受影响，也不会给每个短命 Host 挂一个线程。

## 还没做的（后续层）

* **第 1 层**：可续 / 作废的判定表（authority 自校验、ledger 可重放、broker 状态自洽），
  以及孤立评测的处置——**有 receipt 且自校验通过就采信、绝不重跑**；running 而 backend 不支持
  `resume_running` 的，隔离后对同一候选重测一次（算同一 attempt 的 retry，不占新配额），原 attempt 标 `orphaned`。
* **第 2 层**：`--resume-run <run_dir>`（幂等可重入，取代"人工写 manifest"）、`--force-takeover`、
  `run_resumed` 事件、`heval/attempt_cursor.json` 交叉校验。
* **第 3 层**：链的续跑（代边界就是天然 checkpoint；被 kill 的一代没有 `promotion.json`，
  "丢弃这一代、从 incumbent 继续"必须是一条有记录的合法路径）。
* 不做 watchdog：第一版只做幂等可重入的启动，自动化交给运维。
