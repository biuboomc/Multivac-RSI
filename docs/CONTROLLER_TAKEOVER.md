# 控制器接管与续跑（第 0 层：所有权、在册租约、维护 tick）

正式运行一次 30 个评测尝试、墙钟 39–93 小时。控制器进程或控制机一旦出事，有两件事必须先成立，
之后才谈得上"接着跑"：**能判定前任是不是真的没了**，以及**前任占着的算力先被交代清楚，successor 才去租新的**。
这两件事在第 0 层之前都判定不了：

* 活性靠读 `/proc/<pid>/cmdline` 里有没有 run 目录（`rsiplat.run_resume`）——控制器用相对路径启动时
  argv 里根本没有 run 目录，pid 复用也骗得过去；
* **磁盘上没有任何东西说这次运行握着哪些租约**：`ledger.jsonl` 只在租约**结算**时写行，
  `control/compute_leases/` 的哈希链日志只在 backend 声明 `retained_resources` 时才写，
  而树里没有任何 backend 声明它（`run_facts` 自己就写着"运行结束后 control/compute_leases 是个空目录"）；
* `PolicyGateway.sweep()` 在平台里**没有任何调用方**，超时只会在有人问网关
  （`wait`/`exec`/`state`）时顺带发生。等 Agent 会话的控制器几个小时不问网关，死掉的控制器永远不问，
  于是唯一会放掉卡的是 backend 自己的占位寿命 `sleep(timeout_s + 600)`。

## 这一层加的三件事

### 1. 运行所有权凭证 + 心跳（`rsiplat.run_takeover`）

`control/owner.json`：`{pid, host, boot_id, pid_start_ticks, started_at_wall, heartbeat_at_wall,
heartbeat_interval_s, released_at_wall?}`，原子写（写 tmp → fsync → replace）。
认领、心跳、释放**全都在 `control/owner.lock` 的一把 flock 下**做，所以"先判定再写"是一步，
两个同时启动的控制器不会都读到"没人占"。
`control/resume_history.jsonl` 是追加写的台账，每次认领、每次接管、每次回收租约各一行。

判定表（`owner_verdict`），**顺序就是这一层的全部**，而且只在一个方向上保守：**活着的控制器绝不会被判死**。

| 情形 | `owned` | `reason` |
|---|---|---|
| 没有 owner 记录 | False | `no_owner` |
| 前任自己声明已结束 | False | `released` |
| **同一次 boot**，那个进程**还在** | **True** | `process_alive` |
| **同一次 boot**，那个进程**可证**没了 | False | `process_gone` |
| 同一次 boot、记录里没有进程身份，心跳新鲜 | True | `heartbeat_fresh` |
| 同一次 boot、记录里没有进程身份，心跳过期 | False | `heartbeat_expired` |
| **同一台机器**但不是这次 boot（重启过） | False | `machine_rebooted` |
| 判不定是不是本机，心跳新鲜 | True | `heartbeat_fresh` |
| 判不定是不是本机，心跳过期 | **True** | `other_machine_needs_force` |
| 同上，`force=True` | False | `forced_takeover` |

**怎么算"同一台机器"**（`_same_boot` / `_same_machine`）：

* **同一次 boot** = `boot_id` 完全相等。它是每次 boot 一个随机 UUID，相等就意味着同机同 boot，
  这也是这个模块唯一会去问"那个 pid 还在不在"的前提。
* **同一台机器** = `boot_id` 不同，但 `/etc/machine-id`（退回 `/var/lib/dbus/machine-id`）**和** hostname 都相等。
* **hostname 相等不算同机**：共享 GPFS 运行目录的同名 pod，记录的 `boot_id` 和本机不同，
  只按 hostname 判就成了"机器重启过"——那是在另一个 pod 还在跑的时候无条件接管。
  读不到 machine-id 就按"不是本机"处理：拒绝，除非 force。

几条值得单独说的：

* **心跳过期本身不能判死**。心跳是在一个同时还在驱动 Agent 会话的进程里往共享文件系统写一次，
  晚到的原因多得是。只凭时钟判死，就会让第二个控制器在活着的运行上启动，两个进程握同一批卡。
  所以"进程还在"压过时钟——时钟只在读不到进程身份时才自己说话。
* 进程身份不看命令行，看 **`boot_id` + `/proc/<pid>/stat` 的 start_ticks**
  （和 `rsiplat.driver_services.process_identity` 给部署进程做指纹用的是同一套字段）。
* **boot / machine 的判定要在活性之前**：上一次 boot 的 pid 现在存在，那也是另一个进程。
  控制机重启是这里控制器最常见的死法，重启后必须能直接接管，不该还要人工 force。
* **读不到自己的身份不等于失去所有权**。`beat` 只在磁盘上的记录**确实是别人的**时候返回 False
  （维护线程据此停掉）；`boot_id` 这一次读失败时它**抛异常**，让调用方下一拍再试。
  原先一次读失败就返回 False，于是心跳永久停掉，还记成"被接管"。
* **跨机不做自动仲裁**：另一台机器的心跳过期什么都不能证明——可能机器死了，也可能只是网络不通。
  所以默认拒绝，要接管必须显式 `force`，而这是这个模块唯一自己做不了的判断，所以它被当作人工决定记进台账。
* **结束时要交还**（`release_ownership`，记录保留并打上 `released_at_wall`，不删）。
  不交还的话，同一个进程里的续跑会被自己前一轮留下的记录拦住。

控制器侧的接法（`run_config._run_from_config`）：

* `claim_ownership(config.run_dir)` 是**第一次写入之前的最后一句**，也是整个 `try` 之前的最后一句。
  判定和认领是**一把 flock 下的一步**：只读的检查不够——相隔几秒的两个控制器
  （人工加 cron，或者两个计划中的幂等 `--resume-run`）会都读到"没人活着"，
  然后都去绑自己的 authority、重写 `task_spec.json`、往同一个运行的 ledger 里追加。
  输的那个在 `try` 之前就抛了，**什么都不写**——连 `runtime_failure.json` 都不会落在别人的目录里。
* 因此 backend 的构造被挪到了 claim 之后：`local_process` backend 会在 run 目录里建自己的 unit 根，
  构造它本身就是一次写入。
* claim 在 `control/` 里只会留下 `owner.json` / `owner.lock` / `resume_history.jsonl`，
  所以"这个 run 目录还是空的"这件事得理解成"除了这份认领之外是空的"——
  `run_authority.bind_run_authority` 的"必须是新目录"和 `_initial_run_dir_available`
  都按 `only_ownership_records` 放过它（只有认领、没有配置也没有账，就不算一次运行）。
* Host 建好之后 `start_maintenance()`。
* `release_ownership` 在整个 `finally` 链的**最后**：目录要等到所有还会往里写的拆除动作
  （service、setup、monitor 的 close，episode 的 `outcome.json`）都做完才算放开。
  放早了，接管者可能在前任还在写的时候启动，而前任的 `monitor_result.json` 会盖在接管者的结果上。

### 2. 在册租约（`rsiplat.compute.held_leases`）

`control/compute_leases/open/<lease_id>.json`，一个租约一个文件，原子写：
`{lease_id, state, role, gpu, cpu, mem_gb, timeout_s, requester, backend, handle, label, image,
rsi_id, resolved_sha256, task_id, run_id, recorded_at_wall}`。

* 写入点三个：**提交之前**（`state: "submitting"`，还没有 handle——provision 可能几分钟，
  死在这个窗口里的控制器会留下一个已提交的作业，不写就没人知道它存在）、
  backend 返回 handle 的那一刻、转到 READY 时；
* 删除点：租约结算时（`_receipt` 里 `charge_lease` 之后）——**除非释放没被确认**：
  那时记录留下并改成 `state: "unconfirmed_release"`，因为对这次运行租约是结束了，
  但单元可能还占着卡，而这条记录是唯一指名它的东西；
* 失败时不拖垮运行，但也不沉默：ledger 里会有一条
  "held lease records unavailable; a successor cannot release this run's leases"。

`reclaim_open_leases(run_dir, backend)` 是 successor 侧：逐条交代清楚，返回的是**确认已释放**的 lease id，
其余留在原地并记进台账的 `needs_inspection`。有三种情况会留下而不是释放：

1. **backend 停不了别的进程起的单元**。生产 rjob 设备的 `destroy` 是在提交那个进程自己的表里查 handle，
   对没见过的 handle 直接回 `gone`——successor 要是信了，就会宣布一次根本没发生的释放，
   然后在还占着的卡旁边再租一批。所以必须由 backend 自己声明
   `Capabilities.reclaims_foreign_units`，**树里没有任何 backend 声明它**，
   于是今天这个函数对生产 backend 只报告、不声称；
2. 还没有 handle（前任死在提交窗口里）；
3. `destroy` 抛错，或者没确认单元已停。

幂等：第二次调用不会再回收任何东西，这才让"重复接管"安全。
`reclaim_open_leases` 目前**没有生产调用方**——第 2 层的 `--resume-run` 才是它的调用点；
这一层只保证"磁盘上有东西可回收"，不自己在启动时回收。

**回收不是复活**：这一层不复活租约，释放完让 successor 重新租。
"把活着的租约接回来"那条路（`Capabilities.retained_resources` / `attach_resource` /
`restore_persisted_lease` / `research_recovery=tracked`）在这棵树里**有 Protocol、有哈希链日志、
有 conformance 测试、有配置开关，但没有任何生产 backend 实现它**——按设计评审的决定，
它现在的状态是**未支持（只有 conformance stub）**，不要在正式运行的配置里选 `research_recovery=tracked`。
见 `docs/RESEARCH_OPERATION_RECOVERY.md`、`docs/TRACKED_COMPUTE_EXECUTIONS.md`。

### 3. 维护 tick（`Host.start_maintenance`）

一个 daemon 线程，默认每 `HEARTBEAT_INTERVAL_S`（30 s）做两件事，**次序和参数都是有意的**：

1. **先单独写心跳**。`sweep` 里曾经是 `with live.lock`，而 `exec` 在一条远程命令的整个时长里握着这把锁——
   Agent 会话就是这样一条命令，几个小时。tick 排在它后面，心跳就会停，活着的运行在下一个来看的
   控制器眼里就是死的。现在 `sweep` 遇到正忙的租约**跳过而不是等**（和 `state`、`monitor_snapshot` 的做法一致），
   心跳也不排在 sweep 后面。
   心跳返回 False（所有权已被别人接管）时，这个线程记一条 ledger note 后**自己停掉**——
   被接管的控制器不该再去动那些租约。
2. **`sweep(timeouts_only=True)`**：只管墙钟超时，**不碰空闲放卡**。
   `idle_gpu_release_s` 在这之前从来没有被执行过（`sweep` 没有调用方），而"空闲"现在是用
   `Session.run` 之间的间隔算的，它看不见正在跑的 `connect_exec` 或 tracked execution：
   一个训练命令跑了 20 分钟的 worker，和一个被遗弃的 worker，在这个指标下一模一样。
   把它挂到定时器上就会在命令中途杀掉活的工作。受影响的不是假设：
   严格角色表里 WORKER / DEPLOY 的默认就是 900 s，`ai4ai_dpo` 的 worker 也显式写着 `idle_gpu_release_s: 900`。
   等到"空闲"是从知道命令在跑的东西上量出来的，再谈把它交给 tick。
   显式调用方拿到的仍然是完整的 `sweep()`，那条路没有变。

于是"这个控制器还活着"和"这个控制器还在管它的租约超时"是**同一个事实**。
tick 里任何一步出错，ledger 里记一条（每种步骤只记第一次），不让线程悄悄死掉。

**默认不开**：`Host.create` 不会自己起线程，必须显式 `start_maintenance()`。
这样测试里那些"自己调 sweep 才应该发生"的断言不受影响，也不会给每个短命 Host 挂一个线程。
`Host.close()` 停掉它。

## 第 1 层：这个目录还剩下什么值钱的（`rsiplat.run_resumability`）

`inspect_run(run_dir, *, config=None, resume_running=False)` **只读、不跑任何东西**，
逐项（而不是整体）判定什么能续、什么得作废。动作是第 2 层的事。
之所以必须逐项：一次正式运行 39–93 小时、30 个评测尝试，
"这里面有东西不一致，重开吧"扔掉的是几天的真实测量。

判定 ∈ `ok` / `warn`（照说但不挡）/ `abandon`（这一块没了，其余能续）/ `blocked`（整个不可续，并点名是哪个文件）。

| facet | `blocked` 的理由 |
|---|---|
| `ownership` | 还活着的控制器占着（`run_takeover.owner_verdict`）——没有什么要续 |
| `authority` | 没有 / 撕裂 / 自摘要不符：无法证明这个运行本来是什么 |
| `run_config` | 和冻结的 `control/run_config.json` 不一致：那是另一次运行 |
| `ledger` | 一行解析不了就整本拒（`Budget._load_existing`）。这里替它先跑一遍，**报出是撕裂的尾行还是中间某行**，因为这两件事该做的决定相反。**不做静默截断**：已 fsync 的一行就是花掉的卡时 |
| `storage` | `control/storage_release.json` 在：存储已释放 |
| `agent_context` | `.rsi/` 三件套缺失或是符号链接（`Host.create(resume=True)` 会拒） |
| `broker` | 状态文件撕裂 / schema 不符 |
| `held_leases` / `verdict_record` / `evidence` | 永不挡，只报 |
| `chain` | 只会 `abandon`：最后一代 `generations[]` 里没有 `ok`，就是"起了没回来" |

每个 attempt 一行：

| disposition | 条件 | 含义 |
|---|---|---|
| `scored` | 在 broker 的 `_history` 里 | 终局，绝不重跑 |
| `trusted_receipt` | 自摘要、state schema、retained target 三样都对上，且有 receipt | 采信；第 2 层据此 finalize，不跑评测（backend 自己还会再验一遍 receipt，那一关没过就落回 `orphaned`） |
| `resumable_running` | `state == "running"` 且 backend 声明 `resume_running` | 原样接回；树里只有 ai4ai DPO 声明过 |
| `orphaned` | 既不可采信也接不回来 | 对同一候选重测一次 |
| `burned` | 有 claim、什么都没写下来 | 没有东西可重测，这个 id 只是永久不可用 |

**配额不需要任何新机制，也故意不给**：`completed_attempts = len(_history) + reserved`，
所以一个没走到 `_complete_record` 的尝试从来没占过配额，它的重测占的正是它本该占的那一格。
而 `heval/attempt_claims/<id>/` 是独占 `mkdir`、**平台里没有任何地方删它**，
所以重测只能用新的派生 id，原 id 永久烧掉。

### 处置要落到磁盘：`heval/attempt_disposition.jsonl`

追加写 + fsync，schema `rsiplat.attempt_disposition.v1`，一次决定一行
（`attempt_id`、`disposition`、`reason`、`retry_attempt_id`、`decided_by`、`resume_seq`）。
两个原因它必须持久化：

* **broker 的孤立目录规则本来就拒掉了续跑要救的那种运行**：
  `evaluation_runs/` 下任何一个没有 saved identity 的目录就让整次 restore 失败，
  而控制器死在 `backend.evaluate` 建目录之后、下一次写状态之前，留下的正是这种目录。
  现在那条规则额外接受"处置记录说它已作废"的 id——而且这些 id 会进 `_claimed_attempt_ids`，
  **仍然永久烧掉**；
* 作废一个尝试，是一次 30 次的运行把其中一次花在了无结果上。谁、什么时候、凭什么作废，是审计材料，
  所以只追加、不重写。

它是单独一个文件而不是 `broker_state.json` 里的字段：这个决定是在 **broker 打开之前**做的，
不能放在 broker 自己拥有并整体重写的快照里；而追加写留得下历次决定，快照留不下。

同时把"一份持久化评测状态是否仍然符合自己的 `sha256`"收成一个实现两个读者：
`evaluation_backend.evaluation_state_matches_digest`（bridge 据此拒绝 restore，
`run_resumability` 只用来报告）。

## 还没做的（后续层）

* **第 2 层**：`--resume-run <run_dir>`（幂等可重入，取代"人工写 manifest"，也是 `reclaim_open_leases`
  和 `attempt_disposition.record` 的调用点——第 1 层只判定，不写）、`--force-takeover`、`run_resumed` 事件、`heval/attempt_cursor.json` 交叉校验。
* **第 3 层**：链的续跑（代边界就是天然 checkpoint；被 kill 的一代没有 `promotion.json`，
  "丢弃这一代、从 incumbent 继续"必须是一条有记录的合法路径）。
* 不做 watchdog：第一版只做幂等可重入的启动，自动化交给运维。
