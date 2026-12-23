# 控制器接管与续跑（第 0 层：所有权、在册租约、维护 tick）

正式运行一次 30 个评测尝试、墙钟 39–93 小时。控制器进程或控制机一旦出事，有两件事必须先成立，
之后才谈得上"接着跑"：**能判定前任是不是真的没了**，以及**前任占着的算力先被交代清楚，successor 才去租新的**。
这两件事在第 0 层之前都判定不了：

* 活性靠读 `/proc/<pid>/cmdline` 里有没有 run 目录（`multivac_rsi.run_resume`）——控制器用相对路径启动时
  argv 里根本没有 run 目录，pid 复用也骗得过去；
* **磁盘上没有任何东西说这次运行握着哪些租约**：`ledger.jsonl` 只在租约**结算**时写行，
  `control/compute_leases/` 的哈希链日志只在 backend 声明 `retained_resources` 时才写，
  而树里没有任何 backend 声明它（`run_facts` 自己就写着"运行结束后 control/compute_leases 是个空目录"）；
* `PolicyGateway.sweep()` 在平台里**没有任何调用方**，超时只会在有人问网关
  （`wait`/`exec`/`state`）时顺带发生。等 Agent 会话的控制器几个小时不问网关，死掉的控制器永远不问，
  于是唯一会放掉卡的是 backend 自己的占位寿命 `sleep(timeout_s + 600)`。

## 这一层加的三件事

### 1. 运行所有权凭证 + 心跳（`multivac_rsi.run_takeover`）

`control/owner.json`：`{pid, host, boot_id, pid_namespace, pid_start_ticks, machine_id,
started_at_wall, heartbeat_at_wall, heartbeat_interval_s, released_at_wall?}`，
原子写（写 tmp → fsync → replace）。

字段里只有三样参与判定：**`boot_id` + `pid_namespace`**（决定那个 pid 能不能读）、
**`pid_start_ticks`**（决定那个 pid 是不是还是同一个进程）、**心跳时间**。
`host` 只决定一件事：心跳过期时接管要不要 `force`。
**`machine_id` 只记录、不判定**——见下。
`boot_id` 或 `pid_namespace` 读不到时**拒绝认领**（记成 None 会让自己之后读成"别人的"，心跳在自己的记录上停掉）。
认领、心跳、释放**全都在 `control/owner.lock` 的一把 flock 下**做，所以"先判定再写"是一步，
两个同时启动的控制器不会都读到"没人占"。
`control/resume_history.jsonl` 是追加写的台账，每次认领、每次接管、每次回收租约各一行。

判定表（`owner_verdict`），**顺序就是这一层的全部**，而且只在一个方向上保守：**活着的控制器绝不会被判死**。

| 情形 | `owned` | `reason` |
|---|---|---|
| 没有 owner 记录 | False | `no_owner` |
| 前任自己声明已结束 | False | `released` |
| **pid 可读**，进程**还在**，心跳**新鲜** | **True** | `process_alive` |
| **pid 可读**，进程**还在**，心跳**过期** | **True** | `process_alive_but_unbeaten` |
| 同上，`force=True` | False | `forced_takeover` |
| **pid 可读**，那个进程**可证**没了 | False | `process_gone` |
| 其余，心跳新鲜（≤ 3 个间隔） | **True** | `heartbeat_fresh` |
| 其余，心跳过期，`host` 相同 | False | `heartbeat_expired` |
| 其余，心跳过期，`host` 不同 | **True** | `other_host_needs_force` |
| 同上，`force=True` | False | `forced_takeover` |

**「进程还活着」凭什么判断**——这一条值得单独说，因为它是这张表唯一一处
「模型和现实不是一回事」（见 [WHAT_A_CHECK_PROVES.md](../WHAT_A_CHECK_PROVES.md) 第二节）。
依据只有一个：`/proc/<pid>/stat` 的 start_ticks 和记录对得上。
**它只证明这个 pid 没有被复用，不证明任何进展。** 从外面看，这两张图完全一样：

* 一个在驱动 5 小时 Agent 会话、心跳坏掉了的控制器；
* 一个永久卡住的控制器——没有上界的锁、没有超时的 `Thread.join`、不再回答的 mount。

**进展的唯一证据是这个进程自己写下来的东西**，也就是心跳。所以 `process_alive` 不再压过心跳：
心跳新鲜才是 `process_alive`；进程在、但三个间隔一拍没落下，是 `process_alive_but_unbeaten`——
**默认照旧拒绝**（活着的控制器绝不会被判死这条不变量没有动），但**可以 force**。
原先这里返回的永远是 `process_alive`，于是一个卡在自己 teardown 里的控制器
会让这个 run 目录**永久没人能认领，而且 `force` 没有这一条路**——
里面装着那次运行已经产出的收据和证据。

判定里还会带上 `process_condition`（`/proc/<pid>/stat` 的状态字符 +
`/proc/<pid>/wchan` 的内核符号，比如被文件锁阻塞时的 `locks_lock_inode_wait`），
给要敲 force 的人当依据。**它是证据，不是判据**：wchan 只是主线程的一次采样，
健康的控制器也常在 `poll` / `futex_wait`，而主线程卡在 `Thread.join` 上同样是 `futex_wait`。

**"pid 可读"是什么意思**（`_pid_comparable`）：`boot_id` **和** `pid_namespace` 都和本进程相同。
只有这时 `/proc/<pid>/stat` 里的 start_ticks 才是在说记录里那个进程。

这条规则是实测出来的，不是推出来的。控制器跑在 cri-containerd 容器里（h-dev-new 就是），于是：

* **hostname 是部署固定的**（这里等于这个部署的集群登录名，本文档里写作 `CLUSTER_USER`；真实值只在不进仓库的站点档里），同一部署的每个 pod 都一样；
* **`/etc/machine-id` 烤在镜像里**，同一镜像起的所有容器完全相同；
* **`boot_id` 是节点内核的**，同一节点上所有 pod 共享。

所以这三样**没有一个能识别一个 pod**。能识别的是 pid 命名空间
（`readlink /proc/self/ns/pid` 的 `pid:[<inode>]`）：
同节点另一个 pod 里的控制器 pid 不在本命名空间里，去读它的 `/proc` 要么读到另一个进程、
要么什么都读不到——而"什么都读不到"被当成"那个控制器没了"，就是**无 force 接管一个活着的运行**。
（真实测过：只按 boot_id 判时 `owned=False`，加上命名空间后 `owned=True`。）

**其余一切只看心跳**，因为没有别的东西可信：

* 心跳新鲜就是有人在跑，拒绝；
* 心跳过期（3 个间隔没写）且 `host` 相同，就是"控制器死了"或"机器重启了"——**重启续跑靠的是这个，
  不靠 machine-id**，直接接管，不要 force；
* `host` 不同则要 force：那台机器可能死了，也可能只是网络不通，**跨机不做自动仲裁**，
  而这是这个模块唯一自己做不了的判断，所以它被当作人工决定记进台账。

几条值得单独说的：

* **心跳过期本身不能判死**。心跳是在一个同时还在驱动 Agent 会话的进程里往共享文件系统写一次，
  晚到的原因多得是。只凭时钟判死，就会让第二个控制器在活着的运行上启动，两个进程握同一批卡。
  所以"进程还在"压过时钟——时钟只在读不到进程身份时才自己说话。
* 进程身份不看命令行，看 **`boot_id` + `/proc/<pid>/stat` 的 start_ticks**
  （和 `multivac_rsi.driver_services.process_identity` 给部署进程做指纹用的是同一套字段）。
* **重启后必须能直接接管**（控制机重启是这里控制器最常见的死法），而它走的是
  "心跳过期 + 同 hostname"那条路：重启之后没有任何东西再写过心跳，而 hostname 没变。
  判定里没有 `machine_rebooted` 这种理由了——没有任何可读的 id 能把这个容器和下一个区分开，
  所以不拿 id 去推"重启过"。
* **读不到自己的身份不等于失去所有权**。`beat` 只在磁盘上的记录**确实是别人的**时候返回 False
  （维护线程据此停掉）；`boot_id` 这一次读失败时它**抛异常**，让调用方下一拍再试。
  原先一次读失败就返回 False，于是心跳永久停掉，还记成"被接管"。
* **自己交还了也不等于被接管**。`beat_state` 分三种答案：`alive` / `released`（这个进程自己
  写的记录，已经打上 `released_at_wall`）/ `lost`（记录是别人的，或者有人替这个控制器
  交还了——见下一条）。
  `stop()` 只 `join(5)`，一拍心跳完全可能比它活得久，所以这两件事必须分开：
  照原样beat 下去会把一个已经放开的目录重新盖成"有人握着"，
  而心跳线程会把自己控制器的交还读成别人的接管，往台账里记一次没发生过的接管。
* **别人替我交还了，等于我失去了目录**。`released` 只指**这个进程自己**交还；
  记录上带着 `disowned_by`（有人用 `disown` 交还了这个目录）时 `beat_state` 答 `lost`。
  原先两种都算 `released`，而 `disown` 要救的那个控制器**按定义就是当时不答话的那个**
  （存储卡顿超过了过期窗口），所以它恢复之后的第一拍，正是它该知道这件事的地方。
  算成"自己结束了"的话：线程无声退出，`Heartbeat.lost` 不置位，
  `Host.on_ownership_lost` 一次都不调用——维护线程和 Agent 会话继续在一个
  successor 可能已经认领的目录里干活，要等到下一个阶段边界才会停，
  而 93 小时的运行里那是几个小时以后。
* **跨机不做自动仲裁**：另一台机器的心跳过期什么都不能证明——可能机器死了，也可能只是网络不通。
  所以默认拒绝，要接管必须显式 `force`，而这是这个模块唯一自己做不了的判断，所以它被当作人工决定记进台账。
* **结束时要交还**（`release_ownership`，记录保留并打上 `released_at_wall`，不删）。
  不交还的话，同一个进程里的续跑会被自己前一轮留下的记录拦住。
* **每一个数字都从 `OwnershipLimits` 来，代码里不许有常数**：
  `heartbeat_interval_s` / `expiry_intervals` / `lock_timeout_s` / `lock_poll_s`，
  运行配置里一个可选的 `ownership` 段（`parse_ownership`，非法值在加载时就拒）。
  **校验不只是"正数"**，因为几个看着无害的数会把整层关掉：
  非有限值（`inf` / `nan`）和超过 `threading.TIMEOUT_MAX` 的秒数要拒——
  `Event.wait` 在那之后抛 `OverflowError`，心跳线程静默退出，于是beat、丢失检测、
  自检查全都没了，而记录看着永远有人握着；`lock_timeout_s` 取 `1e12` 等于回到无上界等待。
  `expiry_intervals` 至少 2：取 1 的话一次正常抖动就过期，而一拍心跳是一个同时在驱动
  Agent 会话的进程往共享文件系统写一次。还要交叉检查
  `lock_timeout_s < heartbeat_interval_s × expiry_intervals`：
  等锁等得比"自己变得可被接管"还久，这个等待会活过它要去操作的那个认领。
  适合一次 93 小时、30 个评测尝试、跑在共享文件系统上的间隔，不是适合一次冒烟测试的间隔。
  `heartbeat_interval_s` 和 `expiry_intervals` **都写进 `owner.json`**，
  于是 `expiry_s(record)` 按**那次运行自己beat 的策略**判过期，而不是按读的人的默认值——
  这两个字段从第一版起就写在记录里，只是从来没有人读。
* **所有权锁是有界的**（`_owner_lock`，`LOCK_EX | LOCK_NB` 轮询到 deadline）。
  `flock(LOCK_EX)` 自己没有「拿不到」这个答案，只有「还没拿到」：
  一个卡在别处的持有者——而持有者是控制器，它可以卡在一个 `Thread.join` 或一个死 mount 上——
  会让之后**每一次**所有权操作永久阻塞在 C 层，连信号处理器都跑不到。
  于是一个卡住的控制器变成「一个谁也认领不了的 run 目录」加「一次交还不回去的 teardown」。
  超时抛 `OwnershipLockTimeout`（是 `OwnershipRefused` 的子类，意思同样是"什么都没发生"，
  `main` 现成的那条出口就会打印一行而不是裸 traceback），
  并且**把等的是谁写进运行自己的文件**：`control/ownership_lock_timeout.json`
  （排他创建，盖不掉任何东西，包括更早的那一次——更早的那次才是有意思的那次）
  加台账里一行 `run_owner_lock_timeout`。「等的是谁」来自 `/proc/locks`：
  内核把同一个 inode 的**持有者**（没有 `->` 的那行）和**每一个被阻塞的等待者**（`->` 那些行）
  都列出来，所以一个放弃等待的进程能说出它在等谁。
* **`release_ownership` 超时不做无锁兜底**。无锁写「已交还」在接管者已经认领的情况下
  会用前任的"released"覆盖掉接管者的认领，那比"目录没人能认领"更坏。
  所以只记录，回来的路是上面那条 `force`——而那条路存在的前提正是
  卡在这里的控制器心跳已经停了。

控制器侧的接法（`run_config._run_from_config`）：

* `claim_ownership(config.run_dir)` 是**第一次写入之前的最后一句**，也是整个 `try` 之前的最后一句。
  被拒时抛的是专用异常 `OwnershipRefused`，它的全部意思就是"什么都没发生"：
  `run_config.main` 在那个会 `os.replace` 掉 `control/result.json` 的 `except BaseException` **之前**
  先接住它，打印一行就退出——否则被拒的控制器会把别人活运行的 `result.json` 覆盖掉（实测过）。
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
* Host 建好之后 `start_maintenance()`，然后建 `RuntimeObserver`、**绑到 Host 上**
  （`bind_runtime_observer`）、`start()`，最后 `heartbeat.notify(host.on_ownership_lost)`。
  **用 `notify` 而不是赋值 `on_lost`**：如果心跳在这之前就已经发现目录没了，它那个线程已经结束，
  赋值等于把回调注册在一个再也不会去读它的线程上。`notify` 在"已经丢了"的情况下当场调一次。
* **只能有一个回调，而且 observer 要在注册之前就绑好**。`_announce` 一辈子只发一次
  （`_announced`），所以"先注册 `host.on_ownership_lost`，等 observer 建好再 notify 第二个"
  是错的：如果通告正好落在这两次 notify 之间（中间那行就是 `RuntimeObserver(host).start()`），
  第一个回调先触发、`_announced` 置 True，第二次 `notify` 返回 False，
  `disown()` **永远不会被调用**，于是 observer 在接管者的目录里每 5 秒继续重写
  `control/monitor_runtime.json`，一直到整个 Agent 会话结束——正好是加 `disown` 要修的那个故障。
  现在 `Host.on_ownership_lost` 自己负责两件事：停维护线程、`disown` 绑着的那个 observer。
  一个回调，注册一次，没有窗口。
* **拿不到锁不等于可以写。** observer 的两次写入遇到 `OwnershipLockTimeout` 时
  **不写**——那恰恰是"successor 可能已经拥有这个目录"的情形，照写等于不检查归属就写进别人的运行。
  原先那一版在任何异常下都照写（理由是"观测是 best-effort"），这是唯一不能这么办的地方。
  不写之后 observer 继续活着（锁忙不是丢了目录的证据），但要**限频**：
  每次超时都会在所有权台账里留一行 `run_owner_lock_timeout`，而这个写者每 5 秒一拍，
  不限频一个卡住的持锁者能把台账刷满整次运行。所以一次超时之后静默一个 `lock_timeout_s` 再试。
  **代价说清楚**：这把成本压到"每次尝试一行、尝试之间隔一个上界"，
  **不是**"同一次故障只报一行"——那一行是在**取锁的地方**写的，observer 这边压不住。
  （代码里原先的注释写的是后者，而它用来去重的那个字段从来没被读过，现在字段删了、话也改了。）
  observer 的锁上界也来自运行配置（`RuntimeObserver(host, limits=...)`），不是写死的 30 秒。
* **observer 的两次写入都在所有权锁下决定**（`run_takeover.write_unless_taken_over`）：
  `control/monitor_runtime.json` 每 5 秒整份替换、`monitor_result.json` 收尾整份替换，
  **先查 `_disowned` 再 `os.replace` 是两步**，心跳落在那个间隙里仍然会往接管者目录里放一个文件。
  和 `write_if_owned` 的区别只有一条：**没有任何所有权记录的目录照写**
  （不是每个写入者都在认领之下——直接从任务包建的 Host、子运行的目录——
  让观测在这些情形里哑掉是更坏的错），只拒绝"盘上的记录确实是别人写的"这一种确定情形。
  被拒的 observer **自己 disown**，于是 tick 不依赖任何回调是否来得及注册就会停。
  收尾处不再先查 `lost` 再 `close`：写不写由 `close` 自己在锁下决定，被拒还会留一行
  `run_write_declined`，比什么都不留强。
* **失去目录要在阶段边界上停住**（`_require_directory` → `run_takeover.OwnershipLost`）。
  发现是心跳线程的事，动作是主路径的事：原先线程置上 `lost` 就结束，而 `src` 里没有任何地方读它，
  于是被接管的控制器照样接着建 Host、租卡、起 Agent 会话。现在七个边界各查一次：
  **准备任务包之前**、**verify_run_images 之前**、**建 Host 之前**、
  维护起来之后、观测起来之后、写启动记录之前、起 Agent 会话和 worker 租约之前。
  原先第一道查在 `start_maintenance()` 之后，也就是整个长窗口都跑完之后。
* **边界管不了它后面那一步的中途**，这一点要说实话。准备任务包、续跑拷权重可以跑几十分钟，
  在第 1 分钟被接管，要到这一步返回才会被发现：接管者的目录里**不会被继续写**，
  但这一步已经写进去的东西就在里面了。要在中途停，得由那一步自己做，而那是任务 setup 插件的代码。
  所以边界的摆法是**任意相邻两道之间不超过一个昂贵步骤**——把暴露面限住，不是消掉。
  （另外：心跳健康的运行不会被无 force 接管，所以走到这一步需要的前提是
  一次强制接管，或者心跳本身已经在失败。）
  丢了目录时 `runtime_failure.json` 也不写：那会把一份诊断落进别人的目录。
* `OwnershipLost` 在 `main` 里也要有个结构化的出口
  （`{"ok": false, "stop": "ownership_lost"}`，退出码 1）。它是 `RuntimeError`，
  不在 `main` 那个 `(ValueError, KeyError, TypeError, OSError)` 里，原先直接是一个裸 traceback。
  而这次运行的 `result.json` 已经被 `write_if_owned` 拒掉了，所以这一行就是它唯一的报告。
* 认领之后**立刻** `start_heartbeat`（见第 3 节），`release_ownership` 之前才停。
  `start_heartbeat` 本身抛异常时要把认领**交还**：认领了却不beat 是唯一没人能收拾的状态——
  记录看着像有人握着，而且永远不会自己过期。
* **代际链的顶层目录也要认领**（`_run_owned_chain`）。原先只有 `generations/gen<k>` 各自认领，
  而 `control/self_iteration/chain.json` 和链自己的 `control/result.json` 在顶层——
  对一条正在跑的链再启动一次或 `--resume`，`main` 的异常处理会把这两个文件换掉。
* **`control/result.json` 由运行自己在释放之前写**（`_run_from_config` / `_run_owned_chain` 的 `finally`），
  `main` 不再写它。`write_result` 是 `os.replace`，释放之后写就可能盖在接管者的结果上，
  而靠次序挡不住——`_run_from_config` 不是唯一调用方。
* 而且**"在自己的 `finally` 里"不等于"还握着目录"**：Agent 会话几个小时，中途心跳停了三个间隔
  就已经有接管者了。所以这次写入走 `run_takeover.write_if_owned`：
  **在同一把 flock 下先确认磁盘上的记录仍是本进程的，再写**——
  先查后写之间的那个空档，正好够接管者认领。写不下去时往所有权台账里追加一条
  `run_write_declined`（追加写，正是接管者和审计会去看的地方；只记在内存里会随进程一起消失）。
* 而且**锁里只放那一次 `os.replace`**。`derive_result` 要读 ledger、`monitor_result.json`、
  每一个 report target，这些原先全在锁里面——于是这个目录里其余所有所有权操作
  （每一次beat、每一次认领、每一次交还）都排在它后面，一个慢的文件系统能让
  "给一次已经结束的运行写总结"变成"把自己的心跳拖停"。
  现在 `run_result.stage_result` 在锁外面读和落临时文件，锁里只有一个系统调用。
  临时文件名里带随机后缀：**pid 不唯一**——同一个节点上两个 pid 命名空间里都可以有 pid 7，
  前任 `finally` 里的清理会删掉接管者刚落的那份，接管者的 `os.replace` 就失败了。
  **observer 收尾的那份也一样**：`monitor_result.json` 的临时文件原先是固定的
  `monitor_result.tmp`，两个同时收尾的控制器那就是同一个文件——被拒的那个在
  `_discard` 里把另一个刚落的那份删掉，于是运行自己的结论成了那个目录里唯一缺的东西。
  现在它跟 tick 的文件一样带 observer 自己的 episode（`uuid4`）。

### 这一层已知的债务

* **同 hostname、不同 pid 命名空间**：心跳过期之后**不要 force 就能接管**
  （判定走的是"心跳过期 + 同 host"那条），而那个前任可能还活着、还在写。
  这是存量风险，不是这几轮引入的；hostname 由部署固定、同镜像的每个 pod 都一样，
  所以今天没有任何可读的 id 能把"同机另一个 pod"和"本机重启后的自己"分开（见上文判定表那一节）。
  缓解只有两条现成的：拆除写入在锁下被拒，以及 teardown 一开始就停beat 让记录如实过期；
  真正的解法需要一个比 hostname 更细的"同一个控制器部署"标识，这一层拿不到。
* `host.close` / `setup.close` / episode 的 `outcome.json` 仍然不过所有权检查
  （现在挡住的是 `result.json`、`runtime_failure.json`、两个 monitor 文件）。
* **代际链的顶层在认领之前先查目录是否为空**。原先先认领再查，于是遇到一个已经有运行的目录时，
  这个控制器已经拥有了它——而拥有它正是现在允许它在抛 `ValueError` 的路上
  换掉那次运行的 `control/result.json` 的条件。
* **`heartbeat.stop()` 在整个 teardown 的最前面，第一句。** 心跳的意义是
  "这个运行**还在干活**的时候别让 successor 进来"；走到 teardown，活已经干完了，
  剩下的拆除写入**由所有权锁保护，不再由心跳保护**（`write_if_owned` /
  `write_unless_taken_over`）。继续beat 下去，一个卡在 join 里出不来的 teardown
  （评测设备、死 mount）会把记录一直刷新，而判定把"新鲜记录 + 活着的 pid"读成"干活中的控制器"——
  那个 run 目录就**永远没人能认领**，里面的收据跟着一起锁死。
  停在这里，记录只是过期，successor 走同机那条普通路就能接管。
  代价说清楚：teardown 期间 successor 可能在前任还在 drain 的时候启动；
  而会撞的那些写入现在都在锁下被拒，剩下的（`host.close` 的 ledger 追加、
  episode `outcome.json` 的排他创建）要么可交错要么盖不掉。
  **健康的 teardown 是几秒，远在过期窗口之内，所以这一步只在它要管的那种情况下才起作用。**
* **`run_control ownership` / `run_control disown`**：给运维的两个入口，命令行是
  `python -m multivac_rsi.inbound ownership <run_id>` 和
  `python -m multivac_rsi.inbound disown <run_id> --because "..."`（`--by` 默认当前账号）。
  只有 Python 接口的救援路径，等于让人在最坏的时刻现写脚本；
  强制接管那条**没有命令行**（`--force-takeover` 还在本文末尾"还没做的"里面），
  今天只能 Python 调用，而救证据并不需要它。
  `ownership` 只读，打印判定、心跳年龄、那个进程的 state 和 `wchan`、
  以及 `/proc/locks` 里 `owner.lock` 的持有者和排队者——因为"慢"和"卡死"只有人能分辨。
  `disown`（→ `run_takeover.disown_run`）**只交还目录、不启动任何东西**：
  `claim_ownership(force=True)` 是"拿走目录**并在里面起一个运行**"，
  而救一份证据不需要起任何东西。**会beat 的控制器不许手工交还**
  （`process_alive` / `heartbeat_fresh` 直接拒，让人去 `stop`；命令行把这次拒绝当作
  正常答案——一个 JSON 对象加非零退出码，不是 traceback）——
  "活着的控制器绝不会被判死"这条不变量对人也成立。
  谁、为什么、当时的判定全写进 owner 记录本身（`disowned_by` / `disowned_because` /
  `disowned_verdict`）而不只写台账：下一个读这个目录的人要能分清
  "控制器自己结束了"和"有人把它交还了"，而只有记录跟着运行走。
* `release_ownership` 在整个 `finally` 链的**最后，而且在自己的 `finally` 里**：
  目录要等到所有还会往里写的拆除动作（service、setup、monitor 的 close，episode 的 `outcome.json`）
  都做完才算放开，而且**其中任何一个抛异常也要放开**——不放开的话，下一个控制器会被一份
  进程已经不在的记录拦住。
  **停心跳和交还目录是两件事，各自一个 `try`**：原先它们在同一个 `try` 里，
  `heartbeat.stop()` 一抛就把交还一起吞掉，记录永远停在"有人握着"。
  （`Heartbeat.stop()` 自己也不再对一个没起来的线程 `join`——那会抛 `RuntimeError`。）
  放早了，接管者可能在前任还在写的时候启动，而前任的 `monitor_result.json` 会盖在接管者的结果上。
  **已经失去目录的时候，这两个 monitor 文件一个都不写**（`RuntimeObserver.disown`，
  以及锁下的 `write_unless_taken_over`）。
  其余的拆除写入（`host.close`、`setup.close`、episode 的 `outcome.json`）还没有过所有权检查。

### 2. 在册租约（`multivac_rsi.compute.held_leases`）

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
`reclaim_open_leases` 在控制器启动路径上**没有调用方**——第 2 层的 `--resume-run` 才是那里的调用点；
这一层只保证"磁盘上有东西可回收"，不自己在启动时回收。

**手动回收：`multivac-rsi-reclaim-leases RUN_DIR`**（`multivac_rsi.lease_reclaim`，2026-11-23 起）。
控制器被硬杀（`kill -9`、内存不足）之后由人来跑：

* 默认**只列**：每个在册租约的 lease id、backend、handle、角色、卡数、状态、记录了多久，
  以及这次运行的控制器现在是否还占着目录。列的东西就是到调度器上手工停作业要用的。
* `--release` 才动手：从 `control/run_config.json` 构造这次运行自己的 backend，
  交给 `reclaim_open_leases_detailed`，逐个租约打印 `released` 或 `NOT released: <原因>`，
  有没放掉的就以 1 退出。`--json` 给机器读。
* 三道闸：控制器还占着目录时一个也不放；只处理记录里 `run_id` 等于这个目录
  `task_spec.json` 的那些（别的记成 `belongs_to_another_run`，原样留着，不碰）；
  只有 backend 确认单元已停才算放掉。
* rjob（2026-11-23 起）：在册记录多带一个 `namespace`。`--release` 把记录里的作业名和
  命名空间**原样**交给 rjob backend（`adopt_recorded_unit`），由它 `rjob stop` 这一个名字，
  再用 `rjob get` 在同一命名空间里看到它停了才算放掉——第四道闸：只停这次运行记录里
  逐字出现的作业名，从不列作业、从不按前缀或模式匹配。不是这个适配器能起出来的名字、
  或者配了 `keep_job_on_destroy`，打印 `NOT released: adopt_refused`。
  这之前写的记录没有命名空间，打印 `NOT released: missing_namespace_cannot_stop_automatically`
  加 handle，交给人去停——不会谎称释放。别的不声明 `reclaims_foreign_units` 的 backend
  仍打印 `backend_cannot_reclaim_foreign_units`。

**回收不是复活**：这一层不复活租约，释放完让 successor 重新租。
"把活着的租约接回来"那条路（`Capabilities.retained_resources` / `attach_resource` /
`restore_persisted_lease` / `research_recovery=tracked`）在这棵树里**有 Protocol、有哈希链日志、
有 conformance 测试、有配置开关，但没有任何生产 backend 实现它**——按设计评审的决定，
它现在的状态是**未支持（只有 conformance stub）**，不要在正式运行的配置里选 `research_recovery=tracked`。
见 `docs/RESEARCH_OPERATION_RECOVERY.md`、`docs/TRACKED_COMPUTE_EXECUTIONS.md`。

### 3. 心跳线程（`run_takeover.start_heartbeat`）与维护 tick（`Host.start_maintenance`）

**两个线程，职责分开。**

心跳线程在 `claim_ownership` 之后**立刻**起，到 `release_ownership` 之前才停，
整个认领期间不留空窗。原先心跳挂在 Host 的维护线程上，于是只覆盖中段：
认领之后到 Host 建好之间（准备任务包、续跑拷权重、`verify_run_images`、建 Host）没有心跳，
而 `Host.close()` 第一件事就是停掉维护线程，于是整个收尾也没有心跳。
这两段都远超三个心跳间隔，**同一台机器上的另一个容器可以在这期间不加 force 接管一个活着的运行**。

* **起来不等于能beat**。`start_heartbeat` 在起线程之前先做**一次同步 beat**
  （`Heartbeat.first_beat`），失败就抛，两个调用点都会把认领交还。
  原先它只保证"线程起来了"：一个一拍都落不下的心跳（读不到身份、文件系统只读、
  锁被某个卡住的人占着）对主路径**完全不可见**——`failures` 在内存里，`src` 里没有任何读者——
  而盘上的戳停在认领那一刻、三个间隔后老化，于是**同机的 successor 不要 force
  就接管了一个活着、还在干活的运行**，正是这个线程被加进来要防的那件事。
* **自己的心跳停太久，是去看一眼的理由，不是停下来的理由。**
  `Heartbeat.unbeaten_past_takeover` 只负责提问，回答它的是
  `another_owner(run_dir)`——**盘上确实有别人写的记录**才抛 `OwnershipLost`。
  只按时钟停是更坏的一种失败：GPFS 抖动 90 秒，一个跑了 93 小时、没人跟它抢的运行会自杀；
  而且同一个 pid 命名空间里，这种情况下接管者本来也拿不走目录（判定把这个控制器读成活的）。
  `another_owner` 只在一个方向上说话：没有记录 / 记录是自己写的 / 记录读不出来，全是 False——
  这三种都不是"目录被拿走了"的证据。
* 一拍失败（读不到自己的身份、写不进去）就下一拍再试，**每次中断里每种失败记一次**：
  `failures` 里一条（那是整次运行见过的所有种类），
  **所有权台账里一条** `run_heartbeat_failed`，恢复以后再记一条 `run_heartbeat_recovered`
  （`after` 列的是这次中断里的那几种）。只记在内存里的话，
  "心跳其实一直在失败"这件事会随着那个报不出来的进程一起消失。
  按"整次运行每种一次"节流不是一回事：同一种失败的第二次中断只会写一条 `recovered`，
  前面没有任何 `failed`，台账里就成了"从没发生过的失败里恢复了"；
* 心跳返回 False（记录确实是别人的了）才 `lost` 置位、调一次 `on_lost`
  （控制器把它接到 `Host.on_ownership_lost`：记一条 ledger note 并停掉维护线程）然后结束——
  被接管的控制器不该再去动那些租约。

**心跳绝不能和 sweep 共用线程**：`sweep` 虽然遇到正忙的租约会跳过
（和 `state`、`monitor_snapshot` 的做法一致），它仍然可能卡在 backend 上，
而它卡住不能让心跳跟着停。

维护 tick（`Host.start_maintenance`）于是只做一件事：

* **`sweep(timeouts_only=True)`**：只管墙钟超时，**不碰空闲放卡**。
   `idle_gpu_release_s` 在这之前从来没有被执行过（`sweep` 没有调用方），而"空闲"现在是用
   `Session.run` 之间的间隔算的，它看不见正在跑的 `connect_exec` 或 tracked execution：
   一个训练命令跑了 20 分钟的 worker，和一个被遗弃的 worker，在这个指标下一模一样。
   把它挂到定时器上就会在命令中途杀掉活的工作。受影响的不是假设：
   严格角色表里 WORKER / DEPLOY 的默认就是 900 s，`ai4ai_dpo` 的 worker 也显式写着 `idle_gpu_release_s: 900`。
   等到"空闲"是从知道命令在跑的东西上量出来的，再谈把它交给 tick。
   显式调用方拿到的仍然是完整的 `sweep()`，那条路没有变。

tick 出错时 ledger 里记一条（只记第一次），不让线程悄悄死掉。

**默认不开**：`Host.create` 不会自己起线程，必须显式 `start_maintenance()`。
这样测试里那些"自己调 sweep 才应该发生"的断言不受影响，也不会给每个短命 Host 挂一个线程。
`Host.close()` 停掉它。

## 第 1 层：这个目录还剩下什么值钱的（`multivac_rsi.run_resumability`）

`inspect_run(run_dir, *, config=None, resume_running=False)` **只读、不跑任何东西**，
逐项（而不是整体）判定什么能续、什么得作废。动作是第 2 层的事。
之所以必须逐项：一次正式运行 39–93 小时、30 个评测尝试，
"这里面有东西不一致，重开吧"扔掉的是几天的真实测量。

判定 ∈ `ok` / `warn`（照说但不挡）/ `abandon`（这一块没了，其余能续）/ `blocked`（整个不可续，并点名是哪个文件）。

| facet | `blocked` 的理由 |
|---|---|
| `ownership` | **读不到的 `owner.json`**（`owner_record` 对"没有记录"和"读不出来"都答 None，`claim_ownership` 把这两件事分开，这里也必须分开——把第二种当第一种，正是活运行被人从控制器手里认领走的那条路）；还活着的控制器占着；**或者根本没有所有权记录**——这一层之前起的运行（包括此刻机器上那些）都没有，而从外面看不出它是活的还是死的（没有心跳可以过期，ledger 一小时没动既像长评测也像死掉的控制器），所以是人工判断。例外：运行自己写下了结论（`monitor_result.json`）就只 `warn` |
| `authority` | 没有 / 撕裂 / 自摘要不符：无法证明这个运行本来是什么 |
| `run_config` | 和冻结的 `control/run_config.json` 不一致：那是另一次运行 |
| `ledger` | 一行解析不了就整本拒（`Budget._load_existing`）。这里**真的跑一遍 `Budget.resume`**（只读，`record_start=False`）：解析得过不等于重放得过——charge 身份冲突、token 预留没有结算，都只在重放时才拒。**不做静默截断**：已 fsync 的一行就是花掉的卡时 |
| `storage` | `control/storage_release.json` 在：存储已释放 |
| `agent_context` | `.rsi/` 三件套缺失或是符号链接（`Host.create(resume=True)` 会拒） |
| `broker` | 状态文件撕裂 / schema 不符；**或者有一个接不回来的 reference 评测**——丢掉基线会改变门比的是什么，所以任何处置都不能作废它，继续需要重新绑定 reference，而那不是这里能做的决定 |
| `sealed_evaluation` | 只会 `blocked`：封存测量**不留 broker 状态**（它的回执树就是它的状态），中途死掉既接不回来也不能采信。判 `blocked` 而不是 `abandon`，因为 `abandon` 的意思是"这个运行可以不要这一块继续"，而它不能：`open_final` 只有两条路，留着状态就去接那个 handle（bridge 拒绝进行中的评测），不留状态目录又非空（"a fresh measurement would overwrite a sealed result"），两条都走不通，所以下游没有任何东西能对这个 `abandon` 做点什么。facet 里直接给出要人做的那一步（`SEALED_MANUAL_STEP`：把那几个回执目录挪开，再跑一次 final 协议）。**扫的是平台真写的路径**：`run_dir/final_evaluation`、`run_dir/report_targets/<name>/final_evaluation`（`open_final` 的 `receipt_root`）和 `run_dir/formal_evaluation`（`eval_levels.SEALED_LEVEL`）——原先扫 `heval`，而这三个没有一个在那底下，于是一份做了一半的封存测量被报成 OK |
| `held_leases` / `verdict_record` / `evidence` | 永不挡，只报（`evidence` 报的是撕裂的 `task_spec.json` / `monitor_trajectory.jsonl`——前者续跑时本来就整个重写，后者下一行就补上） |
| `chain` | 只会 `abandon`：最后一代 `generations[]` 里没有 `ok`，就是"起了没回来" |

每个 attempt 一行：

| disposition | 条件 | 含义 |
|---|---|---|
| `scored` | 在 broker 的 `_history` 里 | 终局，绝不重跑 |
| `trusted_receipt` | **broker 存了这次提交**，且自摘要、state schema、retained target 三样都对上、有 receipt | 采信；第 2 层据此 finalize，不跑评测（backend 自己还会再验一遍 receipt，那一关没过就落回 `orphaned`）。回执旁边有 `finalization_error.json` 时**仍然是这一档**，reason 换成 `..._and_finalization_already_refused`：Broker 不持久化 `finalized`，续跑会把这个候选接回来再 finalize 一次，从同一份回执得到同一个拒绝——没丢测量，也没有打分，但说它"已结算"等于说 Broker 不会再碰它，而 Broker 会 |
| `resumable_running` | 已保存，`state == "running"`，且 backend 声明 `resume_running` | 原样接回；树里只有 ai4ai DPO 声明过 |
| `orphaned` | 已保存，但既不可采信也接不回来（最常见：评测跑了一半控制器被杀） | 对同一候选重测一次 |
| `burned` | 有 claim 什么都没写下来；**或者回执自证通过但 broker 没有这次提交**——没有记录、没有候选摘要、没有分数，硬塞进去等于给一次没人提交过的尝试打分。证据留在盘上给人看，尝试作废，id 永久烧掉 |
| `settled` | 提交被拒，journal 里有 `submit_error` | 已经有答案了，没有要决定的，也没丢任何测量。**真正的三种拒绝原先都不写这一行**：`approve_method`、`review_behavior`、`_scan_objects` 是在那个记 `submit_error` 的 `try` **外面**抛的，于是它们只留下一个烧掉的 claim，而续跑按 journal 找拒绝，只能把这些 claim 判成 `burned`（要重做的活）。现在这三个在 try 里面 |

**配额不需要任何新机制，也故意不给**：`completed_attempts = len(_history) + reserved`，
所以一个没走到 `_complete_record` 的尝试从来没占过配额，它的重测占的正是它本该占的那一格。
而 `heval/attempt_claims/<id>/` 是独占 `mkdir`、**平台里没有任何地方删它**，
所以重测只能用新的派生 id，原 id 永久烧掉。

### 处置要落到磁盘：`heval/attempt_disposition.jsonl`

追加写 + fsync，schema `multivac_rsi.attempt_disposition.v1`，一次决定一行
（`attempt_id`、`disposition`、`reason`、`retry_attempt_id`、`decided_by`、`resume_seq`）。
两个原因它必须持久化：

* **broker 的孤立目录规则本来就拒掉了续跑要救的那种运行**：
  `evaluation_runs/` 下任何一个没有 saved identity 的目录就让整次 restore 失败，
  而控制器死在 `backend.evaluate` 建目录之后、下一次写状态之前，留下的正是这种目录。
  现在那条规则额外接受"处置记录说它已作废"的 id；
* **被写掉的已保存候选，恢复时不再去接回来**，也不占 reserved 名额。
  这是最常见的一种崩溃：`_submit_attempt` 在把候选交给评测器的那一刻就持久化了它，
  所以"评测跑了一半控制器被杀"留下的正是"已保存、仍在跑"，
  而 bridge 对 running 的恢复要求 backend 声明 `resume_running`——树里只有 `ai4ai_dpo_evaluation`
  声明它，而且只在它自己的选项选中时；声明了的那种会在上面被接回来，根本走不到这一支。
  接是接不回来的；为它拒掉整个会话等于拿另外 29 次尝试去赔一次。
  （一个 reference 评测接不回来则另当别论：那会改变门比的是什么，所以只能挡住，见 facet 表。）

  两处都把这些 id 放进 `_claimed_attempt_ids`：**id 仍然永久烧掉**，重测只能用新的派生 id；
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
