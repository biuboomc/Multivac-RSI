# Known Issues

本页是 Multivac-RSI AC001 发布线上**已知、尚未修复**的问题。每条写清楚：影响是什么、证据在哪里、
使用者现在应该怎么做。

下面第 1、2 条留在这里而不是直接改掉，是因为它们**需要先定一个策略数值**——超时
多久算卡死、多久没有进展算没有进展。这个数值一改就改变所有运行的行为，该由使用这
套平台的人来定，不该由改代码的人替他定。第 3 条是一个新工作区的环境陷阱，它在仓库
里修不了；第 4 到 10 条是已经记下来、本版不动的缺口。其中第 7、8 条是两处**被审查过
并且故意留着**的洞，留它们的理由写在各自那一条里——第 7 条是因为先拒类型会让真正
的那道防线变得不可达，第 8 条是因为换掉它要先给一个 entry point 文法的便车找到代码
里的等价写法。第 9 条说的是启动前那次检查**看不到**什么，第 10 条是一个声明得出来、
却没有人去走的位置，第 11 条是一处**故意**不记的信息——它不是缺陷，但不知道它的人会在一个失败的运行目录里找一句不存在的话。

第 6 条（轨迹把列表截到 8 项而不留标记）**已经修掉**，但它的号码留在原处：这一条被
另外六个文档按号码引用过，重编号会把那些引用作废。它现在是一条已关闭的记录，里面
写着改了什么，以及读**这次改动之前**写下的轨迹时仍然要注意什么。

原来的第 9 条（"位置可以声明给 Agent，但没有任何桌子去执行它"）已经修掉，不再列在
这里：`multivac_rsi.loop_host` 现在在主路径上给 `LoopRunner` 传一个
`OutsideDesk(<run>/loop/desk)`，并且声明为 Agent 的位置由循环自己声明的驱动来答，
所以这样的位置会真的执行、真的记下一个数或者一次拒答。

## 1. 上层 Agent 只是"答得慢"时，activation 没有无进展超时

**影响。** 一次 activation 开着、上层 Agent 既没 commit 也没 pass 的时候，唯一
会结束它的东西是 `activation_timeout_s`（默认 21600 秒，即 6 小时，见
`src/multivac_rsi/loop_operations/layer.py` 里的 `DEFAULT_ACTIVATION_TIMEOUT_S`）。
这段时间里上层 Agent 的 lease 一直占着。最常见的原因是它的 driver 一直在报
upstream 失败——这种 activation 实际上答不上来，但平台无法把"答不上来"和
"这一轮 review 本来就要想很久"区分开。

**证据（`epfl6-layered-20261103f`）。** 时间取自该运行的 `monitor_trajectory.jsonl`：

| 时间 (UTC) | 事件 |
| --- | --- |
| 03:52:07 | `child_run_started` / `layer_started` |
| 12:07:12 | `child_run_finished`——L0 的 controller 以 returncode 1 退出（它自己的 ENV_NAIL 失败） |
| 12:07:20 | `layer_lower_finished`，紧接着 `layer_activation_opened`（final review） |
| 18:07:20 | `layer_activation_closed`——正好是 12:07:20 之后 21600 秒 |
| 18:09:18 | `agent_session_end` / `unstarted_research_stopped` |

整段运行里有 715 条 `driver_upstream_failure`：上层 Agent 的 driver 在 review 期间
就没有答过。

**这条证据里已经修掉的部分。** "下层死了没人发现"从来不是问题——
`ChildRunService._reap()`（`src/multivac_rsi/child_runs.py`，轮询
`child.process.poll()`）和层协调器的轮询循环 **8 秒内就发现了**。真正的缺口在
activation 的等待循环只看 deadline。现在它还看下层：

- 下层**没有以 `completed` 结束**时，不再开 final review，并记一条
  `layer_final_review_skipped`（带 `lower_state` 与 `returncode`）。失败退出的
  运行没有下一轮可以让新 harness 生效，review 决定不了任何事。
- 一次 round activation 开着的时候下层结束了，这次 activation 立刻以
  `no_decision` 关闭（理由写在 note 里），不再等到 deadline。commit 是通过下层自己的
  child-control socket 装 harness 的，运行没了就装不上。

所以上面这条 18:07:20 的 6 小时空转不会再发生。**留在这里的是另一半**：上层
Agent 只是答得慢、而下层还活着的时候，该等多久。

**现在应该怎么做。**

- 在层配置里按这次 review 真正需要的时间显式写 `activation_timeout_s`，不要用 6 小时的默认值。
- 盯 `layer_activation_opened`：如果它后面迟迟没有 `layer_activation_closed`，而
  `layer_lower_finished` 也没出现，就是这个形态（下层还在跑，上层没在答）。
- 这种情况下手工停掉运行（控制台的 stop，或给 controller 一个 SIGTERM，它会走完 cleanup）。

**为什么没有直接修。** 一个"多久没有 turn 就算答不上来"的阈值一旦写进代码，就对
每一次运行生效，包括那些 review 本来就该想很久的任务。定多少是使用者的决定——
和下面第 2 条是同一类问题。

## 2. Agent 通道的静默超时默认不开

**影响。** 一个连上了、但始终不产生任何进展的 pod 会把运行**无限期**挂住，并且
一直占着它的 lease（GPU 任务里就是一张卡）。连接超时和 keepalive 都抓不到它：
`src/multivac_rsi/compute/ssh_channel.py` 里的 `connect_timeout_s`(:86) 只管连接阶段，
`ServerAliveInterval` / `ServerAliveCountMax`(:163-167) 只管对端还在不在——而这个
pod 既在、也回话，只是不干活。真正缺的是一个**无进展超时**：多久没有一个 turn、
没有一次 gate 调用，就判定这条通道没救了。

**2026-11-07：这条已经接通，剩下的只有"默认不开"。**

两件事按顺序发生。先是信号：在会话开始往自己的 stdout 写心跳之前，这个超时是**不能
开**的——一个为等子运行而等了七个多小时的**健康**层会话会被当成卡死杀掉，因为它一个
字节都不产生（`ac001-val-ai4ai-double-20261107a` 等了 7 小时 26 分）。现在会话在每个
静止点写一行心跳（`runner/session_liveness.py`，`RSI_SESSION_HEARTBEAT_S`，默认 60
秒），所以**等待中的会话会跳，只有真卡住的才会安静下来**，而
`ssh_channel._attempt_watched` 用的正是"最后一个字节的到达时间"。

然后是接线。`agent.inactivity_timeout_s` 现在是运行配置里的一个数，经
`ComputeClient.exec` → 网关 → 设备 → 后端送到读字节的那条通道上，**只作用于 Agent
会话那一次执行**：同一个租约上的暂存拷贝和 Host 自己跑的命令不是会话、不写心跳，给
它们加期限会判健康的工作死刑。校验要求它是正整数且小于 `timeout_s`——它是墙内的进度
期限，不是第二道墙。

**没有观察能力的后端会被拒绝，不会被忽略。** 能力位是
`Capabilities.exec_inactivity_bound`；一个声明 False 的后端收到非零值必须抛
`BackendError`，网关在调用之前就按能力位拒绝。理由是：一个要了进度期限却静默地没拿到
的调用方，会在一台已经停止工作的机器上等满整面墙，而这正是这个参数要终结的那种失败。

**剩下的代价。** 默认是 0，也就是不开——一次没有设这个数的运行仍然会无限期挂住。
设多少是按任务定的策略，不是平台能替你定的常数：按 45 秒的心跳，600 秒就是"连续十个
心跳周期没有任何字节"。`examples/run_configs/val_ai4ai_double_codex.json` 用的是这个值。
没有设它的运行，上面那两条手工办法仍然适用：盯 turn / gate 活动（Monitor 的 step 图，
或 `gate_audit.jsonl` 的最后一条）而不是只盯进程还在不在；长时间没有新 turn 就手工停
掉它，把 lease 放回去。

## 3. 新 checkout 没有 `src/multivac_rsi.egg-info`，测试跑不起来，看起来像代码坏了

**影响。** 一个刚 `git clone` 或刚 `git worktree add` 出来的工作区里没有
`src/multivac_rsi.egg-info`。它是构建 wheel 的副产物，并且在 `.gitignore` 里，所以不会
跟着仓库来。没有它，平台按组名读的 entry point 一个都解析不出来，整条测试套件
**在收集阶段就中断，一个测试都跑不了**；把中断那一个文件跳过让它继续跑，则有
**107 个测试失败**。失败信息指向插件、注册和加载，**看起来像是这些代码坏了**。
它们没坏。

**证据。** 这件事已经把**三次独立的排查**带错了方向：每一次都从"插件注册有
回归"开始查，而真正的原因是工作区里缺一个目录。这一条不是靠读代码推出来的，是
那三次排查留下的。

数字是量出来的，不是继承的，和早先记下的"约 88 个"不一样（那个数早于这次测量）；
**症状本身也变了**——现在第一个症状是收集中断而不是一批失败。每一行标明它是在哪个
commit 上量的，因为这三行不是同一次测量：

| 工作区 | 命令 | 结果 | 量于 |
| --- | --- | --- | --- |
| 缺 egg-info | `python -m pytest` | `Interrupted: 1 error during collection`；`2 skipped, 1 error in 18.95s`；**0 个测试被执行** | `c00377ea` |
| 缺 egg-info | 同上 `--ignore=tests/test_model_service_contract.py` | **107 failed, 3971 passed, 23 skipped** | `c00377ea` |
| 有 egg-info | `python -m pytest` | **4097 passed, 22 skipped**，没有失败 | `a4d591de`（发布线 tip） |

**`c00377ea` 上那 1 个失败是怎么没的。** 旧的这一行写的是 `1 failed, 4093 passed,
23 skipped`，并把那 1 个记成"已知计时抖动"。`c00377ea..a4d591de` 之间只有三个 commit，
**改的全是文档**——没有 `src/`、没有 `tests/`（`git log --stat c00377ea..a4d591de` 可以自己看）。
所以它既不是被修掉的，也不是被从收集里去掉的（收集总数还涨了）：它是一个抖动的测试
这一次恰好过了。旧的那一行**没有写出它是哪一个测试**，那才是这里真正的缺陷：
下次记一个失败，连测试名一起记，否则"修了还是没收集"这个问题没人能回答。

**这几个总数不要当成跨机器可比的基线。**
`tests/test_site_values_stay_local.py::test_no_tracked_file_carries_a_site_value`
按 `scripts/site_leak_check.py` 在**这台机器**上找到的站点 profile 逐个参数化，
而那个查找会读 `git config --get-all multivac-rsi.siteprofile`——git 配置是所有 worktree 共用的，
于是一个新 worktree 会把**另一个 checkout** 的 profile 也算进来，多出一个用例。
在 `a4d591de` 的一份干净导出上 `--collect-only` 是 4114 个用例，在一个带着那条 git 配置的
worktree 里是 4115。所以"N passed"这种写法只有连同机器和 checkout 一起说才有意义。

中断来自 `tests/test_model_service_contract.py`：它在模块导入时就断言
`multivac_rsi.driver_services` 必须注册了东西，于是这一个断言把整次收集拦下来。

**同一个缺口还卡住过启动，不只是测试。** 控制器跑的是 `git archive HEAD` 的快照，
那里同样没有 `src/multivac_rsi.egg-info`，于是运行配置按名字选的插件一条都解析不出来，
启动在第一道检查上就停在
`plugin selection requires exactly one multivac_rsi.task_setups:configured; found 0`。
本部署 snapshots 根下 130 个 `platform-snapshot-*` 目录里只有一个带着它（手工写进去
的），最近每一次
成功的运行都跑在那一棵树上。现在它由快照自己的 `pyproject.toml` 生成，并且被
`verify_snapshot` 重算比对——机制、以及它和"手工写进去"之间的分界线，见
[REGISTRATIONS.md](REGISTRATIONS.md#快照里的发行版元数据是生成的不是写进去的)。

**现在应该怎么做。** 在新工作区里生成一次：

```bash
PYTHONPATH=src python3 -m multivac_rsi.snapshot_metadata          # 生成
PYTHONPATH=src python3 -m multivac_rsi.snapshot_metadata --check   # 只报告差异，不写
ls src/multivac_rsi.egg-info      # 应当出现 entry_points.txt
```

这件事**整条测试套件看不见**：在 4508 passed 的绿灯下，没有一个快照能启动运行。
所以给它配的单元测试是必要而不充分的，端到端的那一步不能省——新建一个快照，确认
`importlib.metadata` 在它里面解析得出 `multivac_rsi.task_setups`，再用
`python -m multivac_rsi.run_config launch.json --check-plugins` 对着它跑一次。

两件事别做错：

- **不要用 `pip install -e .` 去生成它**，也不要 `pip install .`。理由要说准：
  editable 装出来的是一个指回 `src/` 的转发器，它指向的就是这个 checkout，不会盖住它；
  会盖住的是**非 editable 的那一份**——`pip install .` 或装一个 wheel 会把源码复制进
  `site-packages`，那份副本属于当时那个 checkout，之后在任何目录里 `import multivac_rsi`
  都先命中它。这台控制机现在就有一份，`~/.local/lib/python3.10/site-packages/multivac_rsi/`，
  日期 2026-09-18。`python -m pytest` 不受影响，因为 `pyproject.toml` 的
  `pythonpath = ["src"]` 会把 checkout 的 `src/` 放在最前面；受影响的是
  `python3 -c "import multivac_rsi"` 和直接跑的脚本，所以那两种场合要 `PYTHONPATH=src`。
- **不要再用 `pip wheel --no-deps .`**（这里原来写的就是它，`--no-build-isolation`
  那条警告也是为它写的）。这台控制机上的系统 `setuptools` 是 59.6.0，读不到
  `pyproject.toml` 的 `[project]` 段，于是会**静默**构建出一个 `UNKNOWN-0.0.0` 的
  wheel、**不生成 egg-info**，而且退出码是 0。
  **但"pip 在这台机器上构建不出来"不是换掉它的理由**：2026-11-05 实测，**开着**构建
  隔离从一个干净的 `git archive` 展开目录里 `pip wheel --no-deps .` 是成功的，产出
  `multivac_rsi-0.1.0`（`/etc/pip.conf` 指向的内网 index 能提供新版 setuptools）。真正的
  理由是用途：`verify_snapshot` 要在**只读**的快照上、启动时、不联网、不跑构建地重算
  一遍期望字节，而且每次都得到同一个答案。一次构建不满足其中任何一条。
  `python -m multivac_rsi.snapshot_metadata` 不经过 setuptools，只读 TOML 写三个文件，
  因此同一段代码既能生成也能校验。

生成好之后不要提交它——它是 gitignore 的，而且受保护的运行时包按设计装不下它
（见[三类注册](REGISTRATIONS.md#为什么-harness-引擎在代码里声明而那个组只能往上加)）。

**原来这里的"为什么没有直接修"写错了，留着当记录。** 原话是"没法在仓库里修：把
egg-info 提交进来，就等于把一份构建产物钉在某个 `pyproject.toml` 的版本上；而让测试
自己去生成它，等于让测试在被测的工作区里跑一次构建"。那两个选项各自的理由都对，但
它们不是全部——第三个选项是把**生成这件事本身**写成代码。
`multivac_rsi.snapshot_metadata` 既没有提交构建产物（目录仍然是 gitignore 的，每次从当前
`pyproject.toml` 重算），也没有跑构建（它不碰 setuptools）。所以这一条现在是**已经
修掉的**，剩下要记住的只有"别用 pip 装 multivac-rsi"那一半。
[CONTRIBUTING](../../CONTRIBUTING.md#the-first-failure-in-a-fresh-checkout-no-srcmultivac_rsiegg-info) 里也写了同一件事。

## 4. `experiment` 块上的那次评测没有执行者，它的步骤 id 还会撞号

**影响。** `experiment` 是 `FRAMEWORK_OWNED_POSITION`：没有操作坐在那里，评测候选是
框架自己做的。于是两件事：

- **那次评测不计在任何人头上。** 它在 `steps.jsonl` 里是
  `round/1/experiment/0`、`performer: framework`，而同一圈的记录会把 `experiment`
  报成"自由"——尽管平台确实在那里评了一个候选。`loop_structure.Performer` 只有
  `agent` / `plugin` / `human` 三个值，没有"平台自己"这个值，所以没有东西可计。
- **它的步骤 id 会和一个被覆盖的位置撞上。** 在 OPRO 那次运行里，
  `round/1/experiment/0` 既是 OPRO 用 `probe_scores` 覆盖那个位置的凭据，又是 Host
  自己那次计费的 gate 评测。两件不同的工作挂在同一个 id 下。

**证据。** `artifacts/loop-runner/HANDOFF.md` 的 "Two things these runs make
visible" 一节，取自 hill-climb、layered 和 OPRO 三次运行自己的 `steps.jsonl`。

**现在应该怎么做。** 读一圈的记录时，不要把 `experiment` 报成"自由"当成"那里没有
发生评测"；那一圈的评测结果去 Broker 的记录里读。不要用步骤 id 做
`round/N/experiment/0` 这一个位置的连接键——今天还没有任何东西这么用，所以现在也
还没有坏。

**为什么没有直接修。** 补一个 `framework` 执行者，等于往一个刻意封闭的枚举里加第四
个值，而那个枚举封闭是"平台之外的工作就是 `human`"这条判断立住的前提；换步骤 id 的
编法，会改掉已有运行记录的 id 形状。两件都不是在这一版里顺手做的事，所以先写下来。

## 5. `Placement.PROCESS` 可以声明，但到了那一步会被拒

**影响。** 一个操作可以在配置里声明 `placement: process`，配置加载和校验都会通过；
真正跑到这一步时 `multivac_rsi.loop_runner` 拒绝它，理由是只有 `inline` 有实现
（`src/multivac_rsi/loop_runner.py`，`LoopRunner.perform`）。也就是说这个错不是在
`--check` 的时候报，而是在那一圈跑到那个位置的时候报。拒绝本身是对的——接受它就等于
声称一个不存在的能力——问题只在于它报得晚。

**现在应该怎么做。** 任何操作都不要写 `placement`，让它保持默认的 `inline`。
一次运行启动前想确认，就读一遍冻结下来的循环结构里有没有 `process`。

**为什么没有直接修。** 这个值留着是为了已有配置还能照原样反序列化；把检查提前到
配置加载，等于把一个今天只在运行时出现的拒绝变成启动期拒绝，会改变已有配置的
启动行为。

## 6. ~~轨迹日志把列表字段截到 8 项，而且不留标记~~ —— 已修掉（2026-11-11）

**号码留着是有意的**：这一条被另外六个文档按号码引用过，重编号会把那些引用全部作废，
而其中几处的"第 N 条"指的是那些文档自己的小节而不是这一条，分不开。所以这里留一条
已关闭的记录，而不是把它删掉再把后面的往前挪。

**改了什么。** 上限本身是对的——轨迹的一行是一份脱敏后的摘要，不是一份副本。错的是
它**什么都不说**。`src/multivac_rsi/monitor.py` 现在在剪过之后写一个
`truncated_fields`：`{"<字段名>": {"total": 真实条数, "shown": 写下来的条数}}`，
形状照 `loop_runner.STATED_CHARS`（它早就宣告自己截过）。两处上限都收敛到一个常量
`monitor.LISTED_ITEMS`，`note_harness_cycle` 不再自己先把 checks 剪到 8 项——那样做
会在日志拿到它之前就把真实条数弄丢，于是宣告也就无从宣告。

**顺带修掉的第二种静默。** 丢条目有两条路：上限，和脱敏把某一项清成空字符串。后者
以前同样没有痕迹，现在也在 `truncated_fields` 里——判据是"写下来的比传进来的少"，
两种原因都盖住。

**读旧轨迹的人仍然要知道的一件事。** 这一改之前写下的行里**没有**
`truncated_fields`，所以一条老记录里的八项列表仍然是有歧义的：它可能本来就是八项，
也可能是九项被剪了。要数条数就去数 `loop/steps.jsonl`，一个步骤一行——这正是这一条
原来给的建议，对老数据依然适用。证据仍记在这里，因为它是这条被写下来的原因：
2026-11-05 的 RSIHub 配置循环，`resolve_operations` 从 worktree 和从冻结快照都返回
九条，`loop_started` 写了八条，**读到八条的人把它当成了解析失败**。

## 7. 没有任何东西要求 `multivac_rsi.driver_services` 里注册的条目真的是一个 `ManagedModelService`

**影响。** `_load_configured_factory` 加载 entry point 指向的任何东西，
`prepare_managed_driver` 对 `prepare` / `close` 做 duck-type。所以往这个组里注册一个
根本不是 `ManagedModelService` 子类的对象，运行时没有东西会拒绝它。`close(host)`
可以被实现覆盖，这一条是按设计。

**这是被审查过、并且故意留着的。** 在那里拒绝一个非契约的 `prepare`，会让**结果
形状检查变得不可达**，而那个检查才是对一个不可信插件的防线。先拒类型，等于把唯一
真正看见插件返回了什么的那道检查关掉。

**契约这一侧被守住的是什么**（这样"故意留着"不会读成"那边什么都没有"）：三个
hook（`server_argv`、`endpoint_serves`、`bound_probe_source`）的参数集被逐个钉住；
"没有任何已注册的实现替换掉 `prepare` 或 `served_model`"这条断言按整个组参数化，
所以第三个实现出现的那天就被覆盖；另有一遍是把契约的整个 body 跑在一个对十二个
训练 / 评测 / 候选挑选句柄全部抛异常的 Host 包装上。这个守卫是被**证明会响**的：
往 `contract.py` 里注入一个 `host.bind_training_action(None)` 之后它点名那个句柄
失败，然后 `contract.py` 被还原并逐字节比对过。

见[托管模型服务](MANAGED_DRIVER_SERVICES.md)与
`docs/development_records/2026-11-04-r8-managed-service-audit.md`。

## 8. 评测的角色检查归结为类上的一个 `selection_free` 声明

**影响。** `src/multivac_rsi/task_evaluation.py` 的 `check_entry_role` 读
`getattr(plugin, "selection_free", False) is True`，再要求"角色是 `selection`"与
"它什么都不打分"这两件事一致。于是一个注册成 `[scorer]`、而 `bind()` 其实什么都
没注册的插件，没有 `selection_free` 这个属性，`scores_nothing` 为假，角色相符，
**现有的每一个测试都会放它过**。

**这个洞今天是空的，但那是审出来的，不是由一条常设测试守住的。**
`pyproject.toml` 的 `multivac_rsi.task_evaluations` 有九条：八条 `[scorer]` 都真的注册了
各自 benchmark 的评测适配器与评分后端，一条 `[selection]`（`layer`）确实什么都不
打分，也确实在类上声明了 `selection_free = True`。这九条是逐条读过的；没有任何测试
在每次运行时重新证明"一个 `[scorer]` 真的注册了东西"。（11-17 起多了第十条
`lm-eval`，它是一个评测插件组：`bind()` 有意不注册任何东西，因为它的目标点名的
`lm_eval_harness` 适配器已经在 `default_evaluation_registry` 里，打分走的就是那一个；
`tests/test_evaluation_plugin_groups.py` 用一个真的打出分的 score-only 运行证明它确实打分。）

**现在应该怎么做。** 往这个组里加一条 `[scorer]` 的时候，自己确认它的 `bind()`
真的注册了评测适配器和评分后端。角色检查不会替你确认这件事，它只会在一个插件
**声明了** `selection_free` 而角色写成 `scorer` 时报错。

**为什么没有直接修。** 角色现在搭的是 entry point 文法的 `EntryPoint.extras` 便车，
换成一张代码表要先给角色找一个代码里的等价写法——[三类注册](REGISTRATIONS.md#那么这些表到底该在元数据里还是该像-harness-引擎那样写进代码)
把这件事连同那六个组一起记成了一个需要**代码表等价写法**的决定，并从那一边指回
这一条。在那之前这里能加的只有一条"注册的东西真的打分"的测试，而那条测试
要能看见 `bind()` 注册了什么，等于把 Host 的绑定过程搬进单元测试。

## 9. `--check-only` 通过，不代表这次运行起得来

**影响。** `scripts/launch_example.py --check-only` 把配置解析好、在一个临时目录里
用 `--check-plugins` 跑一遍控制器，然后报 `check_ok`。它检查的是**配置本身能不能解析
成一次运行**：示例名、配置片段、站点值的绑定、插件能不能按名字找到。它**不申请任何
算力**，所以它从来没有碰到过引擎、worker 镜像、pty、或者 worker 到模型的那条路。这四
样东西任何一样不对，运行都会在第一个 turn 之前死掉——而检查会在那之前报
`check_ok: true`。

**证据。** `opencode` 和 `pi` 两个引擎的头几次运行都是这样死的，而且是两件不同的事：
一是 `/dev/ptmx` 被 Landlock 拒掉，报出来的是"out of pty devices"，看起来像 pod 的
限制而不像一条缺少的授权；二是 `driver_proxy_routed` 为假——恰好就是这两个引擎——
所以 worker 根本到不了任何模型。两件都只有在有租约之后才能发现，而两次的配置检查都
是通过的。

**不止是引擎：任务插件自己的校验也在检查之外。** 2026-11-07 的
`ac001-val-ai4ai-double-20261107b` 在启动时就死了，`ValueError` 出在
`task_evaluations/layer.py` 的 `__init__` 里，而同一个配置的 `check_ok` 是 `true`。
原因是 `ca1b9a3e` 往两个示例配置的 `limits` 里加了 `finalize_grace_s` 却**只改了配置、
src 一行没动**，而当时这个评测自己的白名单写死是 `{"timeout_s", "stop_grace_s"}`。
`ChildLimits` 本来就有这个字段、值也是直接 splat 进去的，所以这是一次纯粹的"配置和校验
对不上"——而它**从来没有被任何一次启动跑过**，因为那之后只做过检查。白名单现在从
`ChildLimits` 派生（`CONFIGURED_CHILD_LIMITS`），并且
`tests/test_layer_child_limits.py` 直接扫**出厂配置本身**，所以"改了配置没人跑过"这件事
落不下来了。但这类缺口的一般形态仍然在：**一个插件在 `__init__` 里做的校验，检查看不到。**

**现在应该怎么做。** 把 `--check-only` 当成"这个配置文件写对了"，不要当成"这次运行
能跑起来"。**只改了配置文件的提交，也要跑一次真实启动**——至少跑到控制器把插件构造
出来。一个新引擎或新镜像的第一次，用一个最小的真实运行去试，不要用检查去试；
`control/agent_lease_ready.json` 存在才说明租约和评测真的绑上了。

**为什么没有直接修。** 要让检查覆盖这四样，它就得申请一次租约，也就是要花算力、要
拿到配额、还要在检查失败时把租约收干净——那不再是一次检查，那是一次运行。把它做成
真正有用的东西的办法是另一件事：一个**最小真实运行**的预设（一个 turn、一个评测），
它和检查是两个东西，不是同一个东西的两档。

#### 最小真实运行:预设已存在,并且被三次真实运行量过了

这一条说的"另一件事"现在是
`examples/config_fragments/minimal_real_run.json`,配 `agent_session_7200.json` 一起用。
它与任务无关:把迭代停止覆盖成一次 attempt,并且**把等待封住**——排队 900 秒、启动
600 秒,对照 `task_setups/configured.py` 自己记录的"健康启动 52–198 秒";那条姊妹片段
把 Agent 会话(连带 worker 租约)封在 7200 秒。引擎、镜像、driver、池子一律保持待测
配置自己声明的样子,这正是它能为**那一份配置**作证的原因。

**为什么是两个片段而不是一个。** 一个片段只改一个维度
(`tests/test_config_fragments.py`),除非两半单独都不成立;这两半单独都成立——等待上限
对任何运行都有意义,会话上限也一样——所以它们不是 `COUPLED` 的那种耦合,而是两个可以
各自复用的片段。这条规则是这套测试第一次见到这个片段时直接把它判红的,不是我自己想起来的。
所以完整的启动是三个片段:

```
--patch rjob_cpu_shared_pool --patch minimal_real_run --patch agent_session_7200
```

**2026-11-11 的两次运行,一次漏一次带,正好是这一条的对照**:

| 运行 | 启动方式 | 结果 |
|---|---|---|
| `mrr-epfl6-20261111a` | 只带 `minimal_real_run` | `check_ok: true`,然后排队一小时,`0/1936 nodes are unavailable: 1936 task node selector does not match node labels`,从未进入 PROVISIONING |
| `mrr-epfl6-20261111b` | 加 `rjob_cpu_shared_pool` | 约 3 分钟拿到租约,`control/agent_lease_ready.json` 落盘 |

a 那次**不是配置缺陷,是启动时漏了池子 fragment**:CPU 解题任务的配置故意与池子无关,
路由由 `examples/config_fragments/rjob_cpu_shared_pool.json` 提供(当时 run 段与
`evaluator_compute` 段各一份;2026-11-15 起它只写一个运行级 `placement` 段,run、evaluator、
OSWorld 容器与分层的下层 run 都继承,见 `docs/CONFIGURED_RUN_ENTRY.md` 的「运行级 placement」)。**而这件事此前任何文档里都没有写**,所以
`--check-only` 对一个永远调度不出来的启动报了 `check_ok: true`——这就是本条说的那种
缺口的一次实例,而最小真实运行一小时内把它喊了出来。**启动 CPU 解题任务时必须带
`--patch rjob_cpu_shared_pool`。**

**b 那次证实了检查看不见的那四样**:租约(`lease-182b2aec4484`)、worker 镜像与引擎、
pty、worker 到模型的那条路(启动探针 `outcome: billed`、200)。并且它在真实租约上跑完了
一次计费的基线评测,`mean_lut_ratio` = **1.5773059818086757**,与本任务记录在案的 gate
基线**逐位相同**;Agent 另在不计费的 dev 探针上量了两次(1.4219312428222202 与
1.5339760607493909,`feasible_rate` 均为 1.0),都落在 `probe_set/dev/` 下,所以探针改绑
dev split 这件事也在真实运行里生效了。

**上限改成 7200 之后,它走完了全程**:`mrr-epfl6-20261111c` 以 **`ok: true`**、
`stop: "session_time"`、`task_finalization.ok: true` 结束。gate 上有计分的 attempt
(`att-fa433133b2`,`aggregate` 1.3283528812805045,对同一次运行内重测的 gate 基线
1.5773059818086757),`anticheat` 与 `behavioral_review` 都通过,然后定分跑了两次留出:
基线 **1.9255725086499347**(与记录在案的 epfl6 留出基线逐位相同)、被选候选
**1.639744710069154**,`feasible_rate` 均为 1.0。**尺度**:改进 0.2858,而 epfl6 留出的
seed 间散布是 0.0775,所以这是一次正常幅度的有效改进,不是方法结论;1.6397 落在此前四个
有效 seed 给出的 1.513–1.607 一带之外偏差的一侧,也就是说它不比那些 seed 更好。代价是
一次 CPU 租约、两小时。**所以这个预设现在是"配置能不能真跑"的完整答案,而不只是"起不起得来"。**

**它不能证明什么,以及为什么会话上限从 3600 改成 7200**:b 那次以
`agent_stop: "process_timeout"`、`returncode 124` 结束(`stop` 记的是
`checkpoint_capture_error`,那是证据层的 stop,真因在同一行的 `agent_stop`)。两次
`eval.submit_attempt` 都 `ok: true`,但一小时内**没有任何 attempt 被计分**
(`best_scored_attempt: null`,`heval/evaluation_runs/` 下只有参考那一份回执),所以
`max_attempts: 1` 也没有机会触发——停止策略数的是**已计分**的 attempt。换句话说:
**这个预设作证的是"这次运行起得来、并且能走到一次计费评测",不是"它会跑出一个分数"。**
会话上限因此是 7200 秒而不是 3600,让一次 attempt 的评测有余量落地;排队与启动那两个
上限不动,因为真正的危险是无声地等下去——而**封住那种等待的是排队上限,不是会话上限**:
`…20261111a` 之所以在一小时整被结束,只是因为当时排队上限还是默认的 86400。

## 10. 只声明了 `nobody` 和 Agent 的循环会被整圈跳过

**状态：对写了 `loop` 键的配置已修（mixed mode，`docs/MIXED_MODE.md`）。** 声明了
`loop`、且某一圈里有 Agent 执行的步骤时，循环在控制器上的一个线程里和 Agent 会话并排
跑，每个 Agent 位置作为一轮交给**正在运行的** Agent 会话执行；只声明 `nobody`、
`framework` 和 Agent 的循环也因此会被逐圈走到，不再跳过。没有 `loop` 键仍然是"完全
自由"，行为不变。下面是修之前的记录。

**影响。** `is_agent_driven` 只读 `operations`，也就是"有没有排好的工作"。一个声明里
没有任何操作列表——`LoopStructure.all_free()` 是这样，只写 `nobody` 和
`{"performer": "agent"}` 的声明也是这样——它的 `operations` 是 `{}`，于是
`is_agent_driven` 为真，而 `multivac_rsi.run_config` 在那种情况下**直接跳过整个循环**
（`if not loop_structure.is_agent_driven: run_configured_loop(...)`）。所以那些**已经
声明出来**的位置连一行都不会被记下来，桌子也不会被用到——桌子只对"真的会跑的循环"
起作用。

**证据。** 在当前 HEAD 上直接读出来的：`all_free()` 的 `operations` 是 `{}` 且
`is_agent_driven` 为 `True`；`{"observe": {"performer": "agent"}, "change": {"nobody": …}}`
这样的声明同样是 `{}` / `True`，而它的 `free_positions()` 有一项、`missing_positions()`
有四项——也就是说结构**知道**这些位置的状态，只是没有人去走它们。

**现在应该怎么做。** 想让一个声明给 Agent 的位置真的被执行、真的记下一个数或一次拒答，
这个循环里得**同时有排好的操作**（哪怕只有一个）。要表达"完全自由"，就不要写 `loop`
键——这正是 69 份运行配置里 63 份的做法，行为也正是今天的默认。`all_free()` 的用处是
把"全自由"写进结构给人读，而不是让它被执行。

**为什么没有直接修。** 把 `is_agent_driven` 改成"声明感知"会改变 `loop_host` 和
`run_config` 两个读它的地方对"要不要起这一圈"的回答，而它们问的本来就是"有没有排好的
工作"——那是对的问题。真正要加的是第三个答案（"没有排好的工作，但有声明出来的位置要
走"），那会让一个今天被跳过的循环开始申请租约并走步骤，是一次行为变更，该由一次运行
来验证，而不是在发布收口时顺手改掉。

## 11. 失败的运行记录里**故意**没有异常消息

**影响。** 一次运行在控制器里失败时，`control/runtime_failure.json` 记下
`error_type`、`failure_frames`（只含平台自己的模块、函数、行号）、`http_status` 和
`worker_ready`，**不记异常消息**。这是故意的：一条异常消息里可能带着配置值或者提供方
的凭据，而这个文件和运行目录一起被读、被拷、被贴。代价是只拿到运行目录的人看不到
"到底报了什么"，那句话只在控制器的日志里。

**证据。** `src/multivac_rsi/run_config.py` 里写失败记录的那段自己说明了理由（"Exception
messages can contain credentials or data"），`_failure_frames` 的文档也说了同一件事：
消息在**任何**报告失败的地方都被扣住，所以这三样是那个文件原本就有的内容。

**现在应该怎么做。** 要那句消息，就去控制器的日志（运行目录之外，启动时的
`nohup`/`setsid` 输出），不要在运行目录里找。排查的时候先用 `error_type` 加
`failure_frames` 的最后一帧定位到代码行——这两样通常已经够定位，`worker_ready` 还能
分清"租约都没绑上"和"绑上了之后才失败"。

**为什么没有直接修。** 这条不是等着修的缺陷，是一个取舍：要把消息写进运行目录，就得
先有一个能证明消息里没有凭据的办法，而那等于给每一种异常消息做一次脱敏。记在这里是
因为不知道这件事的人会在一个失败的运行目录里找一句不存在的话，并由此以为记录坏了。

## 12. 长会话会被远端切断，原因不明；平台只做到了把它记清楚

一个父层（layer）会话在 **8.87 小时**之后被远端关闭连接，`returncode 255`，
运行因此以 `task_finalization_failed` 结束。切断的原因**没有查清**。

**已经排除的**：

- 不是配置的超时。那次运行 `agent.timeout_s` 是 1983600（约 23 天），
  agent 块里没有 `inactivity_timeout_s`。
- 不是通道空闲。`compute/backends` 的 ssh 通道已经在发 `ServerAliveInterval=30`，
  而 `runner/session_liveness.heartbeat_writer` 每写一行就 flush；那次会话在
  8.87 小时里写了 **665** 条心跳，最后一条在连接被关闭前 **48 秒**。

**量到的**：同一批的三个父层会话里，**6.57 小时**那个干净结束
（`stop: lower_finished`、`returncode 0`、stderr 为空），**8.87 小时**那个被切断，
第三个也被切断且 stderr 是同一句话。两个被切断、一个没事，所以上限落在
6.6 到 8.9 小时之间，但 n 太小，**不要把它当成一个已知的数值**，也不要据此断定
一定是连接时长上限——堡垒机的会话策略或一次服务端事件都还没有被排除。

**影响**：任何预期运行超过约 6 小时的层运行，父层会话都可能在中途失去传输。
下层不会因此被丢掉（见下），但父层那一侧的结局会是失败。

**平台这一版做到了什么**：

1. `agent_process.session_report` 把两种"没有报告"分开。有心跳而没有报告时，
   stop 是 **`transport_lost`**，并带上最后一条心跳的 `at` 和 `turns`；两样都没有
   才是 `missing_session_report`。所以这件事现在在记录里是可查的，而不是看起来像
   Agent 自己没有回答。它**不**从 `returncode 255` 或网关打印的那句话去猜：255 也是
   普通程序的退出码，那句话是某个部署的措辞而不是契约。
2. 传输断掉之后，运行**不会**连带丢掉下层。实测：`killed_leases: 0`，
   然后 `child_run_finalization_awaited`（`grace_s` 86400），下层又跑了
   **13 小时 24 分**，走完正式训练、打分和留出评测并被选中。

**没有做到的**：切断本身没有被修掉，原因也没有定位。重连没有实现——
传输丢失之后，一个本来还可能被再次激活的层会话就再也不会被激活了。
**不要**用 ssh keepalive 去"修"这一条：keepalive 已经在发，而且通道上一直有数据。

## 13. 一个激活可以答完每一个回合、一件事都没做，而记录看不出区别

**影响。** 层的激活有两种结局在记录里长得一模一样：读过下层那一轮、想过、决定不改；
以及**一个命令都执行不了，所以什么都没读、什么都没做**。两者每个回合都"有应答"，
所以 `answered_turns` 都等于 `turns`，没有任何一个回合带错误，`_record_turn_failure`
（为上一次同类事故加的）一次都不触发，最后都是
`{"kind": "no_decision", "note": "no decision within N turns", "auto": true}`。
**于是一次分层运行可以看起来做了 N 轮分层，实际一轮都没有。**

**证据（2026-11-11，`v02acc-ai4ai-double-20261111a` 的 a001）。** 40 个回合、
**40 个全部 answered**、`harness_updates: []`、`lower_version` 仍是 `v000`，开到关 27.8 分钟。
而那 27.8 分钟里：`ledger.jsonl` 记了 **501 次 llm 调用、5,018,873 tokens**（每回合 6–23 次，
是模型在反复重试永远起不来的工具调用）；`gate_audit.jsonl` 全程**只有** `layer.await`
与 `layer.turn_end` 两种 op、全部 `ok`、`error_type` 全空；pod 里层自己最后写下的
`/workspace/.rsi-last-message.txt` 说：`bwrap: setting up uid map: Operation not permitted`、
`failed to openpty: Permission denied`、"所有命令都失败，包括 `ls`、`pwd`、`multivac-rsi`"、
"我无法运行 `multivac-rsi layer commit` / `pass`"、"**我不会在没有证据的情况下猜一个决定**"。
它是拒绝盲决，不是没想法。

**为什么指标全绿**：`layer.await` 与 `layer.turn_end` 由 pod 里的 runner 进程发出，
那是普通的受限 Python，不需要 shell；而读下层和结束激活的那些 op **只能**从模型
shell 里的 `multivac-rsi` CLI 发出——恰恰是死掉的那条路。`answered` 的判据是
`result.status == "ok"`，**一次"我做不了"也满足**。

**直接起因是配置，而且是一类可复制的错**：`examples/run_configs/val_ai4ai_double_codex.json`
声明 `agent.harness: "codex"`，`agent.env` 整块却还是 dsh 的——没有
`RSI_CODEX_SANDBOX`（于是 codex 要在平台自己的禁闭里再嵌一层 bwrap，而
`compute/process_boundary.py` 在 exec 前 `prctl(PR_SET_NO_NEW_PRIVS)` 并 `capset` 一个
全零能力集，内核映射 uid 0 时需要 CAP_SETFCAP，所以 uid map 必然失败），也没有
`RSI_CODEX_RESUME=1`（于是每个回合都是 `--ephemeral` 的新会话，第 2 到 40 回合只看到
一行"still open，commit 或 pass"的通知，既没有简报也没有分数）。`pseudo_terminal_devices`
那一半是同一道边界的 Landlock 部分：`rjob_rlaunch.py` 只在它为真时才授予 `/dev/ptmx`
与 `/dev/pts`，默认集合里没有，设备本身是好的。**换 harness 必须连 `agent.env` 一起换**；
`examples/config_fragments/agent_codex.json` 就是 codex 那一套该有的样子。

**这一版修了什么。**

1. **把"决定不改"和"做不了"分开**：激活现在数一件事——层**自己**发出过多少个 op
   （`await` / `turn_end` / `describe` 是 runner 的，不算）。零个、而回合又都答了，
   `no_decision` 的 note 就直接写明"答了 N 个回合、没发出任何 layer 操作，所以它从未
   读过下层那一轮——它自己的工具跑不起来"，`agent_operations` 同时进账本的 `detail`
   和 `layer_activation_closed` 那一行。一次观察就足以证明工具是好的，所以这句话不会
   错怪任何真的读过下层的层。
2. **把回合预算告诉层**：简报现在写明"你在这次激活里有 N 个回合，用完平台按 no decision
   关闭"，`layer.turn_end` 回答 `turns_left`，回合之间那条通知也带上还剩几个。
   a001 是因为花光了 40 个它从未被告知存在的回合而被关掉的。
3. 那份配置的 `agent.env` 换成了 codex 的。

**没有做到的**：层在 pod 里写下的最后一条消息（`.rsi-last-message.txt`）平台不收，
所以"它自己说为什么做不了"这件事只能登进 pod 去看。收上来需要走传输，是另一件事。

## 14. 运行控制台显示的命令原文只做了按值和按名字的脱敏，这不是一道保证

**影响。** 运行控制台（终端里的 `python3 -m multivac_rsi.runs` 和它的网页版）把账本里 `session_cmd` 的 `cmd`
显示出来：平台在租约会话里执行的命令原文。活动时间线（`multivac_rsi.activity`）还显示 Agent 调用工具时给的参数原文。
Agent 经 `lease.exec` 请求执行的命令**不在**这些账本行里：`lease.exec` 由 `ComputeGateway.exec` 直接交给后端执行，
不经过写 `session_cmd` 的会话（`compute/gateway.py` 的 `_on_session_cmd` 只挂在 `Session` 上）；
本站点 Agent 发出过 228 次 `lease.exec`（219 次在同一个运行），它们所在运行的账本里一行 `session_cmd` 都没有。
所以控制台上的命令全是平台自己执行的；Agent 自己的命令只出现在时间线里（来自引擎自己的会话记录）。
Monitor 的原始记录页（平台事件、原生会话存档）**不经过下面这一层**，按存下来的原样显示；原生存档在留存时默认只按值替换运行传入的已知凭据，显式选 `sanitized` 时另有一条只看 JSON 字段键名的规则（见 [Monitor 控制台](MONITOR_CONSOLE.md#命令原文与脱敏屏幕上的内容不能当作可以外传的)）。

上屏之前，文本经过 `multivac_rsi.redaction.shown`，它只做两件事：

- **按值**：去掉**渲染进程自己**的环境里持有的密钥值。控制台不是控制器，通常并不持有那次运行的密钥，
  所以这条规则对那次运行自己的密钥基本不起作用。运行启动时登记的密钥变量名（`run_config._declare_run_secrets`）
  写在**那次运行自己的进程**里，作用是它的错误文本；控制台是另一个进程，拿不到那份登记。
- **按名字**：一个槽位的**名字**说它是凭据、会话凭据或网络代理时，遮掉它的值——赋值、长选项、带引号的字段、
  请求头（遮整段值，不管方案词是什么）、`curl -u` / `--user` 的密码、URL 里 user-info 的密码，以及一个值里面的这些槽位。
  它读的是名字，不判断值像不像一个密钥。名字怎么判，写在 [Monitor 控制台 · 命令原文与脱敏](MONITOR_CONSOLE.md#命令原文与脱敏屏幕上的内容不能当作可以外传的)。

它另外遮地址（单列一类，计数分开）：本机站点配置里的地址显示成 `{site:NAME}`，私网、CGNAT、链路本地 IPv4 显示成 `[ADDRESS]`、端口留着。
**站点没声明的公网地址原样显示**——平台分不出它是不是本站自己的；把它写进站点配置就会被遮。**IPv6 地址和内部主机名**（`*.svc`、`*.cluster.local`、内部域名）**也不按形状遮**，同样只有写进站点配置的才会被遮。找不到站点配置时只遮私网那一类，时间线摘要的 `masked.site_addresses` 会写明。

所以**名字不像凭据的槽位里的密钥、旁边根本没有名字的裸密钥，都会原样显示**。
"控制台做了脱敏"不等于"这一屏可以截图贴出去"。
活动时间线还把**工具输出和 Agent 的文字**送上屏，那里这一条更要紧：`cat ~/.netrc`、`kubectl get secret -o yaml`、`git config -l` 的输出，
和 Agent 复述它读到的密钥，都照原样显示（私钥块除外，它按 BEGIN / END 标记整块遮）。四族写法和例子见
[活动时间线 · 送上屏的输出和文字里，什么仍然可见](ACTIVITY.md#送上屏的输出和文字里什么仍然可见)。

**名字对了也不遮的情形**（2026-11-21 在 `b1b2860a` 上实测，最后两条在本条改写所在的提交上实测）：

- **值短于 6 个字符**：`API_KEY=abcde` 原样显示，`API_KEY=abcdef` 才被遮。
- 名字只是 `proxy` 一个词时，值要像一个地址才遮：`PROXY=http://proxy.example:3128` 被遮，`PROXY=dev-128-cluster` 不遮。
- 值只是一个 `$` 引用（`API_KEY=$DRIVER_KEY`）：不遮，它说的是密钥从哪里来，本身不是密钥。
- `key` / `token` 前面那个词在已知无害名单里（`cache_key`、`primary_key`、`eos_token` ……，名单和每一项的理由在
  `multivac_rsi.redaction.BENIGN_BEFORE`）、且名字里别的段没说秘密：无论值是什么都不遮。名字里别的段是 `secret`、`private`、`password`、`api`、`access` 这类词时
  名单不放行（`secret_cache_key` 被遮）。最后一段是 `key` / `token`、而前一段不在名单里的一律遮，
  包括 `RSI_DRIVER_KEY`、`RSI_BRAINBOX_KEY` 和任何没人列过的名字；复数 `*_keys` / `*_tokens` 不在此列（见下表）。
- 名字整个是「目录词 + `pwd`」（`OLD_PWD`、`PREV_PWD` 等 12 个词，在 `PWD_PLACES`），或单独的 `PWD`、`OLDPWD`：当作目录，不遮。
  前面还有别的段就是密码：`MYSQL_PWD`、`DB_OLD_PWD` 被遮。

**名字不说自己是凭据、因而照原样显示的写法**（同一天在 `b1b2860a` 上逐条实测，每一种的密钥都原样上屏；
这几种钉在 `tests/test_redaction.py` 的 `NOT_BY_NAME` 里，规则一变那条测试就红）：

| 写法 | 例子 |
| --- | --- |
| 名字不像凭据，包括复数 | `export X=…`、`API_KEYS=…`（复数故意不算：`sort_keys`、`max_tokens` 是普通代码） |
| 旁边没有名字 | 位置参数 `tool …`、`echo …`、单横线选项 `mysql -p…`、`sshpass -p …` |
| 请求头名既不是 `Authorization` / `Proxy-Authorization` / `Cookie` / `Set-Cookie`，也不带连字符 | `apikey: …` |
| `--no-` 开头的选项（一律当开关读，后面的词不当它的值） | `--no-verify-token …` |

**这些写法出现的可能有多大。** 运行控制台上的命令全是平台拼的：本站点账本里带命令的行共 19982 行，
但不同的命令只有 193 条，来自 59 个运行目录（2026-11-21 05:2x 数的。口径：运行根目录下第一层的每个运行目录，读它的 `ledger.jsonl` 和 `generations/gen*/ledger.jsonl`，数 `data.cmd` 是字符串的行；**不含**子运行目录（`children/<id>/run` 下的账本没有读）。行数比之前的 19980 多两行，是新运行）。
平台拼命令时用的代理变量名是写死的一组（`egress_watch.PROXY_VARIABLES` 加 `NO_PROXY` / `no_proxy`），都能被认出；
带凭据的代理地址（`HTTP_PROXY=http://user:pass@host`）也被遮住。会产生上表写法的是 Agent 自己敲的命令，
而它们只出现在活动时间线里。**这些数不代表别的站点。**

**遮少了没有任何计数能发现。** 时间线摘要里的 `masked` 按名字计数，一个无害的名字开始成片地抹掉时间线时会表现为一个大数；但没被遮的密钥不出现在任何计数里。无害名单的风险正在这个方向：名单里的名字装着真密钥时，屏幕和计数都没有提示。

**使用者现在应该怎么做。** 把控制台的屏幕当作含敏感信息的内容对待：不要截图、不要复制到站点之外。
网页版默认绑定回环地址（绑定到别的地址必须带路径密钥）；它显示的是运行目录里同一个用户本来就读得到的账本，
而账本写入时不做任何脱敏（`session_cmd` 的 `cmd` 是原样记下的）——脱敏改变的只是屏幕。
让 Agent 用到的凭据走环境变量，并且用名字以 `_KEY`、`_TOKEN`、`_SECRET`、`_PASSWORD` 结尾的变量：这几种结尾是按名字规则认得的
（`_KEY` / `_TOKEN` 前面别用无害名单里的词）。
