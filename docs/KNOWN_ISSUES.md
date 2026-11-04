# Known Issues

本页是 Multivac AC001 发布线上**已知、尚未修复**的问题。每条写清楚：影响是什么、证据在哪里、
使用者现在应该怎么做。

下面第 1、2 条留在这里而不是直接改掉，是因为它们**需要先定一个策略数值**——超时
多久算卡死、多久没有进展算没有进展。这个数值一改就改变所有运行的行为，该由使用这
套平台的人来定，不该由改代码的人替他定。第 3 条是一个新工作区的环境陷阱，它在仓库
里修不了；第 4、5 条是已经记下来、本版不动的缺口。

## 1. 上层 Agent 只是"答得慢"时，activation 没有无进展超时

**影响。** 一次 activation 开着、上层 Agent 既没 commit 也没 pass 的时候，唯一
会结束它的东西是 `activation_timeout_s`（默认 21600 秒，即 6 小时，见
`src/rsiplat/loop_operations/layer.py` 里的 `DEFAULT_ACTIVATION_TIMEOUT_S`）。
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
`ChildRunService._reap()`（`src/rsiplat/child_runs.py`，轮询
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

## 2. Agent 通道没有静默超时

**影响。** 一个连上了、但始终不产生任何进展的 pod 会把运行**无限期**挂住，并且
一直占着它的 lease（GPU 任务里就是一张卡）。连接超时和 keepalive 都抓不到它：
`src/rsiplat/compute/ssh_channel.py` 里的 `connect_timeout_s`(:86) 只管连接阶段，
`ServerAliveInterval` / `ServerAliveCountMax`(:163-167) 只管对端还在不在——而这个
pod 既在、也回话，只是不干活。真正缺的是一个**无进展超时**：多久没有一个 turn、
没有一次 gate 调用，就判定这条通道没救了。

**现在应该怎么做。**

- 盯着运行的 turn / gate 活动（Monitor 控制台的 step 图，或 `gate_audit.jsonl`
  的最后一条）而不是只盯进程还在不在。
- 看到一个会话长时间没有新 turn，手工停掉它，把 lease 放回去。

**为什么没有直接修。** 这个阈值一旦写进代码，就对每一次运行生效，包括那些
"长时间不说话是正常的"的任务（一次长编译、一次大评测）。定多少是使用者的决定。

## 3. 新 checkout 没有 `src/rsiplat.egg-info`，测试跑不起来，看起来像代码坏了

**影响。** 一个刚 `git clone` 或刚 `git worktree add` 出来的工作区里没有
`src/rsiplat.egg-info`。它是构建 wheel 的副产物，并且在 `.gitignore` 里，所以不会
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
而那个查找会读 `git config --get-all rsiplat.siteprofile`——git 配置是所有 worktree 共用的，
于是一个新 worktree 会把**另一个 checkout** 的 profile 也算进来，多出一个用例。
在 `a4d591de` 的一份干净导出上 `--collect-only` 是 4114 个用例，在一个带着那条 git 配置的
worktree 里是 4115。所以"N passed"这种写法只有连同机器和 checkout 一起说才有意义。

中断来自 `tests/test_model_service_contract.py`：它在模块导入时就断言
`rsiplat.driver_services` 必须注册了东西，于是这一个断言把整次收集拦下来。

**现在应该怎么做。** 在新工作区里生成一次：

```bash
TMPDIR=/some/large/tmp python3 -m pip wheel --no-deps . -w /tmp/rsiplat-wheel
ls src/rsiplat.egg-info      # 应当出现 entry_points.txt
```

两件事别做错：

- **不要用 `pip install -e .` 去生成它**，也不要 `pip install .`。理由要说准：
  editable 装出来的是一个指回 `src/` 的转发器，它指向的就是这个 checkout，不会盖住它；
  会盖住的是**非 editable 的那一份**——`pip install .` 或装一个 wheel 会把源码复制进
  `site-packages`，那份副本属于当时那个 checkout，之后在任何目录里 `import rsiplat`
  都先命中它。这台控制机现在就有一份，`~/.local/lib/python3.10/site-packages/rsiplat/`，
  日期 2026-09-18。`python -m pytest` 不受影响，因为 `pyproject.toml` 的
  `pythonpath = ["src"]` 会把 checkout 的 `src/` 放在最前面；受影响的是
  `python3 -c "import rsiplat"` 和直接跑的脚本，所以那两种场合要 `PYTHONPATH=src`。
- **不要加 `--no-build-isolation`**，除非这台机器上的 `setuptools` 已经 ≥68。
  `pyproject.toml` 把元数据写在 `[project]` 段里，老版本 `setuptools` 读不到那一段，
  于是会**静默**构建出一个 `UNKNOWN-0.0.0` 的 wheel、**不生成 egg-info**，而且退出码
  是 0。写这一条时这台控制机上的系统 `setuptools` 是 59.6.0，正好踩中。

生成好之后不要提交它——它是 gitignore 的，而且受保护的运行时包按设计装不下它
（见[三类注册](REGISTRATIONS.md#为什么-harness-引擎在代码里声明而那个组只能往上加)）。

**为什么没有直接修。** 没法在仓库里修：把 egg-info 提交进来，就等于把一份构建产物
钉在某个 `pyproject.toml` 的版本上，它会随着每次改动静默过期；而让测试自己去生成它，
等于让测试在被测的工作区里跑一次构建。所以这是一条**写下来让人第一次就不踩**的
问题，不是一条等着被代码解决的问题。README 的[快速开始](../README.md#-quick-start)
里也写了同一件事。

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
真正跑到这一步时 `rsiplat.loop_runner` 拒绝它，理由是只有 `inline` 有实现
（`src/rsiplat/loop_runner.py`，`LoopRunner.perform`）。也就是说这个错不是在
`--check` 的时候报，而是在那一圈跑到那个位置的时候报。拒绝本身是对的——接受它就等于
声称一个不存在的能力——问题只在于它报得晚。

**现在应该怎么做。** 任何操作都不要写 `placement`，让它保持默认的 `inline`。
一次运行启动前想确认，就读一遍冻结下来的循环结构里有没有 `process`。

**为什么没有直接修。** 这个值留着是为了已有配置还能照原样反序列化；把检查提前到
配置加载，等于把一个今天只在运行时出现的拒绝变成启动期拒绝，会改变已有配置的
启动行为。
