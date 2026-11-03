# Known Issues

本页是 r1 发布线上**已知、尚未修复**的问题。每条写清楚：影响是什么、证据在哪里、
使用者现在应该怎么做。

留在这里而不是直接改掉的，都是**需要先定一个策略数值**的问题——超时多久算卡死、
多久没有进展算没有进展。这个数值一改就改变所有运行的行为，该由使用这套平台的人
来定，不该由改代码的人替他定。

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
