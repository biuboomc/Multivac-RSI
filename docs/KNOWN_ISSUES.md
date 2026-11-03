# Known Issues

本页是 r1 发布线上**已知、尚未修复**的问题。每条写清楚：影响是什么、证据在哪里、
使用者现在应该怎么做。

留在这里而不是直接改掉的，都是**需要先定一个策略数值**的问题——超时多久算卡死、
多久没有进展算没有进展。这个数值一改就改变所有运行的行为，该由使用这套平台的人
来定，不该由改代码的人替他定。

## 1. 下层运行结束后，上层可能空转到 activation 超时，运行最后不产生封存结果

**影响。** 层栈的下层（L0，基础任务）结束之后，上层会开一次 final review 的
activation。如果上层 Agent 这时答不上来——最常见的原因是它的 driver 一直在报
upstream 失败——这次 activation 会一直开到 `activation_timeout_s` 为止（默认
21600 秒，即 6 小时，见 `src/rsiplat/layers.py:444`）。这 6 小时里上层 Agent 的
lease 一直占着，下层已经没有任何东西在动，运行最后以
`unstarted_research_stopped` 结束，**没有封存结果**。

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

**上层本该在哪里发现。** 不是在"下层死了没人发现"这一点上——
`ChildRunService._reap()`（`src/rsiplat/child_runs.py:563`，轮询
`child.process.poll()`）和 `LayerCoordinator._run()` 的循环
（`src/rsiplat/layers.py:496`，每 `poll_s` 看一次 `child.state`，不是 running 就调
`_lower_finished()`）**8 秒内就发现了**。该发现的地方是
`LayerCoordinator._activate()` 的等待循环（`src/rsiplat/layers.py:626`-637）：
它只看 deadline，不看这次 activation 有没有可能被答上来——Agent 的 driver 是不是
在答、下层是不是已经**失败**退出（失败退出的 review 本来也评不出结果）。

**现在应该怎么做。**

- 在层配置里按这次 review 真正需要的时间显式写 `activation_timeout_s`，不要用 6 小时的默认值。
- 盯 `layer_lower_finished`：它后面紧跟的 activation 如果迟迟不 close，就是这个形态。
- 这种情况下手工停掉运行（控制台的 stop，或给 controller 一个 SIGTERM，它会走完 cleanup），
  不要等 deadline 走完——等下去不会产生结果。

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
