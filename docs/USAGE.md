# 使用文档

这一页是**怎么用**：装、自检、启动一次运行、看它、读分数、回收空间。
外部使用者（自己的算力、自己的任务）从 [用户手册](USER_MANUAL.md) 开始：那一页按要做的事排，给的是不安装也能用的 `python3 -m multivac_rsi.…` 形式；本页给的是安装后的 `multivac-rsi-run` 等名字，两者是同一个入口，对照表在手册附录 A。
读之前先知道两件事：

1. **有两个命令行，给两种人用。** `multivac_rsi` 是**Agent 侧**的——它只跟 Host 的
   agent gate 说话（`RSI_AGENT_GATE`），从不直接调度器。`python -m multivac_rsi.runs`
   和 `scripts/launch_example.py` 是**操作者侧**的。把两者混起来是最常见的误用。
2. **发布说明和已知问题要先读。** 这一页只讲怎么操作，不讲哪些结论被证明了。
   未被证明的部分在 [发布说明](RELEASE_NOTES.md)（9 条披露），
   会遇到的缺陷在 [已知问题](KNOWN_ISSUES.md)（12 条）。

## 1. 装与自检

```bash
pip install -e .[dev]
python3 -m multivac_rsi.snapshot_metadata     # 生成 src/multivac_rsi.egg-info，不能省
python -m pytest
```

`src/multivac_rsi.egg-info` 是 **gitignored** 的，所以一个新 checkout 或一份
`git archive` 快照里都没有它。少了它，套件在收集阶段就中断，看起来像代码坏了
——这是[已知问题](KNOWN_ISSUES.md)第 3 条。**不要**用 `pip install -e .` 去绕，
用上面那条 `snapshot_metadata`。

## 2. 站点配置

站点值（集群名、网关、存储根、镜像仓库、凭据文件路径）**不进仓库**。
它们住在这台机器自己的一份 profile 里：`$XDG_CONFIG_HOME/multivac-rsi/site.json`
（默认 `~/.config/multivac-rsi/site.json`，建议 0600）。
配置文件里写的是占位符 `{site:NAME}`，启动时才绑定。
模板是 `examples/sites/example.json`。

不给站点配置就预检，拒绝文本会点出缺的字段名：

```bash
multivac-rsi-run examples/run_configs/<名字>.json --check
```

`--check` 只验配置与任务包，不导入插件；`--check-plugins` 还会导入被选中的
task/service 工厂并校验参数，但不构造服务。
**`--check-only` 通过不代表运行起得来**——这是[已知问题](KNOWN_ISSUES.md)第 9 条，
只改配置的提交也要跑一次真实启动。

## 3. 启动一次运行

两条路，用途不同：

```bash
# 操作者常用：从一个示例配置启动，自动做只读快照并记下 launch 输入
python3 scripts/launch_example.py <示例名> <运行号>

# 直接从一份配置启动（不做快照、不记 launch 输入）
multivac-rsi-run <配置路径>
```

`launch_example.py` 做的事值得知道：它用 `git archive HEAD` 把当前提交导出成一份
**只读快照**（`chmod -R a-w`），把站点 profile 绑进去，把绑定结果记进
`launch.json`，再从那份快照启动控制器。所以运行目录旁边会出现
`platform-snapshot-<提交短号>`。常用参数：

| 参数 | 作用 |
|---|---|
| `--site` | 换一份站点 profile；默认是这台机器自己的那份 |
| `--check-only` | 写出 `launch.json` 并跑 `--check-plugins`，不启动控制器 |
| `--patch` | 合入 `examples/config_fragments/<名字>.json`，可重复，按给出顺序 |
| `--parent-run` | 这次运行续的是哪一代已完成的运行 |
| `--from-node` | 从某次运行记录的某个节点开始：`来源运行号[:节点]` |

`multivac-rsi-run` 自己的参数：`--check`、`--check-plugins`、
`--resume <清单>`（按原生检查点续跑，会重建一个 worker）、
`--overlay <文件>`（JSON merge patch，可重复，按顺序合成一维片段）。

## 4. 看运行

### 运行控制台（终端与网页是同一个）

```bash
python -m multivac_rsi.runs                 # 终端控制台（curses）
python -m multivac_rsi.runs --list          # 只打一次表就退出
python -m multivac_rsi.runs --web           # 同一批事实的网页形态
```

网页上有四屏：`runs`（列表与某个运行的详情）、`tasks`（任务汇总）、
`compare`（勾选的运行画在同一条轴上）、`storage`（卷的余量、store 的对象数、
collect 的计划与取回）。详情里的 **“the journal itself”** 展开的是
`monitor_trajectory.jsonl` 的原始行——每行自己的每个字段，按在文件中的位置编号，
可以只看某一种事件，也可以从文件任意一端翻；终端里同一份东西在观察屏按 `J`。

终端里的按键，就是它自己页脚那一行。列表屏：

```
enter 观察 · d 回收 · p 钉住 · P 保留 · g collect · G 取回 · s 排序 · t 分组
  · / 过滤 · z 体积 · n 新建 · x 停止 · y 再来一次 · c 勾选 · C 比较 · T 任务
  · w 网页 · ? 连接帮助 · r 重载 · q 退出
```

观察一个运行时（`Enter` 进去）是另一行：

```
v 发生了什么 · J 原始轨迹 · b 花了什么 · l 环的位置 · m 测了什么
  · d 回收 · p 钉住 · P 保留一个节点 · r 重载 · q 返回
```

`j`/`k` 或方向键移动，`/` 按运行名、任务或模型过滤。**`n` 是新建一次运行**，
不是“跳到下一个匹配”——本文档此处长期写错，而按下去会打开启动对话框。
过滤本身就是列表的筛选，没有“下一个匹配”这个键。

**写操作是两个独立权限，默认都关**：

| 参数 | 打开什么 |
|---|---|
| `--web-allow-release` | 让页面回收存储，走同一套守卫和同一句打字确认；不给就是只读 |
| `--web-allow-launch` | 让页面启动、停止、重复运行。它花的是站点的算力，所以和回收**是分开的权限** |
| `--web-behind-proxy` | 路径里不带密钥，交给前面做认证的代理；只绑回环 |
| `--web-port` | 回环端口，默认 8765；SSH LocalForward 要用同一个端口 |

其他有用的：`--group {none,task,driver,agent}` 按任务 / 驱动 / harness 分组；
`--sizes` 量每个运行占了多少、回收能释放多少（**它要读运行根下每个文件，要几分钟**）；
`--quiet-s` 多久之内动过证据的运行不许回收。

### Monitor 控制台

```bash
multivac-rsi-monitor --runs-root <运行根> --port <端口>
```

**只读**。运行概览、最近动作、评测曲线与回执、改进阶梯图、预算与租约观测。
只绑回环，远端用 SSH 隧道。细节见 [Monitor 控制台](MONITOR_CONSOLE.md)。

### 直接读运行目录

一个运行目录里值得知道的几处：

| 路径 | 是什么 |
|---|---|
| `monitor_trajectory.jsonl` | 事件流。`event=="submit"` 的 `aggregate` 是**那一次提交的分数**（一个裸浮点数，不是字典）；`event=="method"` 的 `declared` 是 Agent 自己说的理由 |
| `ledger.jsonl` | 账本，计费与记事 |
| `compute_device.jsonl` | 租约与设备事件 |
| `control/run_config.json` | 这次运行真正用的配置（绑定后的） |
| `control/monitor_result.json` | 结局：`ok` / `stop` |
| `control/layer/` | 分层运行的层记录：`activations.jsonl`、`versions/versions.jsonl`、`laps.jsonl`、`history.json` |
| `agent_process/report.json` | 会话的 `stop` / `agent_stop` / `returncode` |

## 5. 读分数

**三件事必须分清**，否则会把一个数读成另一个意思：

1. **gate 分**是改进侧看得见的那一套实例上的分，它会被反复提交。
   它在 `monitor_trajectory.jsonl` 里 `event=="submit"` 的 `aggregate`。
2. **留出分**是封存集合上的分，一次运行只出一次。
   它在 `final_evaluation/selected/receipt.json` 的 `metrics` 里；
   **ai4ai 这个任务例外，它在 `formal_evaluation/selected/`**——
   按 `final_evaluation` 去 find 会找不到，看起来像「没有分数」。
   同目录的 `baseline-solver/receipt.json`（或 `artifact_provenance.baseline`）
   是**同一次运行内重测的基线**，和留出分是可比的。
3. **gate 好不代表留出好。** 在 `epfl6` 的配对对照里，gate 更好的那一臂留出更差，
   两个名次完全相反。所以不要把 gate 上的改善说成任务上的改善。

**分层运行要读两层**：顶层 `control/monitor_result.json` 说的是**父层会话**，
真正的研究运行在 `children/l001-*/run/` 下，它有自己的
`control/monitor_result.json`。父层 `ok: false` 和下层 `ok: true` 同时成立是可能的，
而且发生过。

**报分数一定要带尺度。**已经量过的：`epfl6` 留出的 seed 间散布是 **0.0775**
（所以每臂 3 个 seed 时，两臂差值的标准误约 0.065，比这小的效应分辨不了）；
ai4ai 留出 413 个样本，单次准确率的标准误约 **0.024**。

## 6. 回收存储

在运行控制台里按 `d`，或者给网页加 `--web-allow-release`。两条路走同一套守卫和
同一句打字确认。`--quiet-s` 之内动过证据的运行不会被回收。
用 `--sizes` 先看回收能释放多少（它会读整棵树，慢）。
上限与策略见 [存储上限与回收](STORAGE.md)。

## 7. 会撞上的几件事

| 现象 | 真正的原因 |
|---|---|
| 套件在收集阶段中断，像代码坏了 | 新 checkout / 快照里没有 `src/multivac_rsi.egg-info`（已知问题 3）。跑 `python3 -m multivac_rsi.snapshot_metadata` |
| `--check-only` 过了但运行起不来 | 预检不导入引擎，引擎会当场拒的配置它放得过（已知问题 9） |
| 运行以 `transport_lost` 结束 | 会话一直在写心跳但传输被远端切断。**原因仍不明**，已排除配置超时和通道空闲（已知问题 12）。这和 `missing_session_report`（会话从没说过话）是两件事 |
| 运行以 `missing_session_report` 结束 | 会话没有写出任何报告，连心跳也没有 |
| 一圈循环被整个跳过，一行都没记 | 这个循环只声明了 `nobody` 和 Agent，没有排好的工作（已知问题 10） |
| 轨迹里的列表只有 8 项 | 日志把列表字段截到 8 项，现在会同行写 `truncated_fields` 说明真实条数；**2026-11-11 之前**写下的行没有这个字段，那样的八项仍然有歧义（已知问题 6） |
| 失败记录里没有异常消息 | 这是故意的（已知问题 11） |
| 提交被推送钩子挡下 | 被推送的提交里有站点值。先跑 `python3 -I scripts/site_leak_check.py` |

## 8. 分层运行的 Agent 侧命令

一个上层 Agent 看自己和下层，用的是 `multivac-rsi layer`：

```
describe    自己的层号和开放给自己的操作
status      下层运行、它的活动单元、自己打开的 activation
history     基础任务的逐轮分数、自己的 activations、下层 harness 的各版本
trajectory  某一层的 Monitor 事件
trace       某一层 Agent 的 harness 事件（推理、工具调用、结果）
files/read  列目录 / 读文件（下层 Agent 的工作区）
commit      应用自己改好的下层 harness，并结束这次 activation
pass        不做改动就结束这次 activation
revert      把下层换回更早的一个 harness 版本，并结束这次 activation
ssh         ssh 进下层的某个单元
```

一次 activation 的 turn 用完而没有决策，平台会记 `no_decision`
（**不是** `pass`——`pass` 是读过之后主动弃权，两者不能混）。

## 9. 其余命令

| 命令 | 用途 |
|---|---|
| `multivac-rsi lease {request,wait,state,exec,put,get,logs,entry,release}` | 算力租约的生命周期（Agent 侧，镜像 `ComputeClient`） |
| `multivac-rsi eval {task-view,submit-reference,submit-attempt,last-result,attempt-status,wait,cancel,status,request-final}` | 经 Host 的评测工具，不给 gold |
| `multivac-rsi action {list,submit,execute,status,wait}` | 启动前就被选定的任务动作 |
| `multivac-rsi {describe,connect,ssh}` | 兼容性视图、经 gate 附着、带自己密钥的直接 ssh |
| `multivac-rsi-images {lock,report,resolve,prepare}` | 离线准备被配置的框架镜像 |

更深的入口与插件接口见 [启动入口与插件接口](CONFIGURED_RUN_ENTRY.md)，
部署见 [部署指南](DEPLOYMENT_GUIDE.md)。
