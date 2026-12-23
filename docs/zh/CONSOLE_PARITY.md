# 两个控制台与命令行的对等

v0.2 的要求是「从网页、tui 能做所有命令行能做的事（查看、操作、启动、清理）」。
这张表是**量出来的**：每一格去源码里找那个调用点。`tests/test_console_parity.py`
用同一份清单跑同样的检查，所以表和代码一起变，一条新子命令加进来而控制台没跟上，
测试就会说出来。

| 能做什么 | 命令行 | 终端控制台 | 网页控制台 |
|---|---|---|---|
| list runs | `python -m multivac_rsi.runs` | 是 | 是 |
| storage status | `multivac_rsi.storage status` | 是 | 是 |
| release one run | `multivac_rsi.storage release` | 是 | 是 |
| release a group | `(no command line)` | 是 | 是 |
| reclaim a whole root | `multivac_rsi.storage reclaim` | 是 | 是 |
| collect the store | `multivac_rsi.storage gc` | 是 | 是 |
| restore from trash | `multivac_rsi.storage gc --restore` | 是 | 是 |
| pin / unpin a run | `multivac_rsi.storage pin / unpin` | 是 | 是 |
| start a run | `multivac-rsi-run CONFIG` | 是 | 是 |
| stop a run | `(signal the controller)` | 是 | 是 |
| repeat a run | `(re-run the config)` | 是 | 是 |
| read a run's journal | `(read the files)` | 是 | 是 |
| compare runs | `(read the files)` | 是 | 是 |
| list outside steps | `multivac_rsi.human_step list` | 是 | 是 |
| answer an outside step | `multivac_rsi.human_step report` | 是 | 是 |
| build framework images | `multivac-rsi-images prepare` | — | — |
| resolve a wheelhouse | `multivac-rsi-images resolve` | — | — |

两个 `—` 是故意的：`multivac-rsi-images` 构建和推送镜像，要 docker、registry 凭据和
几分钟到几十分钟，那是部署动作不是控制台动作。

「storage status」两边画的是同一块面板，但各有各的实现：网页是 `storage_report()`，
终端是自己的 `Volume`。两者都刻意避开 `multivac_rsi.storage.status`——那个把每个字节
归属到运行，要走遍整个 runs root，在站点的卷上是分钟级。

## 读和写不是同一个权限

网页上，看一张桌子是读运行自己的记录，跟列表一个权限；**回答**它会改变运行接下来
做什么，所以等 `--web-allow-desk`。同理 `--web-allow-release`（回收，以及钉住 / 取消钉住）和
`--web-allow-launch`（起停运行）。终端控制台在主机上，本来就是一个 shell。

**2026-11-21 的更正。** 钉住原先不在任何一个开关后面：`/api/pin` 排在权限检查之前，
于是一个启动时打印了 "read-only" 的控制台，照样会替点按钮的人往运行目录里写钉住标记、
也照样会把别人钉的取消掉——而取消钉住正是让后面的回收能带走这个运行的那一步。现在它和
回收是同一个权限：没有 `--web-allow-release` 时接口回 403，页面也不画这两个按钮。

权限检查之前还剩两个接口，都**不写运行根目录**：`/api/compare`（比较几个运行，只读）和
`/api/sizes`（开始或停止量体积）。后者不是「只读盘」：扫描结束时会把结果存进操作者自己的
缓存目录（`~/.cache/multivac-rsi/sizes-<hash>.json`），而且任何能打开只读控制台的人都能让它把
整个运行根目录读一遍。那是读盘的负担，不是对运行的改动，所以没有放到开关后面；
它该不该限流，记在接口与性能那一步里。

## 外部步骤这一格补上之前

一个声明了平台不执行的位置的循环，会在运行目录下 `loop/desk` 开一张请求单然后等人
（路径写在 `human_step.RUN_DESK`，`loop_host` 和两个控制台读的是同一个常量）。
在此之前回答它只有 `python -m multivac_rsi.human_step report` 一条路，于是控制台能眼看着
一个运行停下来提问而没有任何办法回答——这是「控制台能做命令行能做的事」里最清楚的一个洞。

**2026-11-11 的更正。** 上面那行「answer an outside step … 是 / 是」在 11-10 当天是
**半真的**：终端控制台有一个按键，网页控制台有一个 `POST /api/desk`，但**页面上没有
任何东西**——`desk` 这个词在 `runs_web.py` 里只出现在服务里，从没出现在那 57 KB 的页面
脚本里。于是从页面上一个人能看见一个运行停在那里等答复，却无从作答。这是第一次真的
把页面取下来看才发现的：这个页面在平台的大半生里**没有人打开过**。

现在页面上有了：列表上方一张「waiting on an answer」的单子，收齐**整台机器**所有运行
的未答请求（答的人看的是机器，不是某一个运行，这也正是 `/api/desk` 要跨运行汇总的
原因），每条给一个取值框、一个备注框、answer 和 decline 两个按钮；控制台若没有
`--web-allow-desk`，单子照样显示，但写明只读、以及该去哪儿作答。顺带加了两条便宜的
测试守着这类事：`tests/test_console_page_script.py` 用 `node --check` 解析整段页面脚本，
并核对**页面调用的每个端点都是服务真的路由的端点**。

实跑验证（2026-11-10，控制机）：`execute_outside_step` 在真实 desk 上开单并阻塞，
真实 `runs_web` 服务在真实端口上列出它、写回答案，步骤拿到
`Outcome.RETURNED value=182.5 reported_by='an operator at the page'`，desk 清空。
同一个控制台对着站点自己的 runs root（176 个运行）`GET /api/desk` 用时 2.9 秒。

## 原始轨迹：分层运行的工作在子运行里

v0.2 还要求「以生动形式展示原始轨迹」。`/api/journal/<run>` 本来就按写入原样给行、
给事件普查、给按事件过滤——但**只给父运行的**。实测（2026-11-10，站点自己的 runs root）：

- 176 个顶层运行里 **113 个子运行**，最深嵌套 3 层，合计 **47521 行轨迹**，两个控制台都列不出来
- `ac001-val-ai4ai-double-20261109b`：父运行 679 行，其中 **628 行是 `layer.await`**；
  子运行 256 行才是工作——`lease.exec` 75、`layer.resume` 54、`eval.attempt_status` 26

所以控制台看着它「在等」，而「在做什么」在另一个目录里。现在：

| | 怎么到子运行 |
|---|---|
| 网页 | `/api/run/<run>` 的 `children` 列出 id/名字/深度/行数；`/api/journal/<run>?child=<id>` 读它的轨迹；轨迹页上方一排按钮在父与各子之间切 |
| 终端 | 看一个运行时按 `c` 进它的子运行，`q` 回到父（有一个下降栈，不会一路掉回列表） |

子运行的 id **从不自己拼路径**：它跟运行底下真实找到的子运行逐个比对，
`children/../../etc/run` 这类一律 404。软链接的子运行不跟进——运行目录是站点的证据，
一条指向外面的链接不是这个运行的一部分。深度上限 `child_runs.MAX_CHILD_DEPTH`。

## 分数那三列：「还没读到」不是「没跑出成绩」

列表的 `scored` / `best` / `Δ` 三列不是列表自己算的：它们来自
`run_facts.AttemptSummaries` —— 一个在画面之外跑的 worker，要走遍每个运行的
journal 和 ledger，本站 226 个运行第一遍大约 45 s。所以列表这条路**不等**它，
每次刷新只取已经落地的那些。运行详情那条路反而是同步算的：它本来就要读这一个运行的
曲线，等 worker 等于把同一份 journal 读两遍。

**2026-11-17 的更正。** 在 worker 读到之前，`describe()` 给的 `best` 是 `null`，
而页面把它画成一个**空格子**——跟「这个运行确实没有 best」（任务没声明 direction，
于是不指认最好的那次）长得一模一样。于是一个刚起来的控制台看上去像一个什么都没跑出
成绩的站点：页面每 4 s 自己刷一次，所以小站点上这个状态闪一下就过去了，而运行多到
值得开控制台的站点上，它要持续整个第一遍。三列里只有 `scored` 原本画了个 `…`，
`best` 和 `Δ` 没有，所以连「它还在读」这件事都只在一列里说得出来。

现在三列一致：`summarised` 为 false 时都画 `…`（悬停说明这个运行的分数摘要还没读到），
空格子只表示「读到了，这里没有这个数」。`summarised` 本来就在 `/api/runs` 的每一行里，
是页面没用它。两种状态各自钉在
`tests/test_runs_web.py::test_a_listing_served_before_the_summary_lands_says_so`，
那条测试把 worker 卡住再放开，所以它测的是真行为而不是一场赛跑——
`test_the_listing_describes_a_run_the_way_the_terminal_console_does` 以前就是在赛跑，
单跑也有约四分之一的概率输。

终端控制台这一格仍然不一样，这里没动它：`score_text()` 在摘要落地前退回
`facts.scores`，画成「次数 + 区间」（如 `2 0.31…0.42`），明写不指认方向。那是另一种
诚实，但两个控制台在这段时间里说的话并不相同。

## 环、对话流和阶梯图：两个控制台读同一组函数

**正在跑的运行。** 网页列表上方的卡片（`GET /api/overview`）和终端列表上方的那几行，
出自同一个函数 `runs_web.card()`：环上的位置（`runs_web.ring()`）、最近一步
（`activity.feed` 的 `last()`，取自已脱敏的行）、token 用量和声明的上限
（`task_spec.json` 的 `budget.llm_tokens`，没声明就不画分母）。所以两边说的是同一个
位置、同一句话。

**位置是怎么知道的，每处都写明。** 有配置循环的运行，位置是平台记下的
（`recorded`，实线 `│`）；没有的（Agent 驱动的运行、它上面的层），位置是按最近一次
工具调用的种类由规则推断的（`inferred`，虚线 `┆` 加「inferred」字样）。两种都推不出
就写「no place」，不猜。

**组件只吃 JSON。** 环、对话流、阶梯图、小折线和标志在
`src/multivac_rsi/monitoring/static/ring_components.js` 一个文件里，挂在
`window.MultivacRsiUI` 上，不发请求、不含任何网址；控制台把它原样写进页面（页面的 CSP 只
允许写在页面里的脚本）。别的页面——项目主页、一份存下来的回放——加载同一个文件，
喂给它同样的 JSON 即可：`/api/activity/<run>?since=0` 的整份回答可以存成静态文件，
`Conversation.apply()` 再按 `multivac_rsi.activity.feed` 的约定逐份应用。行里的文字一律
按文本放进页面，不经 HTML 解析。

**图上的字在服务端脱敏。** `/api/run/<name>` 的 `chart` 里有 Agent 写的话（每次尝试的
标签、理由、改了什么，上层决策的说明），现在逐个字符串过 `redaction.shown()` 再发出，
和活动行在读取时脱敏是同一道。

**配色只用 README 的八色。** 网页、Monitor 的 `app.css`、终端调色表都一样；没有红和
绿，出错的东西用米色加粗、并写明。`tests/test_runs_web_ring.py` 把页面、组件和 Monitor
静态文件里出现的**每一个**颜色字面量（十六进制、`rgb()` 等函数形式、CSS 颜色名）都拿来
比，不只比一张变量表；`tests/test_runs_terminal.py` 钉住终端调色表 = 八色。

**终端的退化。**
- 宽度：≥120 列每个正在跑的运行一行；80–119 列两行，表格去掉 task 和 started 两列；
  <80 列只留运行名、状态、best，正在跑的收成一行计数。
- 无颜色（`NO_COLOR`、`TERM=dumb`、终端没有颜色）和 8 色终端：不建颜色对，只用粗体和
  暗色。`NO_COLOR` 下仍调用 `start_color()` + `use_default_colors()`（只是不建对），否则
  0 号对是白字黑底，每一行都发 `ESC[37m`/`ESC[40m`；`tests/test_ui_second_batch.py` 在 pty 上
  直接读原始字节钉住这一点（不经 tmux，tmux 会重画）。能改色且 ≥16 色的终端直接定义这八色（有空位时放在 16 号以上，不动主题的前 16 色），
  256 色终端用最近的 xterm 色号。
- 非 UTF-8 的终端整屏退到 ASCII：`│`→`|`，`┆`→`:`，条形用 ` .:-=+*#`，环写成 `( )`
  加环节名。
- 纵轴两个刻度从 4 位有效数字起逐位加精度，直到两者不同（最多 10 位）；两值真相等只印一个。
- 单个运行屏：环的位置（「where」一行）在上方的运行信息里，全宽。≥100 列时下面分成左右两半：
  左边是阶梯图、各次提交和层激活，右边是「what it did」（最多 16 条）；两半之间空两列，
  左边的字到不了右边。账本（「recent」）在两半中较长的一边下面，占满整宽，命令不被截短。
  一次模型请求在账本里写三行（`llm_request` reserved、dispatched，`llm` settled，同一个
  `request_id`），recent 里折成一行：「llm call · 耗时 · token 数」，没 settled 的写
  「llm call in progress」；token 是这三行之和，一个不丢（`run_facts.fold_requests`）。
- 一行超出屏幕（或分栏时超出本栏）就在最后一格画 `…`（ASCII 下 `~`），由 `put` 统一画；
  调用方不再自己先切，先切的行恰好放满，看起来像完整的一行。
- 正在跑的运行：window 的终点是「现在」，标 `(now)` 和 `so far`，web 列表的 h 列同样标 so far
  （`run_facts.window`）：最后一条记录只是它最后做的事，闲了半小时也还在跑。租约还在等机器
  （`compute_device.jsonl` 里最新状态是空、pending 或 starting 且未释放）时，状态行、web 运行
  面板和总览卡片都写「waiting for compute: lease starting for 25m」（`run_facts.placement`）；
  调度器说了什么没落盘，所以只给时长。
- 阶梯图：参考解只是基线，不是点，也不进 best。只有参考解时，终端标题写 `best —`，图的位置
  只写一行「reference 0 at … · no scored attempt yet」；web 同样只写这一句、不画曲线。所有点的
  x 都相同时 x 轴只标一个值。分栏时面板标题按本栏宽截断（`…`），不再被右侧的注写在中间。
  <100 列时按阶梯图、提交、层激活、「what it did」（最多 8 条）、账本的顺序上下排。
