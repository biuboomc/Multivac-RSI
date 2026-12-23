# 运行存储：上限与回收

日期：2026-10-22。代码：`src/multivac_rsi/storage.py`。

运行产物保存在各自的运行目录下。模型、检查点等大文件在共享 object store
（`multivac_rsi.artifacts.ObjectStore`）中只存一份，以硬链接放进各运行，因此只有当
没有任何运行再链接它时，空间才会释放。

## 上限

运行配置的 `storage`（`launch_example.py` 从站点配置填入，可在运行配置中覆盖）：

| 字段 | 默认 | 作用 |
| --- | --- | --- |
| `min_free_bytes` | 300 GiB | 卷可用空间低于此值时：`launch_example.py` 拒绝启动；运行中拒绝 `train.submit`、`infer.submit`；不记录运行节点 |
| `warn_free_bytes` | 500 GiB | 低于此值时 `launch_example.py` 输出 `storage_warning`，运行中每小时最多写一条 `storage_low` |
| `max_run_bytes` | 无 | 运行目录（含链接的 store 文件）超过此值时拒绝研究提交 |

研究提交被拒时 Agent 收到 `TaskActionError`（`storage limit reached: ...`），
轨迹中写 `storage_limit_reached`。查询、等待、评测不受影响。值为 `null` 关闭该项。

## 回收

`python -m multivac_rsi.storage`，不加 `--apply` 时只输出计划，不改动任何文件，也不在
store 中创建锁文件或目录。

```bash
python -m multivac_rsi.storage reclaim --runs-root RUNS_ROOT --store STORE --keep trajectories
python -m multivac_rsi.storage status --runs-root RUNS_ROOT --store STORE
python -m multivac_rsi.storage release RUNS_ROOT/RUN --level payload --store STORE
python -m multivac_rsi.storage gc --store STORE
python -m multivac_rsi.storage gc --store STORE --restore SHA256
python -m multivac_rsi.storage pin RUNS_ROOT/RUN [--node startup] --reason "..."
```

`reclaim`：一条命令做完整套——遍历 runs root 下每个运行、按 `--keep` 释放，再
collect store。

| `--keep` | 保留 | 扔掉 |
| --- | --- | --- |
| `trajectories`（默认） | 轨迹与 `control/`（<1 MiB 的文件一律不碰） | 全部 payload，**含**选定候选 |
| `selected` | 轨迹，外加选定候选的冻结副本 | 其余 payload |
| `nothing` | 无 | 整个运行目录 |

`--strays` 连 runs root 下**不是运行**的遗留目录一起删（没有 `control/` 的那些，
`release` 三个级别都会拒绝它们，于是只能手工 `rm`）。`--now` 不走 grace：对象在
同一次调用里移入 trash 并被真删，此后 `--restore` 无从捞回。被拒绝的运行（pin、
运行中、静默期内）在 `refused` 里点名，其余继续，不会因为一个失败中断整批。
store 索引与每个文件的摘要全程只算一次，而不是每个运行重算一遍。

`status`：卷空间；store 对象数、未被链接的字节、被多个运行共享的字节、trash、
共享失败的次数（`share_refusals`）；每个运行独占的字节和释放后可回收的字节、
是否 pin、是否已释放、节点。「对象数很大但没有一个是模型」只有和
`share_refusals` 一起看才说得通，所以两者在同一组里。

`release` 三个级别：

| 级别 | 做什么 | 丢失 |
| --- | --- | --- |
| `compact` | 运行中与 store 对象内容相同的大文件（≥1 MiB）换成指向对象的硬链接 | 无 |
| `payload` | 另外删除运行对 store 对象的链接（选定候选的冻结副本除外，`reclaim --keep trajectories` 连它一起扔），`gc` 之后可释放；内容已在 store 的独立副本在**同一遍**里直接删除，不需要跑第二遍 | 大文件；小证据文件与 `control/` 保留 |
| `delete` | 删除整个运行目录 | 全部 |

以下情况拒绝：运行被 pin；有存活的控制器指向该运行目录；`ledger.jsonl`、
`monitor_trajectory.jsonl`、`gate_audit.jsonl`、`heval/broker_state.json` 在
静默期（默认 1 小时）内有改动；目录不直接位于 runs root 下。执行后写
`control/storage_release.json`，该运行不能再 resume。

`gc`：把完成超过 24 小时、且**其中 ≥1 MiB 的文件都没有任何运行链接**的对象移入
`trash/`；中断的 staging 同样移入；删除在 trash 中超过 24 小时的条目。判据只看
≥1 MiB 的文件，因为 `release` 从不删更小的文件：模型目录里的 `config.json`、
`tokenizer_config.json` 会一直保留运行的链接，若要求 payload 里每个文件都无链接，
一个 3 KB 的 config 就能把同目录 8 GiB 的 checkpoint 永久钉在 store 里。报出的
字节数同样只计真正会回来的部分（链接数为 1 的文件）。`--grace-h 0
--trash-grace-h 0` 在同一次调用里移入并删除，没有撤销窗口。`--apply` 持 store
排他锁；任何运行控制器存活时拒绝（旧版本控制器链接对象时不持锁）。

## 并发安全

链接对象（`ArtifactStore.add_path`、私有快照共享）持 store 共享锁；对象在查找后
被回收时退回私有副本。私有快照只会被完整的链接副本替换。

共享失败**从不**让运行失败：调用方留着自己那份私有副本继续跑。代价是它过去一声
不响——两条运行各自钉了两份 27B 基座（103.54 GiB、104 GB），而库里一个模型都没有，
事后只能靠数 inode 才看得出来。现在每一次放弃都在 store 根下的
`share_refusals.jsonl` 留一行：`reason`（`adopt_rename` 是搬进库时被拒，
`link_payload` 是库里已有载荷但链不回运行）、`errno`、快照路径与 sha256。
记这一行本身也是尽力而为：连这个文件都写不了时同样只是继续。

## 操作约定

## 两个控制台里的 reclaim

整根回收是这里唯一一件**不是针对某个运行**的存储操作：`d` 释放一个运行或一个分组，
确认的是那个运行/分组自己的名字；整根走的是整个 runs root，同一个手滑就是底下所有运行。
两个控制台也不是同一批人到得了的——终端已经是主机上的 shell，网页是谁拿到地址谁就能开。
所以 `multivac_rsi.storage.CONSOLE_RECLAIM` 规定各自能要什么：

| | `keep=trajectories` / `selected` | `keep=nothing` | `--strays` | `--now` |
|---|---|---|---|---|
| 网页（`POST /api/reclaim`） | 可以 | **拒绝** | **拒绝** | **拒绝** |
| 终端（`D` 键） | 可以 | 可以 | 可以 | **拒绝** |
| 命令行 | 可以 | 可以 | 可以 | 可以 |

`keep=nothing` 删的是运行本身，`--strays` 删的是释放级别故意不碰的非运行目录，这两件
不该是网页读者一键之遥。`--now` 两边都拒：它跳过宽限期，什么都不进 trash，
**之后什么都恢复不了**——唯一没有撤销的那种回收，属于在 shell 上特意敲出它的人。

两边**确认的都是 runs root 的完整路径**，手敲。一个运行的名字对一件关于所有运行的操作
是错误的承诺，而一个短词是读者不看就能敲出来的。

真实数据上的 `--apply` 由操作员执行。建议：`reclaim`（先 dry run，看每个运行的
计划和总量）→ `reclaim --apply`。要留恢复窗口就不加 `--now`，隔一天再跑一次
`gc --apply` 把 trash 清掉；不需要窗口就一次 `reclaim --apply --now`。单个运行的
处置仍然可以用 `release`。

## 终端控制台

`python -m multivac_rsi.runs` 是上面这些操作的交互式入口，一屏列出全部运行，选中一个
可以观察或回收。两个根目录默认从站点配置读（`runs_root` 与 `values.rsi_root`），
不需要手写。它不绕过任何守卫：删除仍然经由 `storage.release`，仍然拒绝被 pin 的
运行、控制器还活着的运行、以及证据在静默期内变动过的运行。

```bash
python -m multivac_rsi.runs                      # 列出运行；不读任何体积
python -m multivac_rsi.runs --sizes              # 同时测量体积（会扫全卷，数十分钟）
python -m multivac_rsi.runs --list               # 打印一次表格后退出
python -m multivac_rsi.runs --runs-root R --store S   # 不用站点配置时显式指定
```

| 键 | 作用 |
| --- | --- |
| `↑` `↓` `j` `k` `PgUp` `PgDn` `Home` `End` | 移动选择 |
| `Enter` | 观察选中的运行 |
| `d` | 回收：先选 `compact` / `payload` / `delete` 级别，显示计划后再确认；`delete` 需要把运行名完整打出来 |
| `p` | pin / unpin 选中的运行（不问理由，也不记理由） |
| `P` | `pin --node --reason`：保留整个运行或它记录的某一个节点，并写下为什么。节点与运行是**两个**对象，钉住一个不会钉住另一个；留空表示整个运行 |
| `g` | 回收 object store 中已无运行链接的对象；计划里会列出对象的摘要，`G` 要的就是那串摘要 |
| `G` | `gc --restore`：把一个对象从 trash 挪回 store。它是 collect 的撤销，**不删除任何东西**；trash 过期之后就没有东西可挪了 |
| `c` | 勾选 / 取消勾选一个运行，留给 `C` 比较。被 `delete` 掉的运行下次重载时自动从勾选里消失 |
| `C` | 比较屏：勾选的那些运行各自的起点、最好成绩、自己的候选最好、离起点走了多远、尝试与改进次数。可比与不可比由 `run_compare.compare` 判断（和网页同一个调用），不可比的理由直接列出来 |
| `z` | 开关体积测量；关掉会**停止**正在进行的扫描，而不是让它继续读盘 |
| `w` | 开关网页控制台，默认端口 8765，显示完整访问地址 |
| `?` | 网页连接帮助：本机 SSH config 写法、重新连接和临时转发命令 |
| `n` | 新建一次 run：选 example、起 run id、可选续哪一代（`--parent-run`）和从哪个节点开始（`--from-node`），先 check 再确认启动。两个都留空就是从头开始 |
| `x` | 停止选中 run 的 controller（要把 run 名完整打出来） |
| `y` | 用选中 run 的启动输入再跑一次（同样先 check 再确认） |
| `T` | 任务汇总屏：每个任务按层数分组，看它从哪儿起步、到了哪儿 |
| `s` | 切换排序：活动时间 / 体积 / 名称 / 评分次数（体积未测量时不提供按体积排序） |
| `/` | 按运行名、任务或模型过滤 |
| `r` | 重新读取 |
| `q` | 返回上一屏，或退出 |

观察一个运行时（`Enter`）另有一组：`v` 发生了什么、`J` **原始轨迹**、`b` 花了什么、
`l` 环的位置、`m` 测了什么，以及同一套 `d` / `p` / `P`。`v` 是轨迹的**读法**——
等待折叠起来，每行只留 `run_facts.highlights` 认得的字段；`J` 是那些行**本身**，
每个字段都在，按在文件中的位置编号。

### 网页控制台

同一份数据也可以当页面看：`w` 在终端控制台里开一个，或者 `--web` 直接只开页面。
它和终端那个读的是同一个 `run_facts`、画的是同一条 `step_chart` 曲线、删除走的是同一个
`storage.release`——不是另写一套。

```bash
python -m multivac_rsi.runs --web                     # 只开页面
python -m multivac_rsi.runs --web --web-port 8700      # 覆盖默认端口 8765
python -m multivac_rsi.runs --web --web-allow-release  # 允许从页面回收
```

服务只监听 `127.0.0.1`，默认端口固定为 **8765**。启动后输出完整地址
`http://127.0.0.1:8765/<secret>/`，访问时保留生成的密钥路径。

**本机运行**直接打开地址。**通过 SSH 在远端运行**时，在自己电脑的
`~/.ssh/config`（Windows 是 `%USERPROFILE%\.ssh\config`）中，为平时连接的 Host 增加：

```sshconfig
Host your-ssh-alias
    LocalForward 127.0.0.1:8765 127.0.0.1:8765
```

然后新建连接 `ssh your-ssh-alias`，远端启动网页，在本机浏览器打开输出的地址。
修改 config 不会改变已经打开的 SSH 连接。如果不想重新连接，可以另开一个本机终端：

```bash
ssh -N -L 8765:127.0.0.1:8765 your-ssh-alias
```

远端进程无法判断本机是否已经设置转发，因此不会报告“转发未开启”。独立网页入口会直接输出
以上两种方法；TUI 里按 `?` 查看。已经转发的连接直接打开网址即可，不需要再开一个隧道。
站点的可选字段 `operator_ssh` 用于填写这些提示中的主机别名；没有时由用户替换占位符。

`w` 使用同一个 `--web-port`。换端口时同步修改 LocalForward；端口被占用会明确报错，
不会静默切换到随机端口。远端进程不会尝试在远端桌面启动浏览器。

已有认证反向代理的部署仍可显式设置 `web_public_base`（http(s) 地址；按端口路由的代理带 `{port}`，固定路径的代理直接写地址）。
控制台不读取平台认证脚本、不检查 Jupyter 环境变量，也不自动探测代理。代理负责认证时，
可用 `--web-behind-proxy` 省略路径密钥；这种模式只允许回环绑定。

**默认只读。** 不带 `--web-allow-release` 时，页面上的回收、collect 和取回一律
返回 403（**连干跑的计划都不给**，因为一份计划会把对象的摘要列出来），只有 pin 这种
可逆操作可用——一个忘在浏览器里的标签页不该能删掉站点的证据。带上之后，删除仍然要
先看计划、再把运行名完整打出来，和终端里一样；守卫在 `storage.release` 里，
不在界面上。

**`storage` 这一屏**给的是卷的余量（对着一个运行默认拿到的 `min_free_bytes` 下限：
低于它启动会被拒，正在跑的 Agent 的提交也会被拒）、store 的对象 / staging / trash
计数、collect 的计划与执行，以及取回。一次分组回收也在页面上：列表按任务 / 驱动 /
harness 分组时，每个组标题上有“reclaim all”，先出计划再把**组名**完整打出来——
不是某个运行名，因为摆在眼前的那串字是组名。

这一屏刻意**不**走 `storage status`：那个要把每个字节归属到某个运行，也就是读遍运行根下
每个文件，几分钟的事，那是 `--sizes` / `z` 的活。这里只有一次 `statvfs` 和几次目录列举。

页面不从任何别的地方加载东西（没有 CDN、没有字体、没有外部样式表），因为隧道那端
的机器可能根本没有出网路由。跨站表单也到不了这里：所有写操作都要求一个自定义请求头。

### 卷的读数是后台取的

列表顶上的卷容量来自一次 `statvfs`。共享网络卷上它**会卡**，也**会直接报错**，而放在重绘里
意味着每一次按键都要赌一次——有一次就这么把控制台冻住、随后在它自己画的屏幕上打了一串
traceback。现在它由后台线程最多每 10 秒取一次，保留上一次的好读数，取不到就在表头写
`volume unreadable (错误类型)`，而不是结束会话。

### 启动、停止、再来一次

控制台里的启动**就是** `scripts/launch_example.py`，不是另写一遍：快照、site 绑定、
存储下限、只进 controller 环境的凭据，全都还是那一套规则。控制台只负责找到 site、
把能给的 example 和 fragment 列出来、把它跑起来、再把它记下的东西读回来。

```bash
python -m multivac_rsi.runs --web --web-allow-launch    # 页面上也能启停
```

三件事都是"先看后做"：

- **启动**先 `--check-only`，写出绑定后的配置并跑插件检查，**不启动 controller**；
  检查过了才问你要不要真启动。
- **停止**只发一次 SIGTERM。`run_config` 收到第一个信号会走完 cleanup，第二个是致命的，
  所以这里不会升级成 SIGKILL，也不会补发。要确认得把 run 名完整打出来。
- **再来一次**读该 run 的 `launch_inputs.json`。这个文件是这次才开始写的——在此之前
  launch 只记录了**绑定后的结果**和 controller 的 pid，给了它什么（哪个 example、哪些
  fragment）打到 stdout 就没了，所以一个跑完的 run 说不出自己是怎么来的。更早的 run 没有
  这个文件，控制台会直说"无法重放"，而不是去猜。

网页端的 `--web-allow-launch` 和 `--web-allow-release` 是**两个**权限：回收存储和花掉
站点的算力是两回事，有一个不等于有另一个。

### 比较与任务汇总

- **compare**（终端里是 `c` 勾选、`C` 看）：网页上最多 8 个 run——序列颜色只有 8 条，
  第 9 条会拿到一个已经被读成别人的色相，所以它拒绝第 9 个而不是循环用色；终端不按运行
  上色，所以没有这个上限。它们的 best-so-far 曲线画在同一条轴上，横轴是各自整个层栈花掉的
  token。如果它们的 metric、方向、任务或**起点**不同，这些理由会直接写在图上方（终端里
  写在表格上方）——曲线共用一条轴不等于它们是一次对照。两边问的是
  `run_compare.compare` 同一个函数，所以两个控制台不会对“这两个能不能比”给出不同答案。
  没有曲线的 run 不会被悄悄漏掉，而是写明“no curve”和原因。
- **tasks**（终端里是 `T`）：每个任务的全部 run 按**层数**分组。
  - `reference` 是起步模型自己的分；一组里各 run 起点不同会标 `*`。
  - `reached` 是**候选**达到的最好成绩。它不是 best-so-far 曲线的终点——那条线从 reference
    开始，所以一个谁也没超过起点的组，用终点报告就等于把起步模型的分算成了研究成果。
  - `gained` 是某一个 run 离自己起点最远走了多少，用指标自己的单位，正数表示更好。
    它不会是负数：倒退的 run 是"没有收获"，倒退多少看 `reached` 落在 reference 哪一侧。
  - 没有第二个层数的任务会写明"没有可对照的"。一组一个 run 不是对照组。

所有数字都是问题本身的数值，没有"完成度百分比"——那会暗示一个谁也没测过的上限。

### 体积是按需的

测量一个满卷要读遍每个运行的每个文件，是数十分钟的事，所以**默认既不扫盘也不显示
体积列**，由 `--sizes` 或 `z` 要求。要求之后它们随扫描逐个填入，并从上次扫完的结果
起步；结果写在 `$XDG_CACHE_HOME/multivac-rsi/sizes-*.json`，表头标出它的新旧程度，缓存
丢失或损坏不影响使用。

两个体积列的含义不同：`size` 是该运行目录下的全部字节，`reclaim` 是释放它真正能
拿回的空间。两者之差就是它与其他运行共享的那部分 store 载荷——单独删掉一个运行，
共享的部分不会回来。`reclaim` 需要全卷归属计算完成后才显示。

### 观察一个运行

`Enter` 打开的那一屏复用 Monitor 的研究曲线（`multivac_rsi.monitoring.curves.step_chart`），
所以终端和 Monitor 看到的是同一条曲线，而不是两份各自算的：每次提交的分数对着
**整个层栈**当时已花的 token，加上最好成绩、哪几次是改进、以及 Agent 自己写的改动
理由。高度表示“更好”——最小化的指标会被上下翻转绘制，否则进步会画成退步——坐标轴
上的数字仍然是问题本身的数值。

屏上的计数各自标明范围：栈里每层有自己的账本，所以 `calls` 是这一层的，而曲线的
token 是整个栈的。
