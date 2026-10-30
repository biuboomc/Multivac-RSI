# 运行存储：上限与回收

日期：2026-10-22。代码：`src/rsiplat/storage.py`。

运行产物保存在各自的运行目录下。模型、检查点等大文件在共享 object store
（`rsiplat.artifacts.ObjectStore`）中只存一份，以硬链接放进各运行，因此只有当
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

`python -m rsiplat.storage`，不加 `--apply` 时只输出计划，不改动任何文件，也不在
store 中创建锁文件或目录。

```bash
python -m rsiplat.storage status --runs-root RUNS_ROOT --store STORE
python -m rsiplat.storage release RUNS_ROOT/RUN --level payload --store STORE
python -m rsiplat.storage gc --store STORE
python -m rsiplat.storage gc --store STORE --restore SHA256
python -m rsiplat.storage pin RUNS_ROOT/RUN [--node startup] --reason "..."
```

`status`：卷空间；store 对象数、未被链接的字节、被多个运行共享的字节、trash；
每个运行独占的字节和释放后可回收的字节、是否 pin、是否已释放、节点。

`release` 三个级别：

| 级别 | 做什么 | 丢失 |
| --- | --- | --- |
| `compact` | 运行中与 store 对象内容相同的大文件（≥1 MiB）换成指向对象的硬链接 | 无 |
| `payload` | 另外删除运行对 store 对象的链接（选定候选的冻结副本除外），`gc` 之后可释放 | 大文件；小证据文件与 `control/` 保留 |
| `delete` | 删除整个运行目录 | 全部 |

以下情况拒绝：运行被 pin；有存活的控制器指向该运行目录；`ledger.jsonl`、
`monitor_trajectory.jsonl`、`gate_audit.jsonl`、`heval/broker_state.json` 在
静默期（默认 1 小时）内有改动；目录不直接位于 runs root 下。执行后写
`control/storage_release.json`，该运行不能再 resume。

`gc`：把完成超过 24 小时、且没有任何运行链接的对象移入 `trash/`；中断的
staging 同样移入；删除在 trash 中超过 24 小时的条目。`--apply` 持 store 排他锁；
任何运行控制器存活时拒绝（旧版本控制器链接对象时不持锁）。

## 并发安全

链接对象（`ArtifactStore.add_path`、私有快照共享）持 store 共享锁；对象在查找后
被回收时退回私有副本。私有快照只会被完整的链接副本替换。

## 操作约定

真实数据上的 `--apply` 由操作员执行。建议顺序：`status` → 对已结束运行
`release --level payload`（先 dry run）→ 一天后 `gc`（先 dry run）。

## 终端控制台

`python -m rsiplat.runs` 是上面这些操作的交互式入口，一屏列出全部运行，选中一个
可以观察或回收。两个根目录默认从站点配置读（`runs_root` 与 `values.rsi_root`），
不需要手写。它不绕过任何守卫：删除仍然经由 `storage.release`，仍然拒绝被 pin 的
运行、控制器还活着的运行、以及证据在静默期内变动过的运行。

```bash
python -m rsiplat.runs                      # 列出运行；不读任何体积
python -m rsiplat.runs --sizes              # 同时测量体积（会扫全卷，数十分钟）
python -m rsiplat.runs --list               # 打印一次表格后退出
python -m rsiplat.runs --runs-root R --store S   # 不用站点配置时显式指定
```

| 键 | 作用 |
| --- | --- |
| `↑` `↓` `j` `k` `PgUp` `PgDn` `Home` `End` | 移动选择 |
| `Enter` | 观察选中的运行 |
| `d` | 回收：先选 `compact` / `payload` / `delete` 级别，显示计划后再确认；`delete` 需要把运行名完整打出来 |
| `p` | pin / unpin 选中的运行 |
| `g` | 回收 object store 中已无运行链接的对象 |
| `z` | 开关体积测量；关掉会**停止**正在进行的扫描，而不是让它继续读盘 |
| `w` | 开关网页控制台；开启后屏幕底部**先**给出 ssh 隧道命令、再给网址（次序就是步骤） |
| `n` | 新建一次 run：选 example、起 run id、先 check 再确认启动 |
| `x` | 停止选中 run 的 controller（要把 run 名完整打出来） |
| `y` | 用选中 run 的启动输入再跑一次（同样先 check 再确认） |
| `T` | 任务汇总屏：每个任务按层数分组，看它从哪儿起步、到了哪儿 |
| `s` | 切换排序：活动时间 / 体积 / 名称 / 评分次数（体积未测量时不提供按体积排序） |
| `/` | 按运行名、任务或模型过滤 |
| `r` | 重新读取 |
| `q` | 返回上一屏，或退出 |

### 网页控制台

同一份数据也可以当页面看：`w` 在终端控制台里开一个，或者 `--web` 直接只开页面。
它和终端那个读的是同一个 `run_facts`、画的是同一条 `step_chart` 曲线、删除走的是同一个
`storage.release`——不是另写一套。

```bash
python -m rsiplat.runs --web                     # 只开页面
python -m rsiplat.runs --web --web-port 8700      # 指定端口（默认由系统挑）
python -m rsiplat.runs --web --web-allow-release  # 允许从页面回收
```

它**只听 127.0.0.1**，并且把一段随机密钥放在路径里（`http://127.0.0.1:PORT/<secret>/`）。
控制机上一般没有浏览器，所以**先开隧道，再开网址**——横幅就是按这个次序写的。那个
`http://127.0.0.1:PORT/…` 是**控制机自己**的回环地址：在你的笔记本上点开它，浏览器连的是
笔记本的回环，那儿什么都没有（有人就这么卡住过）。

不过多数情况下上面这一整段都不发生：控制台会**自己**算出一条能点开的地址，横幅里连隧道
那一步都不出现。它不需要你填任何东西——进程确实不知道自己的公网地址，但**搭这台机器的平台
把两半都留在机器上了**：

- **网关是谁**：平台装的脚本里写着它要去哪儿登录（`--auth-server=https://…`）。那正是你
  浏览器已经在用的那个域名。
- **这台机器挂在网关的哪个路径下**：本机代理的 base URL，加上它转发回环端口用的那一段。
  这一半**只有在那个代理真的应答时才认**——探一下 `server-paroxy` 的路由，404 就是没有，
  宁可不给地址也不给一条看着权威、实际打不开的。

两半都找到才算一个地址。站点配置里的 `web_public_base` 是**兜底的覆盖项**，给那种读不出来的
部署用：带 `{port}` 的 http(s) 模板，填了就优先用它。

两半都没有、也没填的时候，隧道命令里的目标按这个顺序取：

1. 站点配置里的 `operator_ssh`。你平时**怎么**连上这台机器，只有这个部署自己知道，所以填了
   它，横幅给出的就是一条能直接跑的命令；
2. 没填时，取本次 ssh 会话实际到达的地址（`SSH_CONNECTION`），且**只在它可路由时**才给。
   经跳板机时服务端看到的是运营商 NAT 地址（`100.64.0.0/10`），从你自己的机器拨回去必然超时；
   有人照横幅复制过一次，等来的是 connection timed out。一个看着权威、实际跑不通的建议
   比不给更糟，所以这种地址不再出现；
3. 两样都没有就留 `<how you reach this host>`，并在消息里提醒去填 `operator_ssh`。

端口转发那一段才是关键的，目标只是"你怎么连上这台机器"：

```bash
ssh -N -L PORT:127.0.0.1:PORT <operator_ssh，或你平时用的别名>
```

`w` 也认 `--web-port`：固定端口的话同一条隧道可以一直用，不必每次开页面都重开一条。

### 不打隧道：放在一个已经做了认证的代理后面

如果控制机上已经有一个浏览器本来就能到达、并且自己做认证的入口——比如这台机器上的
JupyterLab 加 `jupyter-server-proxy`——那隧道就是多余的：让那个代理转发到回环端口就行。
这时路径里那段密钥也不再买到任何东西，只会让地址没法点开，所以可以去掉：

```bash
python -m rsiplat.runs --web --web-port 8700 --web-behind-proxy
```

`--web-behind-proxy` **只允许回环绑定**：前面没有东西挡着的地址不该省掉密钥，所以非回环
绑定会被直接拒绝。页面的写操作仍然要带自定义请求头，回收存储和启停 run 仍然是两个各自
独立的权限——换了入口不等于换了权限。

配成按需启动，就成了"点一下就有"：server-proxy 的 `servers` 项会在第一次访问那个路径时
把控制台拉起来，JupyterLab 的启动器里也会多出一块砖。配置写在 Jupyter 自己的配置文件里
（它读的是哪个文件取决于服务怎么启动的，`--config` 会盖掉搜索路径），不在本仓库里：

```python
c.ServerProxy.servers = {
    'runs': {
        'command': ['/bin/sh', '-c',
                    'cd <源码快照目录> && PYTHONPATH=src exec python3 -u -m rsiplat.runs'
                    ' --web --web-port {port} --web-behind-proxy'],
        'absolute_url': False,
        'timeout': 60,
        'launcher_entry': {'title': 'Runs console'},
    },
}
```

**默认只读。** 不带 `--web-allow-release` 时，页面上的回收和 collect 一律返回 403，
只有 pin 这种可逆操作可用——一个忘在浏览器里的标签页不该能删掉站点的证据。带上之后，
删除仍然要先看计划、再把运行名完整打出来，和终端里一样；守卫在 `storage.release`
里，不在界面上。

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
python -m rsiplat.runs --web --web-allow-launch    # 页面上也能启停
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

- **compare**：在列表里勾选最多 8 个 run，它们的 best-so-far 曲线画在同一条轴上，
  横轴是各自整个层栈花掉的 token。如果它们的 metric、方向、任务或**起点**不同，页面会把
  这些理由直接写在图上方——曲线共用一条轴不等于它们是一次对照。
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
起步；结果写在 `$XDG_CACHE_HOME/rsiplat/sizes-*.json`，表头标出它的新旧程度，缓存
丢失或损坏不影响使用。

两个体积列的含义不同：`size` 是该运行目录下的全部字节，`reclaim` 是释放它真正能
拿回的空间。两者之差就是它与其他运行共享的那部分 store 载荷——单独删掉一个运行，
共享的部分不会回来。`reclaim` 需要全卷归属计算完成后才显示。

### 观察一个运行

`Enter` 打开的那一屏复用 Monitor 的研究曲线（`rsiplat.monitoring.curves.step_chart`），
所以终端和 Monitor 看到的是同一条曲线，而不是两份各自算的：每次提交的分数对着
**整个层栈**当时已花的 token，加上最好成绩、哪几次是改进、以及 Agent 自己写的改动
理由。高度表示“更好”——最小化的指标会被上下翻转绘制，否则进步会画成退步——坐标轴
上的数字仍然是问题本身的数值。

屏上的计数各自标明范围：栈里每层有自己的账本，所以 `calls` 是这一层的，而曲线的
token 是整个栈的。
