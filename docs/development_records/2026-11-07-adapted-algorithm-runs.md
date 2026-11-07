# 适配进来的外部算法被本平台评分：十六次运行的交接

三个在外部文献里描述的自我改进算法（RSIHub、FlashRSI、GEPA）被适配到本平台的有序
操作上，在同一个任务上跑了十六次。方向是**把它们的算法控制的对象重映射到我们的操作
位**，不是照它们的形状重新实现一遍（见 [改进循环的位置](../IMPROVEMENT_LOOP_STEPS.md) 的
"A coarse-grained algorithm is a designed case" 一节）。

任务：`epfl6`，指标 `mean_lut_ratio`，**越小越好**。
基线（任务自身单位，七次独立确认）：gate（validation，5 个实例）**1.5773059818086757**，
留出（test）**1.9255725086499347**。

## 十六次运行

| 运行 | 算法 | harness | method 条数 | gate 提交次数 | 留出 `mean_lut_ratio` | 结束 |
|---|---|---|---|---|---|---|
| `ac001-val-flashrsi-20261105a` | FlashRSI | codex | 16 | 1 | — | `ok=false` `turn_error` |
| `ac001-val-flashrsi-20261105b` | FlashRSI | codex | 15 | 1 | — | `ok=false` `transport_error` |
| `ac001-val-flashrsi-20261105c` | FlashRSI | codex | 24 | 3 | — | `ok=false` `transport_error` |
| `ac001-val-rsihub-20261105a` | RSIHub | dsh | 0 | 0 | — | `ok=false` `transport_error` |
| `ac001-val-rsihub-20261105b` | RSIHub | dsh | 0 | 0 | — | `ok=false` `transport_error` |
| `ac001-val-rsihub-20261105c` | RSIHub | dsh | 0 | 0 | — | `ok=false` `transport_error` |
| `ac001-val-rsihub-20261105d` | RSIHub | dsh | 3 | 1 | — | `ok=false` `process_timeout` |
| `ac001-val-rsihub-20261105e` | RSIHub | dsh | 7 | 1 | — | `ok=false` `process_timeout` |
| `ac001-val-rsihub-20261105f` | RSIHub | dsh | 4 | 1 | — | `ok=false` `process_timeout` |
| `ac001-val-rsihub-20261105g` | RSIHub | dsh | 5 | 2 | — | `ok=false` `process_timeout` |
| `ac001-val-rsihub-20261105h` | RSIHub | dsh | 3 | 1 | — | `ok=false` `transport_error` |
| `ac001-val-rsihub-20261105i` | RSIHub | dsh | 6 | 3 | — | `ok=false` `process_timeout` |
| `ac001-val-rsihub-20261105j` | RSIHub | dsh | 7 | 3 | — | `ok=false` `process_timeout` |
| `ac001-val-rsihub-probe-20261105a` | RSIHub | dsh | 9 | 3 | — | `ok=false` `process_timeout` |
| `ac001-val-gepa-20261105a` | GEPA | dsh | 10 | 4 | — | `ok=false` `process_timeout` |
| **`ac001-val-gepa-20261106a`** | **GEPA** | **dsh** | **14** | **7** | **1.5743859567612277** | **`ok=true` `selected`** |

结束原因合计：`process_timeout` 8、`transport_error` 6、`turn_error` 1、`selected` 1。

## 唯一一次走到留出的运行

`ac001-val-gepa-20261106a`：

| 量 | 值（`mean_lut_ratio`，越小越好） |
|---|---|
| 留出，被选中的候选 | **1.5743859567612277**（`feasible_rate` 1.0） |
| 留出，同一次运行内重测的基线 | **1.9255725086499347**（`feasible_rate` 1.0） |
| gate 逐次提交 | 1.4728758176399233 / 2.115500052744711 / 1.41424076208139 / 1.4049653218340448 / 1.2793068515212365，之后两次没有 aggregate |

同一次运行内重测出来的基线 **1.9255725086499347** 与七次独立确认的留出基线**逐位相同**，
所以这个留出数字和基线是可比的。

那十四条 method 声明里既有 GEPA 自己的两类（"GEPA rollout: the parent's own figure on
each instance"、"GEPA pre-promotion filter: the child's figure on each instance"），
也有框架自己的评测（"framework-owned evaluation of the staged candidate at the
experiment position"），还有 Agent 自己写的（"probe: local solver variants"、
一条 "Portfolio v3: structural BLIF validation …" 的组合策略）。六次
`unbilled_evaluation` 事件说明"先在不计费的地方量，再决定提不提交"这条路径真的走了。

账本 605 行，`gpu_s` 合计 0.0——`epfl6` 是 CPU 任务，这是对的。

## 这十六次运行证明了什么

**机制成立**（与[多层 RSI](../MULTILAYER_RSI.md) 的"机制是通的，收益没有被证明"
同一个口径）：一个外部算法的控制点能映射到本平台的操作位上，由平台调度、由框架拥有
评测、留下逐次 gate 分数和一次留出分数，并且留出基线在运行内被重测出来、与历史值
逐位一致。`ac001-val-gepa-20261106a` 一次就把这条链路从头走到尾。

## 这十六次运行不能证明什么

1. **不能比较三个算法。** 十六次里只有一次拿到留出数字，另外十五次 `ok=false`。
   没有留出数字就没有可比的量，gate 分数不能搬到留出上：在 `epfl6` 的配对对照里
   gate 更好的那一臂留出更差，两个名次完全相反（[发布说明](../RELEASE_NOTES.md)里
   列了那四个数）。
2. **FlashRSI 那三次说不了任何关于模型的话。** 三次都用 `codex` + `chat_completions`，
   而 `codex` 引擎只会说 `responses`，所以每一轮都在代理上拿到
   `404 unsupported_operation`，Agent 会话是死的。那三次运行里的 method 行和分数
   **是插件产生的**，不是一个模型产生的。这个缺陷已在 `a2b9f687` 修掉（引擎把自己的
   协议声明成类属性，`AgentProcessSpec` 在构造时就拒绝不匹配），但这三次运行是修之前的。
3. **十五次失败里没有一次是"算法不行"。** `transport_error` 和 `process_timeout` 都是
   基础设施侧的结束，不是算法给出了坏候选。所以这组运行对"哪个算法更好"是沉默的。

## 要让这组证据变强，缺的是什么

- 用修好协议声明之后的代码重跑 FlashRSI 那一臂，否则它一直是插件自说自话。
- `process_timeout` 占了一半，要先把它拆开：是 Agent 真的慢，还是会话静默
  （见[已知问题](../KNOWN_ISSUES.md)第 1、2 条，以及已授权但尚未接线的
  `inactivity_timeout_s`）。
- 每臂要多少个有效种子才谈得上比较，在 `epfl6` 上是量过的：留出的种子间散布是
  0.0775（1.6071099808957576 − 1.5295853601153182），把它当单臂标准差，两臂差的
  标准误是 `0.0775 × sqrt(2/n)`，n=3 时 0.0633——所以三个种子分辨不了比这小得多的
  效应。推导在[发布说明](../RELEASE_NOTES.md)里。这组运行的目的是证明机制，
  不是测算法差异，交接文档不应当被读成后者。
