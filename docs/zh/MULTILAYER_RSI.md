# 多层 RSI（分层栈）

一个多层栈在基础任务的**一条轨迹**上运行，每层恰好一个 Agent：

```
L3 运行（Agent）─┐
L2 运行（Agent）─┤ 每层是上一层的唯一子运行（children/<id>/run）
L1 运行（Agent）─┤ Lk 改进 L(k-1) 的 harness（AGENTS.md + skills/*.md）
L0 运行（Agent：GPQA 造数据 → 训练 MiniCPM → 提交评测）
```

* **只有 L0 被评测。** L0 的一轮 = 一次提交并评测（`eval.submit_attempt` /
  `train.submit` / `train.evaluate`），分数来自 L0 的 `monitor_trajectory.jsonl`
  中的 `submit` 事件。上层没有自己的评测，评测目标一律拒绝请求。
* **观察单位是 L0 的一轮。** L0 完成一轮后，它的 runner 在该 turn 结束时停住（hold），
  边界沿栈向上传递；之后各层**自上而下**行动：每个被激活的层审视自己上次改动以来
  L0 的分数与轨迹，修改下一层的 harness 或 pass，然后放行下一层。L0 带着 L1 的决定
  开始下一轮。未激活的层立即放行。
* **噪声判断交给上层 Agent。** 平台不做显著性处理；简报给出各轮分数与各层历史，
  是否归因由 Agent 自己判断。
* hold 期间 L0 的网关拒绝开始新一轮（错误码 `layer_review`）；`eval.wait` 等观察操作照常。

### 怎么判断 L2 的修改是否有效？

在默认的 `accepted="base"` 配置下，假设 L2 改了 L1 的 `AGENTS.md`，下一轮 L0 的分数上升了。这个分数衡量的是 L0 的表现。默认开启的 `propagate_up` 还会把这次修改同步到 L2 及更高层的 harness。

要单独检验 L1 改进 L0 的能力是否提高，可以在两组运行中都把 `propagate_up` 设为 `false`，从相同的 L0 harness 和历史记录出发，分别让修改前后的 L1 在相同预算下继续调整 L0。两组都让 L2 及更高层在后续各轮选择 `pass`，最后用新样例比较两组得到的 L0 harness。单条运行轨迹只能提供其中一组结果。

[Multivac-RSI 第 5 节](https://arxiv.org/pdf/2612.39353#page=15) 区分了修改产物和修改生成产物的程序。[Wang 等人的综述第 6.3 节](https://wkqdzkd.github.io/Awesome-Reliable-Self-Evolving-Agents/Diving_into_Reliable_Self-Evolving_Agents_A_Survey.pdf#page=45) 讨论了这类比较需要控制哪些条件。

## 分层不是平台组件

分层是 `multivac_rsi.loop_operations` 里的**一个注册算法对象**
（`src/multivac_rsi/loop_operations/layer.py`），和任务包自带的操作用同一种方式被选中、
解析、调用、记账。`layers.py` 已经退役，它那套自己的协调器、自己的 entry point 组和
一个什么都不评的评测条目，描述的不是平台的能力，而是改进一样东西的一种方法——
那正是算法。`multivac_rsi.loop_structure` 早就说清了一个层是什么：**一个覆盖整圈循环、
内部是另一圈循环（`newloop`）的操作**，所以它不需要自己的机制。`declare()` 就是把
这句话渲染成 `LoopStructure`：上层 Lk 是 change 填充上的一个 `newloop`（它覆盖
change 和 experiment——下层运行就是上一层眼里的「改」和「试」），加上
experiment→observe 上的一个操作（轮次边界就是这处连接）。

留在平台里的只有 `src/multivac_rsi/layer_link.py`，理由只有一个：
**一个层栈每层是一个操作系统进程。** L(k−1) 是一个带自己 Agent、自己 Gate、自己
评测会话的子运行，Lk 的 runner 走不进它的位置——那些位置正在另一个进程里由另一个
Agent 走。所以**声明会递归，执行不会压扁成一次**：最内层那圈在 Lk 这边是空结构，
对它跑一圈什么也不执行，这是对的而不是桩；Lk 真正拿到的是下层的轮次和结果
（`lower_rounds`、`lower_result`），它们声明在结构的 `available` 里，因为那是「这一圈
开始时就已经在手上的名字」。`layer_link` 就是这个跨越本身：在子控制 socket 上持有和
放行边界、把 harness 装进下层 Agent 绑定的工作区、授予进它的租约的 ssh。这些是设备和
租约的事，不是算法的事。

## 机制是通的，收益没有被证明

层栈按声明跑起来、层按轮次边界自上而下激活、上层真的改写了下层的 harness 并被下一轮
读到——这些有运行为证。**分层有没有收益是另一个问题，它没有被证明**：全平台只有一个
任务做过配对比较，那个任务上一共四个有效种子，分层相对它配对对照的优势大约是单臂
种子间噪声的五分之一，而且在那个任务上 gate 上赢的那一臂在 held-out 上输了。
数字、算法和核对方式见 [r1 发布说明](RELEASE_NOTES.md)第 1 条。本页其余部分描述机制，
不要读成效果。

## 激活（每层可配置）

`layers[k-1].activation` 决定 Lk 在哪些边界行动：

| 插件 | 选项 | 含义 |
|---|---|---|
| `schedule`（默认） | `first_round`（1）、`every`（1）、`max_activations` | 第 first_round 轮起每 every 轮一次 |
| `stalled` | `patience`、`first_round`、`min_gap` | 最近 patience 轮未超过此前最好分数时行动 |

自定义条件：在入口点组 `multivac_rsi.layer_activations` 注册类，`active(state) -> bool`，
state 含 `round`、`rounds`（各轮分数）、`activations`、`last_activation_round`。
这个组是**层算法自己的**选择点，不是平台的：平台的 `pyproject.toml` 从来没有声明过它，
现在也没有。层算法本身是一个注册在 `multivac_rsi.loop_operations` 里的算法对象
（`multivac_rsi.loop_operations.layer`），`layers[k-1]` 的这几项就是它在声明里携带的
options——`declare()` 是配置和 `LoopStructure` 之间唯一的转换处。

另有 `max_turns_per_activation`（默认 40，超出自动 pass）与 `activation_timeout_s`
（默认 21600 秒）。

## 决定、版本与回滚

上层 Agent 每次激活以一个决定结束：

| 命令 | 作用 |
|---|---|
| `multivac-rsi layer commit -m …` | 把 `layer/aNNN/lower_harness/` 作为新版本装入下一层 |
| `multivac-rsi layer commit-loop -m … --loop <文件>` | 下层是**配置循环**时，把一个新的循环结构装入下一层（`--loop-from-inventory <键>` 取 `.rsi/inventory.json` 里现成的结构） |
| `multivac-rsi layer pass -m …` | 保持下一层当前 harness |
| `multivac-rsi layer revert vNNN -m …` | 把更早的版本作为新版本重新装入 |

每层给下一层的 harness 都是只增不改的版本（`v000` 为初始），记录在
`<run_dir>/control/layer/versions/`，并镜像到工作区 `layer/versions/`。版本只在下一层
停住时安装；安装失败的版本不进入日志。新 harness 的全文随放行通知送到下一层 Agent
（DSH 不会在会话中途重读 AGENTS.md）。

观察命令：`multivac-rsi layer status|history|trajectory|trace|files|read`（`--layer N` 查看更下层），
允许时 `multivac-rsi layer ssh <lease> -- <cmd>` 进入下一层的租约（经下一层控制 socket，
私钥不进工作区）。基础任务结束后，每层自上而下有一次最终复盘激活：写
`layer/RETROSPECTIVE.md` 并 pass。

## 向上作用（`propagate_up`）

开启时（默认），Lk 对 L(k-1)（一个上层）的改动同时成为 Lk 及其上所有层的 harness：
所有上层共用同一种 harness。L0 的任务 harness 从不向上传播。上层在下一次简报中
看到自己的 harness 被谁、在哪一轮改动。关闭后各层 harness 互不影响。

## 配置（`layer` 这个名字登记在评测组里，但它什么都不评）

每个层栈配置一直写 `evaluation.plugin = "layer"`，所以这个名字必须继续能解析。它在
`multivac_rsi.task_evaluations` 里登记的角色是 `selection`——**它不打分**：它把层栈的声明交
给注册的算法对象（`multivac_rsi.loop_operations.layer`），并注册一个对每个请求都拒绝的评测
目标，因为基础任务的那些轮次就是整个栈唯一的评测。角色写在 entry point 自己身上，就是
为了不让读到这个名字的人以为它是个评测器。

```json
"evaluation": {"plugin": "layer", "options": {
  "base_config": "{config_dir}/layered_gpqa_base.json",
  "base_patch": ["{config_dir}/../config_fragments/framework_images_vllm_minicpm.json",
                 "{config_dir}/../config_fragments/inference_vllm_minicpm.json",
                 "{config_dir}/../config_fragments/gpqa_access_infer_setup.json",
                 {"task_setup": {"options": {"overrides": {"stop": {"mode": "attempts", "min_attempts": 20, "max_attempts": 20}}}}}],
  "layer_harness": "{config_dir}/../multilayer/layer/harness",
  "layers": [
    {"activation": {"plugin": "schedule", "options": {"first_round": 1, "every": 1}}},
    {"activation": {"plugin": "schedule", "options": {"first_round": 2, "every": 2}}},
    {"activation": {"plugin": "schedule", "options": {"first_round": 3, "every": 3}}}
  ],
  "propagate_up": true, "lower_ssh": true, "final_review": true,
  "budget": {"wall_s": 604800, "gpu_s": 250000, "lease_count": 300},
  "limits": {"timeout_s": 691200, "stop_grace_s": 900}
}}
```

`accepted` 声明**验收口径读哪一层，那一层就是 L0**：`"base"`（默认）是基础任务运行，
`"top"` 是最上面那层。取 `top` 时编号整体平移，最上层是 L0、它下面那次运行是 **L-1**，
再往下 L-2。栈高不随之变——`index`（= `len(layers)`）仍是绝对层数，`layers` 数组仍按
绝对位置索引（`lower_object` 的报错里给的就是绝对位置）；平移的只是零点，以及跟着零点
走的那些**名字**：简报里对下层的称呼、决策与对象 id、`author`、`produced_by`。默认
`accepted="base"` 时 `level == index`，所以既有配置和既有 ledger 身份串一个字不变。

两种零点交付的东西不同，这才是它需要被声明的原因。`accepted="base"` 的栈交付的是基础
任务的留出数字，上面的层是产生它的机械，于是判决就是下层封存的 `task_finalization.ok`
（嵌套栈递归到最内层）。`accepted="top"` 的栈交付的是**那一层自己的活**——它提交的
harness 或 loop——于是判决是"它下面那次运行到达了终态"，那次运行封存了什么写在 `lower`
和 `base` 里但不决定这一项。这就是负号的含义：L-1 是这次测量的一个部件，不是被测的东西。

`layers` 从 L1 往上列出；本运行是 `L{len(layers)}`。它的下一层是**同一份配置**少一层
（控制器以自身的 overlay 重新加载并截短 `layers`），直到 L1 的下一层 `base_config`。
`base_patch` 是作用于基础配置的合并补丁，按顺序应用；每项是对象，或补丁文件的绝对路径
（如访问预设，见 [RUN_ACCESS_POLICY.md](RUN_ACCESS_POLICY.md)），文件在启动时读入并记录。
`layer_harness` 是所有上层的初始 harness；L0 的初始 harness 是基础配置的
`agent.harness_profile`。`budget` 从本层划给下一层，`limits` 是下一层运行的超时与停止宽限。
`budget` 里未写的字段沿用下一层任务包的值，所以加轮数时要同时按轮数放大 `lease_count`：
GPQA 每轮约用 4 个租约（训练、评测、推理探测），任务包默认 50 只够约 12 轮。
租约被拒时，训练/推理服务的失败结果带 `compute_refused`（如 `budget`）和原因。
驱动模型接口暂时不可用（如网关过载返回 503）时，会话按 `RSI_DRIVER_RETRIES` 和
`RSI_DRIVER_RETRY_BACKOFF_CAP_S` 等待重试，计数在成功一轮后清零。示例设为 60 次、单次最多
300 秒，可容忍约 2.5 小时的连续中断；默认的 10 次、60 秒只够约 5 分钟。
Worker 读评测进度（`eval.status`）时若与 Host 的连接在回复前断开或超时，按 `RSI_GATE_STATUS_RETRIES`
次重试（默认 0，示例设为 20），每次等 `RSI_GATE_STATUS_BACKOFF_S`（默认 5 秒）乘以第几次，单次最多 60 秒；
这次读取不改变任何状态，Host 明确拒绝的读取不重试。
启动器把 `base_config` 绑定为内联配置（`{run_dir}` 等留给 L0 运行自己展开）。

## 示例

| 配置 | 说明 |
|---|---|
| `layered_gpqa_base.json` | L0：GPQA 权重任务（造数据、训练 MiniCPM、评测） |
| `layered_gpqa.json` | 四层栈（L0 + L1..L3），L0 用那三个 GPQA 访问片段、20 轮；L1 每轮、L2 每 2 轮、L3 每 3 轮 |
| `layered2_loop_epfl_lut6_synthesis.json` | 两层栈（L0 + L1），L0 是 EPFL LUT-6 上的一个配置化循环，L1 每轮可以换掉那个循环的结构；纯 CPU |
| `layered2_loop_epfl_lut6_synthesis_accepted_top.json` | 同一个栈，`accepted: "top"`：上面那层是 L0，循环那次运行是 **L-1**，验收读层自己的活 |

上层共用元任务包 `examples/task_packages/rsi_layer`，初始 harness 在
`examples/multilayer/layer/harness`。

```bash
python scripts/launch_example.py layered_gpqa <run_id>   # 默认用本机的站点配置
```

运行产物：每层 `control/layer/{history.json,activations.jsonl,versions/}`，工作区
`layer/{history.json,aNNN/,versions/,NOTES.md,RETROSPECTIVE.md}`；下一层在
`children/<id>/run`。
