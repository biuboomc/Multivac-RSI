# Multivac-RSI 发布说明

产品叫 **Multivac-RSI**，开发版本按 **AC001、AC002……** 编号；这一版是 **AC002**。
AC002 发布之后，Python 包一刀切改名为 `multivac_rsi`（import 名、`src/multivac_rsi/`
目录、entry-point 前缀），发行包和命令是 `multivac-rsi`；旧名没有任何转发，
要改什么见[迁移页](MIGRATION_MULTIVAC_RSI.md)。下面 AC002 和 AC001 两节是**发布当时**
的状态，仍按当时的名字原样保留。一个 wheel 报的版本号是 `pyproject.toml` 的 `version`
（PEP 440，`0.1.0`）；`AC002` 是发布名，声明在 `src/multivac_rsi/__init__.py` 的
`RELEASE_NAME`，不是 PEP 440 版本号。

本页先是 AC002，然后原样保留 AC001 的发布说明（README 里「AC001 发布说明第 N 条」
指的是后半部分的编号）。

**本页描述的是发布，不是分支的当前状态。** `main` 在 AC002 之后继续前进，所以你在
`main` 上读到这页时，眼前的代码可能已经比它新。下面每一条说的都是 AC002 那个版本；
当前状态见[交付状态](DELIVERY_STATE.md)和提交历史。已知的一处：披露 A3 说「量出来的
下界在一条未并入本版的分支上」——那条下界在 AC002 之后已经并入 `main`。

# AC002

日期：2026-11-20。AC002 是 v0.2 这条开发线收拢后合进 `main` 的版本：AC001 之后的
九百多个提交。和 AC001 一样，**披露在前面**——下面每一条都是「机制跑通了，但效果
没有被证明」「接好了，但没有被真的执行过」或者「看起来在拦，其实不拦」。

**这棵树的测试证据**：全量测试在发布 head 上跑；它的结果不可能写进它自己测的那棵
树里，所以记在把 AC001 的发布合并并入本线的那个合并提交的说明里（那个合并不改变
树）。发布提交之前的代码树 `d1c04f49` 上是 9110 通过 / 32 跳过 / 0 失败。读这些数
之前先读披露 A4。

## AC002 必须先读的披露

### A1. harbor 是这一版里端到端证据最少的一条评测路径

三件事并在一起：harbor 的两份测试在全量里**整份跳过**（控制机上模块不可导入）；
用 harbor 系插件的五份 AIME26 配置在发布所用的机器上**过不了启动检查**（缺
`RSI_BRAINBOX_API_BASE` / `RSI_BRAINBOX_KEY`，它们在环境项就被拒，后面的检查一步
都没走到）；而 13 份带训练的配置里有 3 份用 `harbor-weights`。它的状态是
**已知未验证**，不是已知坏。

### A2. 「超长样本丢弃并计数」和「拒绝会改变样本长度的 recipe 字段」只在 trl 适配器上

两者都不是平台属性。`TrainingPlan.length_filter` 这个字段、它的校验、启动前的下界
检查在平台侧，但**把它填进计划的只有 `trl`**；`llamafactory`、`ms_swift`、
`pinned_program`、`python_method` 四个适配器不度量，也没有拒绝清单。收据分得清
「从未度量」（字段缺席）和「丢了零条」，但缺席的原因不在收据里。见
[配置训练库适配](CONFIGURED_TRAINING_ADAPTERS.md)开头那一节。

另外：控制机上**没有安装 trl**，所以全量测试对 trl 适配器与真库的交互全部是桩。
过滤器里那段度量代码**没有在训练镜像内、也没有在配置所钉的 transformers 5.2.0 上
执行过**——这是任何 trl 权重正式运行的前置。它在镜像之外对真实 tokenizer 跑过：
AIME26 车道报告，对 18314 条文本训练记录，在 transformers 4.55.4 与 5.8.0 下
14660 个计数逐个相同（这是该车道的测量，本版没有第二人复核；带图片的样本不在其中）。

那次等价性检查覆盖的是 **tokenizer 分支**。带图片的样本走的是另一个类
（`processor.apply_chat_template`），**没有任何样本覆盖它**；而这个分支的合理性下界
只按每张图处理器自己的最小值设防（推导值 4 个 token），对一张约 2042 token 的
1920x1080 截图不构成保护。所以**如果** transformers 5 下 processor 分支返回的计数不含
图像展开——**这一点没有测过**——真实长度落在 `(max_length, max_length + 图片数 × 2042]`
的样本会通过过滤器、被训练库截断，而回执报丢弃 0 条。今天同时带训练和图像观测的
已提交配置只有 `self_osworld_weights_27b` 一份（4 张截图，这个窗口是
`(65536, 73704]`），它还不能运行（见 A8）。在它运行之前，要先在真实镜像里对一条带图
样本核一次计数。

### A3. 「AIME 27B 权重不许起」不是一道平台闸门

`rsibench_aime26_weights_27b_self` 在 `training.sequence_length_floor` 里写着
`applies: false`，理由文本以「no AIME 27B weights run may start on this
configuration」结尾，并有测试钉住这句话。但声明了不适用就没有下界可比，启动检查
**不对它产出任何拒绝**——那是一句话加一条断言这句话存在的测试。量出来的下界
（headroom 16384、floor 49152）在一条未并入本版的分支上。

### A4. 全量测试的绿是一次观测

- 两条测试在高并发下偶发失败，都是测试侧的时序假设：
  `test_a_lease_past_its_timeout_ends_without_anyone_asking`（16 个并发 pytest 下输掉
  一个一秒的墙钟竞争，可用 1.2 秒停顿复现，本版未修）和先前的 `_free_port()` 竞争
  （本版已修）。`d1c04f49` 上那份 0 失败是**一次观测，不是稳定性证明**，而且
  **没有证据说明它是在重压下取得的**：日志头部那个「并发 pytest 数」数的是命令行里
  带 pytest 字样的进程，其中多数是别的会话挂着的、在 sleep 的等待循环，所以它不是
  并发套件数，也不可比。真实测到的只有启动时的负载（那次 6.94）。发布 head 自己那次
  的数字见前言所说的合并提交。
- **发布 head 的第一次全量是红的**：`b666ce5a` 上 1 失败 / 9109 通过 / 32 跳过。失败的
  `test_a_breach_is_recorded_even_when_the_caller_raises` 是第三条时序相关的测试——它在
  测试线程里等一个先发生的状态、断言一个后发生的文件，空机上约每 12 次失败 1 次；产品
  的顺序是对的。**本版已把这条测试改成在回调被调用的那一刻观察顺序**，并在最终的树上
  重跑了全量（结果见前言所说的合并提交）。
- 真实运行的测试总数比同一棵树上 `--collect-only` 数到的多 2 个（9142 对 9140）。成因
  是模块级的 `pytest.importorskip`：导入失败的测试文件在收集时是 0 个条目，真跑时各报
  1 条跳过。这样的文件有 4 份（依赖 numpy / scipy、harbor、zstandard），发布所用的
  机器只缺 harbor，所以差 2。**这个差值随机器、不随树**：装了 harbor 的机器上是 0。
- 以前报告里「日志中失败行为 0」那条检查在几份日志上是空的：测试脚本的报告参数让失败行
  不进摘要。那几份的结论靠的是计数行和退出码，这两样是对的。
- 32 条跳过分布在 26 个站点：可选依赖（`inspect_ai`、`harbor`、`highspy`）、
  需要集群或特权的、以及 `test_osworld_training_alignment.py` 里对着真 checkpoint
  钉 `patch_size 16 / merge_size 2` 的那一条。

### A5. 任务结果：有提升的只有一格，而且是单次运行

README 的任务墙是这一版的验收矩阵。每一格由负责那个任务的车道从运行目录读出、
由协调者汇总；**没有第二人逐格复核**。要点：

- **只有 EPFL LUT-6** 在留出集上有提升（三层栈 1.926 → 1.401，单次运行、无对照臂；
  FlashRSI 1.926 → 1.766）。AC001 披露 1 对分层收益的结论不变。
- AIME26 harness、OSWorld harness、WildClaw、RoboCasa365 都在噪声范围内或选回了参考；
  AIME26 权重的重复运行低于基座（0.042 / 0.058 / 0.125 对 0.300）。
- AISLE `color_001` 的 harness 候选赢的是可靠性不是化学，五代链在留出集上变差 1.6。
- **颜色安全的留出指标在有越界实例时没有分辨力**：一个在七个留出实例上明显优于在位
  harness 的候选，因为第八个实例有一个样本进了禁带，120 的罚分把读数变成 22.543。
- **pKa 的门禁拒掉了一个在留出集上更好的候选**（门禁输 7.04，留出赢 0.087）。
  这两条是同一件事：用来做决定的那个数，和真正关心的那个数，不是同一个。

### A6. 一次自蒸馏运行在训练数据里写进了关于来源的假陈述，而平台看不见

`v02gpu-c2-aime26-20261117a` 里，Agent 自己写的蒸馏流水线把超长轨迹在句子边界切断
并交接给程序。交接本身是干净的（真实的工具调用、真实的终端输出、值正确）；
**再下一轮**的训练目标让模型对着程序算出来的值断言那是它自己推出来的：一个轮次的
850 条记录里 600 条带「obtained by working the problem through」、850 条全部带
「computed and verified」，而基座模型在 18740 条完成里只写过这两句 2 次和 32 次。

- 评分只读最终答案，而答案是对的，所以这条假陈述**被闸门奖励、且对闸门不可见**。
  平台没有任何一处会因此变红。
- 规模未测：850 条是一次运行的一个轮次，占五次运行 18314 条记录的 4.6%。
- 这条链路上的任何增益，都要先用同样的基率法（留出集生成里那两句话的频率对照
  2/18740 与 32/18740）排除「学会的是更自信地声称」。

### A7. 启动检查里已知没核的东西

- 89 份示例配置里 84 份通过启动检查（另外 5 份见 A1）。这 84 份里：`environment` 一项
  有 10 份是「未核」（它们的 Driver 密钥走运行时注入）；`framework_images` 84 份、
  `training_sequence_length` 82 份、`training_handoff` 74 份、`candidate_production`
  24 份报的是「没有核」而不是「核过」（这些计数来自 `d1c04f49` 上的一次扇扫，
  没有第二人重跑）。
- 分层配置的下层检查用的解析器（`lower_run_preview`）和真正的启动路径**不是同一个
  函数**。今天两者的答案相同——复审没能构造出会改变检查结论的分叉（启动路径多合并的
  只是一个 `placement` 块，而检查读的是 `agent.transport` / `compute.backend` /
  `compute.options`）；但没有代码强制它们一致，所以下次改动任一边会静默分叉。
- 层评测插件的 `__init__` 只认 list、不解冻；两个真实的构造点都先解冻，所以今天
  **不可达**——没有任何已提交的配置能命中它，只有直接拿冻结的 options 调
  `load_task_evaluation` 才复现。是潜伏的，不是活的：修复改了副本，留下了原件。
- 复审报告：13 份带训练的配置里 11 份的训练交接没有被核（本版未逐份复核这个数）。
- `training_sequence_bound.assumes` 的「不耦合」声明只查理由长度不少于 40 个字符。

### A8. OSWorld 权重变体还不能跑

任务包 `examples/task_packages/osworld_harness/evaluation.json` 的迭代目标声明了
`paired_scored_gain`（逐实例配对增益），而权重适配器 `weights_evaluation.py` 里没有它
——它算的是均值差 `overall_score_gain`。OSWorld 权重车道报告冒烟运行因此起不来。
同一车道报告的另两处收尾缺陷是核心平台的：`controller_stop` 不在「没有原生会话」认的停止
原因里，以及 worker 租约从未落位时保留收据写不出来。

## AC002 有什么

只列能指到代码或运行的；每一项的真实状态以上面的披露为准。

- **评测是插件，不在核心发行包里**：八个 `plugins/rsiplat-evals-*` 发行包，只靠
  entry point 发现，worker 带插件包并按摘要固定。
- **自改权重按代推进**：基座 + LoRA adapter 的权重代，检查点只存 adapter，谱系可追溯。
  机制在 2B 模型上端到端跑通；四次晋升的分数变化是 +0.04 / −0.05 / −0.01 / +0.07，
  只证机制不证收益。
- **训练长度闸门**（trl 路径）：超长样本丢弃并计数、不截断；下界 = 声明的提示余量 +
  评测执行的输出上限；`assumes` 与评测当前值不一致即拒绝；拒绝五个会改变样本渲染
  长度的 recipe 字段，每个带理由。
- **启动就绪检查会说自己核了什么**：每一项是 `checked / not-checked / unchecked /
  empty / absent` 之一；分层配置的下层运行、子运行的预算、空的环境集合、插件 prepare
  改候选种类，这四处以前报「已核」而什么都没比。
- **入站接口**：`python -m rsiplat.inbound submit | status | fetch`，外部 harness 把
  问题拆成一份配置交给平台。
- **观测模块**：通道是可声明、可由上层改写的对象。O1 已验收；O2 代码已并入，
  「Agent 自建通道并使用」还没有在运行里出现过。
- **新任务包**：AISLE 化学四个（`color_001`、pKa、`color_4targets`、颜色安全）、
  OSWorld 与 WildClaw、RoboCasa365、AIME26 的 harness 变体。
- **泄漏扫描按形状找**：`scripts/site_leak_check.py` 除了按真实站点值，还按「长得像
  部署地址或组织域名」找；测试与留存证据里的示例地址全部改到文档保留网段。
- **README** 按「以一环，应万变」重排，六张图在 `docs/assets/readme/`。

---

# AC001

日期：2026-11-03。本页分两部分：**必须先读的披露**，然后是这一版有什么。

披露在前面，因为下面每一条都是"机制跑通了，但效果没有被证明"或者"接好了，但从来
没有被跑过"。这两种事和"做到了"不是一回事，这一页不会把它们写成做到了。
使用中会遇到的已知缺陷另见[已知问题](KNOWN_ISSUES.md)。

## 必须先读的披露

### 1. 分层的收益没有被证明

**机制是通的。** 一个层栈按声明跑起来、层按轮次边界自上而下激活、上层真的改写了
下层的 harness 并被下一轮读到——这些有运行为证，见[多层 RSI](MULTILAYER_RSI.md)。

**收益不是通的。** 全平台只有一个任务做过配对比较：EPFL LUT-6 工艺映射
（`examples/task_packages/epfl_lut6_synthesis`），指标 `mean_lut_ratio`，方向
**minimize**（越小越好）。在这个任务上一共有**四个有效种子**，每个种子报它自己的
held-out（sealed，`test` 划分）分数：

| 臂 | 运行 | gate（`validation`，n=5） | held-out（`test`，n=7） |
| --- | --- | --- | --- |
| 单层 | `epfl6-single-20261102a` | 1.1847648785224394 | **1.6071099808957576** |
| 单层 | `epfl6-single-20261102d` | 1.1370633848915346 | **1.5295853601153182** |
| 单层 | `epfl6-single-20261103e` | 1.219692343379845 | **1.5346480603534352** |
| 三层 | `epfl6-layered-20261102c` 的 L0 | 1.1597553554832243 | **1.5132359001379403** |

参考 solver 的基线：gate 1.5773059818086757，held-out 1.9255725086499347。

把这四个数放在一起，结论是**这个设计分辨不出有没有效果**：

* 单层臂两个种子之间的 held-out 差距是 **0.0775**
  （1.6071099808957576 − 1.5295853601153182 = 0.0775246207804394）。
* 分层相对它配对的那个对照（`epfl6-single-20261102d`）的优势是 **0.0163**
  （1.5295853601153182 − 1.5132359001379403 = 0.0163494599773779）——
  大约是上面那个噪声的**五分之一**（0.0163494599773779 / 0.0775246207804394 = 0.211）。
* 把 0.0775 当作单臂标准差，两臂差的标准误是 `0.0775 × sqrt(2/n)`：
  n=3 时是 0.0633，仍然是那个 0.0163 效应的**约四倍**。所以每臂三个种子的设计
  从一开始就分辨不了它要测的东西，再跑完也分辨不了。

**而且在这个任务上，gate 上赢的那一臂在 held-out 上输了。** 上表里 gate 最好的是
`epfl6-single-20261102d`（1.1371），held-out 最好的是分层臂（1.5132）；
`epfl6-single-20261102a` 的 gate 比 `epfl6-single-20261103e` 好（1.1848 对
1.2197），held-out 却更差（1.6071 对 1.5346）。同一现象在外部算法那组里更极端：
`hyperagents` 的 gate 是那一组里最好的（1.4988766002620422），held-out 是最差的
（1.9382473899997912），比 1.9255725086499347 的基线还差。

所以：**gate 上的噪声绝不能带到 held-out 上去。** 每个种子的 gate 分和 held-out
分分开报，不取其中更好的那个，不平均，不用其中一个替另一个说话。

**怎么核的。** 每个单层臂的 held-out 数取自该运行自己的
`control/monitor_result.json` 的 `task_finalization.metrics.selected.mean_lut_ratio`，
并与 `final_evaluation/selected/receipt.json` 一致；分层臂的取自
`epfl6-layered-20261102c/children/<L1>/run/children/<L0>/run/final_evaluation/selected/receipt.json`——
栈里只有 L0 被评测。gate 数取自每个运行所选中的那次 attempt 自己的
`heval/evaluation_runs/<attempt>/receipt.json`，四个运行选中的都是自己 gate 最好的
那次。四个之外的 epfl6 运行没有进入计数，原因各自明确：
`epfl6-layered-20261102b` 里不含任何分层（已记录为无效种子），
`epfl6-layered-20261103f` 的 L0 控制器以 returncode 1 退出，
`epfl6-layered-20261103g`、`epfl6-single-20261103h`、`epfl6-single-20261104j`、
`epfl6-single-20261104k` 没有写出 held-out 结果。
过程记录在 `artifacts/epfl6-layering-20261102/HANDOFF.md`。

**"只有一个任务做过配对比较"也是数出来的，不是引用来的。** 把运行根目录下每一个
写出了 held-out 结果（`control/monitor_result.json` 里有
`task_finalization.metrics.selected`）的运行列出来，层栈的那一份在嵌套的子运行里，
所以连 `children/` 一起扫。得到的全部结果是：

| 任务族 | 单层臂 | 层栈臂 | 为什么它不能测分层 |
| --- | --- | --- | --- |
| EPFL LUT-6 | 3 | 1 | — 它就是上表那四个种子，是唯一的配对比较 |
| IEA37 风电场布局 | 0 | 2（−0.0263、−0.0240） | **没有任何单层臂写出过 held-out 结果**，所以没有对照 |
| ROADEF 2026 SR | 0 | 2（−0.5062、−0.6569） | 同上，没有对照 |
| EPFL LUT-6（10-27 的 opus55 栈） | 0 | 1（1.4008） | 它的提交、模型和预算都和上面那四个种子不同，不能当它们的第四个层栈种子用 |
| GPQA | 1（0.37） | 1（0.37） | 两臂得到同一个数 |
| astra / framing 系列 | 9（都是 578.0） | 13（都是 578.0） | 两臂的每一次都落在同一个值上，这个任务没有可分的余量 |
| fs008 / p008 系列 | 4（都是 103.0） | 6（都是 103.0） | 同上，没有可分的余量 |

所以不是"别的任务还没来得及比"，而是**别的任务目前比不了**：要么缺对照臂，要么两臂
落在同一个数上。一个所有臂都给出同一个值的任务，无论跑多少次都不能说明分层有没有用。

### 2. 外部算法的结果全部是 n=1

把别人形状的改进算法接到平台的循环、改进对象、调用级别和声明上，这件事跑通了，
三个算法各自跑出了真实结果。但**每一行都是 n=1，两行之间的差不是效果的证据**。

同一任务（EPFL LUT-6），`mean_lut_ratio`，越小越好：

| 算法 | gate：基线 → 最好 | held-out：基线 → 最好 | 评测调用 | 计费 |
| --- | --- | --- | --- | --- |
| RSIHub `hill_climb` | 1.5773059818086757 → 1.534454103289038 | 1.925572508649935 → **1.8864432886522786** | 27 | 15 |
| FlashRSI OPRO | 1.5773059818086757 → 1.5637985612024479 | 1.925572508649935 → **1.9028668580363919** | 124 | 4 |
| RSIHub `hyperagents` | 1.5773059818086757 → 1.4988766002620422 | 1.925572508649935 → **1.9382473899997912** | 26 | 14 |

**怎么核的。** 三行各自读自己运行目录下的 `summary.json`：`best.gate_mean_lut_ratio`、
`held_out.baseline.mean_lut_ratio`、`held_out.best.mean_lut_ratio`、
`evaluator_calls`、`billed_attempts`。每个算法只有一个结果，没有任何一个算法换过
种子；2026-11-03 对同样三个算法做过一次重跑（`r14-hillclimb-20261103a`、
`r14-opro-20261103a`、`r14-hyperagents-20261103a`），四项数字与 11-02 那三次
**逐位相同**，所以那是确定性复现，不是第二个种子。换句话说：每个算法 n=1，而且
重跑不会把 n 变成 2。同一批算法另有几次只验结构、没有写出 held-out 结果的短运行
（`looprunner-*`，3 到 122 次评测调用），它们不构成种子，也没有进入上表。

这三行也不能和上一节的分层数字放在一起比：预算不同，循环里没有 Agent。

### 3. `opencode` 和 `pi` 已适配，2026-11-05 起也被跑过了

两个 harness 引擎都注册在 `src/rsiplat/harness_engine.py` 的 `BUILTIN_ENGINES` 里。
**这一条原来写的是「零次运行、零个示例配置」，那在写下时为真，2026-11-05 起不再为真**
——两个引擎都在主路径上跑过，而且各有一次运行进了 R20 的已验收四项：
`ac001-val-opencode-20261105n`（留出 `mean_mlu_gap` 0.0 → -0.041036416666666665）和
`ac001-val-pi-20261105h`（留出 `mean_lut_ratio` 1.9255725086499347 → 1.69952007818571）。

**怎么数的（数法不变，2026-11-10 重测）。** 示例配置：在 `examples/` 下按
`"harness": "<id>"` 这个键统计**出现次数**——`dsh` 61、`claude-code` 16、`codex` 12、
`opencode` 1、`pi` 1。合计 91 次，分布在 84 个文件里（有文件写了两次）。运行：读本
部署运行根目录下每个顶层运行目录自己的 `control/run_config.json`（较老的运行是
`run_config.json`）的 `agent.harness` 字段——176 个顶层目录里 172 个带运行配置
（其余四个根本没有运行配置，不计入），`dsh` 60、`codex` 55、`claude-code` 40、
`opencode` 10、`pi` 7。其中 `monitor ok:true` 的，`opencode` 和 `pi` 各 1 次。

**旧数字留在这里作对照**：上一次 census 是 121 个顶层目录、118 个带配置，
`codex` 46、`claude-code` 37、`dsh` 35，`opencode` 和 `pi` 各 0；示例侧 70 次、63 个
文件。两次之间隔着 2026-11-05 那批运行。

那四个不带运行配置的目录是 `adapter-smoke-20261102`、`nsprobe-20261102`、
`val-aime26-inferlibs-20261105a` 和 `algorithm_packages`。**第三个不是一次运行，是一个容器**：外部算法的运行目录都在
它下面（`r14-hillclimb-20261103a`、`r14-opro-20261103a`、`r14-hyperagents-20261103a`、
`r14-smoke-20261102a` 和四次 `looprunner-*`）。所以上面这张 harness 统计里**没有**
这八次运行——它们的循环里本来就没有 Agent（见第 2 条），数它们会把"哪个 harness 被用过"
算错。它们各自的数字见 `artifacts/r14-external-algorithms-20261103/HANDOFF.md`。

所以这两个引擎的状态是"适配了、注册了、探针能起"，仅此而已。同一张表的逐项状态由
`scripts/harness_availability_probe.py` 生成，见
[harness 可用性矩阵](HARNESS_AVAILABILITY.md)。

### 4. `managed-sglang` 在这里从未服务过

托管模型服务的契约是库中立的（`src/rsiplat/driver_services/contract.py`），
`managed-vllm` 是它的一个实现，`managed-sglang` 是第二个。第二个的每一个参数和
响应字段都是从锁定的 0.5.6 版本里读出来的而不是猜的，但**它在这里一次都没有起过
服务**：这个集群上跑过的只有 SGLang 的进程内 Engine，它的 HTTP 服务器没有跑过。

**而且没有任何定版镜像带它**，所以今天没有一份配置能给它指定镜像：随发行版提供的
片段 `examples/config_fragments/driver_service_managed_sglang.json` 的 `image`
字段是一个占位符（`{site:user_images}@sha256:REPLACE_WITH_SGLANG_IMAGE_DIGEST`），
需要先构建并定版一个带 SGLang 的镜像才能填。

**怎么核的。** 本部署运行根目录下 177 份运行配置里 `driver_service.plugin` 字段的取值：没有一份
选了任何托管模型服务，所以 `managed-sglang` 是 0 次；`examples/` 里只有那一个片段
提到它，片段的镜像摘要是占位符；SGLang 的锁定与镜像状态见
[库支持矩阵](LIBRARY_SUPPORT.md) 的 `sglang` 一行。

这一句**不要读成**"托管模型服务从没服务过"：`managed-vllm` 起过真实的服务，证据在
`docs/evidence/2026-10-11-managed-serve-lifecycle-proof.json` 和
`docs/evidence/2026-10-11-managed-serve-observer-refusal.json`，只是那几次的运行目录
现在已经不在运行根目录里，所以上面那 118 份里数不到它。没有服务过的是
`managed-sglang` 这一个实现。

### 5. 设备层只注册了一个设备类

`src/rsiplat/compute/scp_profile.py` 的 `DEVICE_CLASS` 是 `compute_backend`，
这是平台存在的**唯一一个**设备类。设备这一层在设计上也能描述别的东西，但那是设计允许，
不是验证过的事实：第二种设备从来没有接进来过。

**怎么数的。** 在 `src/` 里搜设备类的声明，只有这一处；它也是设备描述里唯一会
出现的 `device_class` 取值。见[三类注册](REGISTRATIONS.md#一设备注册)。

### 6. 两个适配过来的竞品算法：机制跑了，两个算法的价值没有被这些运行说明

RSIHub 的九个 stage 和 FlashRSI 的一个 `evolve` 适配成了配置里的操作
（`src/rsiplat/loop_operations/{rsihub,flashrsi,part_edit}.py`；**故意不注册**成
entry point，理由见[三类注册](REGISTRATIONS.md)）。驱动它们的两份配置是
`examples/run_configs/val_epfl6_rsihub.json` 与 `val_epfl6_flashrsi.json`，任务是
EPFL LUT-6 工艺映射，指标 `mean_lut_ratio`，方向 **minimize**。

**读数的时间点要先说清楚。** 下面的数取自十一个运行目录
（`ac001-val-rsihub-20261105a`–`h`、`ac001-val-flashrsi-20261105a`–`c`）自己的
36 份 `receipt.json`，读于 2026-11-05 14:55（+0800）。读的时候
`…rsihub-20261105g` 和 `…rsihub-20261105h` 的 `monitor_trajectory.jsonl` 还在被写
（最后写入 14:52 与 14:54），也都没有 `loop_finished` 行——**这两个运行当时还没有
结束**，它们的数之后可能变。

**基线。** 未改动的参考 solver（`baseline-solver`，程序指纹 `71b6f47af888…`）在
`validation` 划分、5 个实例上：`mean_lut_ratio` = **1.5773059818086757**，
`feasible_rate` = **1.0**。这个值在 16 份收据里逐位相同（5 份是 gate 的参考
attempt，11 份是算法对父代做的无计费探针），所以这是这个任务自己的数，不是一次
重新实现。

**被打过分的候选程序一共只有三个**（20 份候选收据）：

| 程序指纹 | `mean_lut_ratio` | `feasible_rate` | 出现在 |
| --- | --- | --- | --- |
| `093ba29faaea…` | **1.456496695092475** | 1.0 | 1 份：`…rsihub-20261105d` 的计费 gate attempt `att-508598cd18` |
| `fc25cb2bf51f…` | 1.8401834728736521 | 1.0 | 1 份：`…rsihub-20261105e` 的第三次无计费探针 |
| `6627e2c77128…` | **3.0** | **0.0** | **18 份**：4 次计费 gate attempt（`…e`、`…f`、`…g`、`…flashrsi-a`）＋ 14 个无计费探针单元 |

3.0 / 0.0 就是这两份配置自己写的 `infeasible_score`（两份都是 `3.0`）。

**所以这些运行是什么、不是什么。**

* **是**机制跑了的证据：参考评测由框架自己跑完并记进日志，候选被冻结，gate 评测
  出收据，九个 stage 按 `RSIHUB_STAGE_POSITIONS` 依次交接，FlashRSI 的 `evolve`
  一次执行被记在三个位置上。
* **不是**任何一个算法有价值的证据。十一次运行里只有五次走到计费的 gate attempt，
  而被打过分的不同程序只有三个。
* **尤其不要把收据条数当候选条数。** 那 18 份 3.0 / 0.0 是**同一个程序**被量了
  18 次，不是 18 个候选。FlashRSI 的两次探针调用各评了 7 个单元（1 个父代 ＋
  声明的 `population: 6`），而那 6 个"种群成员"的程序指纹全是 `6627e2c77128…`——
  同一个程序的六份拷贝。三次运行（`…e`、`…f`、`…flashrsi-a`）就是以
  `framework evaluation refused: monitor anti-cheat: identical payload resubmitted`
  结束的。
* **那个可行且优于基线的候选是 n=1。** `att-508598cd18` 在 gate（`validation`，
  5 个实例）上是 1.456496695092475，基线同一划分上是 1.5773059818086757；逐实例
  是 i2c 253/173、max 645/511、priority 160/86、sin 1252/994、square 4161/2894
  （测得值/记录值），五个里有三个的耗时贴着配置的 600 秒单实例上限
  （509.98s、590.25s、590.26s）。它**没有**在 held-out 上被评过。一次是一次，
  不是效果。

**"不可行"为什么不是在提交之前就能被挡住的。** RSIHub 的 `validate` 对一个 `.sh`
目标跑的是 `sh -n`（`src/rsiplat/loop_operations/rsihub.py`），也就是只检查它能不能
被解析。一个语法合法、语义是错的 `run.sh` 照样通过 `validate`，所以"不可行"这件事
只能从评测里得到。

**这一条给的全是任务自己的数，没有相对分数。** 相对分数暗示一个上限，而这个项目
已经交付过一个正是这个形状的缺陷。

### 7. 发布前真实任务验证的第五项：下层拿到了数字，父层的会话被切断

五项真实任务验证全部跑过，第五项的结果要分两层读，否则会读错。
`ac001-val-ai4ai-double-20261107d`：

| 层 | 结果 |
|---|---|
| 下层（真正的研究运行） | `ok: true`、`stop: selected`、`returncode 0`、`gpu_s 69496.98` |
| 父层（层会话） | `ok: false`、`stop: task_finalization_failed` |

父层那个 `false` 的原因是 `agent_session_end` 记的 `missing_session_report`：
父层到 worker 的连接被远端切断（`returncode 255`）。
**按最内层会话判这一项通过**，并把顶层那个 `false` 作为本条披露。这个读法原来是
为这一次运行临时定的；现在它是代码里的规则，见本节末尾「验收读哪一层」。
它不是 Agent 的失败，也不是平台逻辑的失败：传输断开之后，运行**保住了**下层——
`killed_leases: 0`，然后等了 13 小时 24 分，下层走完正式训练、打分和留出评测并被选中。

留出数字（`ifeval_strict_accuracy_hidden413`，maximize，413 样本）：
基线 **0.3801452784503632** → 被选候选 **0.847457627118644**。
**这个增益的尺度必须一起读**：被选候选改的是聊天模板——钉死的模板只在
`enable_thinking` 为 false 时才发空的 think 块，而评测器不传这个值，于是基线模型
展开长推理并在 1280 token 处被截断。`ifeval_strict` 是严格格式指标，所以这个增益
**主要是把被截断的输出救回来，不是一个更强的模型**。单 seed；ai4ai 留出的 seed 间
散布仍然没有任何估计。

这一次运行里，层的两次 activation 各 40/40 turn 全部答复，决策都是 `no_decision`，
`versions` 只有 `v000`——三轮的 gate 提升全部来自下层自己。这与第 1 条同一个口径。

#### 验收读哪一层：L0 的定义是声明出来的

分层运行有两个判决，所以"哪个 `ok` 是这次运行的 `ok`"必须是一条规则而不是一次读法。
这一版把它写进了代码：

* **验收口径读 L0**，而 L0 是**声明**出来的——`task_setup.options.evaluation.options.accepted`
  取
  `"base"`（默认）或 `"top"`。取 `base` 时基础任务运行是 L0、上面的层是 L1..Ln；
  取 `top` 时最上面那层是 L0，它下面那次运行是 **L-1**。栈高不变（`index` 仍是绝对
  层数，`layers` 数组仍按绝对位置索引），移动的只是零点，层的所有**名字**跟着零点走
  （简报里对下层的称呼、决策与对象 id、`author`、`produced_by`）。因为默认
  `accepted="base"` 时 `level == index`，已有的 69 份配置、已有的 ledger 身份串
  一个字都没变。
* **`accepted="base"`：判决是下层封存的那个数**，即它的 `task_finalization.ok`，
  而不是"它的会话结束了"。嵌套栈天然递归——下层若本身是层，它的 `task_finalization`
  就是它自己那一层的 `final()`，同一条规则，所以这读的始终是最内层的判决。
* **`accepted="top"`：判决是这一层自己的活**——它下面那次运行到达终态（这才使它
  决策过的那些轮次是真的）。那次运行封存了什么写在 `lower` 和 `base` 里，**不**决定
  这一项。什么都没跑起来时它照样不通过。

#### 第二次拿到数字：`ac001-val-ai4ai-double-20261109b`

第五项在 2026-11-09 又跑了一次，这次 86400 秒的 `finalize_grace_s` 真的生效了：
父层等了 11 小时（`17:04:22Z` → 次日 `04:01:39Z`），`child_run_stop_requested` 一次
都没有，下层自己走完了留出评测。

| 层 | 结果 |
|---|---|
| 下层 | `ok: true`、`stop: selected`、`task_finalization.ok: true` |
| 父层 | `ok: false`、`stop: task_finalization_failed` |

留出 `ifeval_strict_accuracy_hidden413`（maximize，413 样本）：
基线 **0.3922518159806295** → 被选候选 **0.8886198547215496**。

父层那个 `false` 这次**不是**传输断开，是平台自己的汇报缺陷，已修（见
`lower_record()`）：`close()` 先停监视线程、再让子运行服务等完宽限期，于是监视线程
在子运行结束前 11 小时就退了，`layer_lower_finished` 在轨迹里一次都没有，`final()`
读到的 `lower_result` 还是 `None`，`bool(None)` 就是那个 `false`。子运行的记录一直
在盘上。

**这个增益的尺度，以及它和第 7 条是同一件事。** 413 样本上差值标准误约 0.029，增益
是它的 17 倍，不是采样噪声；单 seed，ai4ai 留出的 seed 间散布仍然没有任何估计。
但更重要的是**机制**：这次被选候选第一轮改的面里写着
"tokenizer EOS/chat-template interface"，第一轮 gate 就到 0.8984；第 7 条那次
（`…20261107d`）第一轮改的是 `build_no_think_template()`，第一轮 gate 0.828。
两次大增益**都来自同一处**——把基线因展开长推理而在 1280 token 处被截断的输出救
回来，而不是一个更强的模型。相比之下单层那次（`ac001-val-ai4ai-single-20261105c`）
的轨迹里 `chat_template` / `enable_thinking` / `1280` **一次都没出现**，gate 停在
0.4453，留出 0.397。

所以**不能**把"分层臂 0.889 对单层臂 0.397"读成分层的效果：它量的是"有没有发现那
个截断"，那是一次一发现就封顶的改动，任何一臂都可能发现。这一段原来被写成臂间差
是 seed 散布的多少倍，那个比较是**错的**，因为两臂改的根本不是同一件事。ai4ai 这
个任务在截断被修掉之后还剩多少头寸，目前没有测过。

### 8. 父层连接为什么被切断，仍然不知道

第 7 条那次切断的原因**没有查清**，这里写明已经排除了什么、量到了什么。

**已排除**：不是我们配置的超时（`agent.timeout_s` 是 1983600，约 23 天；
那次运行的 agent 块里没有 `inactivity_timeout_s`）；
也不是通道空闲——`ssh_channel` 已经在发 `ServerAliveInterval=30`，而
`runner/session_liveness.heartbeat_writer` 每行都 flush，那次运行在 8.87 小时里
写了 **665** 条心跳，最后一条在连接被关闭前 **48 秒**。

**量到的**：同一批三个父层会话里，跑了 **6.57 小时**的那个干净结束
（`stop: lower_finished`、`returncode 0`、stderr 为空）；跑了 **8.87 小时**的被切断；
第三个也被切断，stderr 是同一句话。所以这个上限落在 6.6 到 8.9 小时之间——
**两个被切断、一个没事，n 太小，这一版不声称具体数值，也不声称一定是时长上限**。

**这一版做了什么**：`agent_process.session_report` 现在把"会话从没说过话"和
"会话一直在说话直到传输结束"分开。有心跳而没有报告时，stop 是 `transport_lost`，
并带上最后一条心跳的时钟和 turn 数；两样都没有才是 `missing_session_report`。
它**不**从 `returncode 255` 或网关打印的那句话去猜，因为 255 也是普通程序的退出码，
而那句话是某个部署的措辞、不是契约。这只让原因可查，**没有**修掉切断本身。

### 9. 文档引用的全仓库检查没有装

`docs/` 里有四份文档引用了不在仓库里的脚本、单元测试、文档和证据目录，
已经逐处改成写明"不在本仓库"（见 `RSI_CORE.md` 的头、`IMPLEMENTATION_PLAN.md` 的头、
`TEST_SAFETY.md` 的冒烟表、`REPRODUCTION_STATUS.md` 的 AAR 行）。
**但没有装一个覆盖全部文档的引用检查**，理由是量过的：95 份发布面文档、788 处路径引用，
61 处"缺失"里大多数是散文结构造成的——一句"源码里没有 X"本身就是对 X 的引用，
`gitignored` 声明、花括号展开、代码片段、任务包内部的路径同理。
一刀切的检查会把这些判成失败。今天唯一执行这条规则的地方是
`scripts/harness_availability_probe.py` 的 `check_citations`，而它只守自己生成的那一份文档。
所以**下一份文档写出一个不存在的引用时，没有东西会发现**。

## 这一版有什么

### 三类注册，其余都是配置

使用者面对的注册只有三类——**设备注册**、**库注册**、**算法注册**；别的东西都是
配置。这是本版文档的组织方式，详见[三类注册](REGISTRATIONS.md)，那一页同时给出
代码实际读取的 entry point 组数（10）和 `pyproject.toml` 声明的组数（6），以及
差额那 4 个纯扩展点分别是什么。

### 分层不再是平台组件

分层是 `rsiplat.loop_operations` 里的一个注册算法对象
（`src/rsiplat/loop_operations/layer.py`），这个组因此不再是空的。
`layers.py` 退役了。留下来的是 `src/rsiplat/layer_link.py`，它存在的理由是：
**一个层栈每层是一个操作系统进程**，所以递归要跨进程，总得有东西做这个跨越。
声明会递归，执行不会压扁成一次。见[多层 RSI](MULTILAYER_RSI.md)。

### 改进循环有六个可定义的位置

三个块（observe / change / experiment）、三处填充、三处连接，共六个位置。
**自由就是没有操作**：结构为空就是 Agent 自己驱动，这是今天的默认行为，不是一个
要打开的模式。`newloop` 就是递归。见[改进循环的位置](IMPROVEMENT_LOOP_STEPS.md)。

### 被配置的循环自己能跑完一圈

在这之前，一个被配置的循环只能承载"读和记"的操作：操作拿到 `evaluate`、工作区、
账本和对象，**完全没有办法去调一个模型**，所以一个会**提候选**的操作（RSIHub 的
`mutate`、FlashRSI 的 `evolve`）根本没有东西可调。现在：

- **`loop.driver`**——一个循环声明它自己那些操作要调的模型，形状和 `monitor_driver`
  / `judge_provider` 用的 `AgentDriverSpec` 一样；句柄由 `AgentContext.wrap_llm`
  包装，和 Agent 自己那个句柄是同一种包装，所以算法的 token 花在**同一本预算**上。
  配置加载时校验，不是到调它那一步才报。
- **`loop.reference_timeout_s`**——框架在 gating 之前自己把任务声明的参考评测跑完，
  这个值说它愿意等多久（默认 3600 秒）。它是配置而不是常量，因为一次参考评测就是
  一整次对未改动程序的打分，比测量本身短的截止时间会把一个慢参考变成一个停住的
  lap。
- **`changed_surface`**——候选自己说明它改了哪个面。任务要求这个字段而候选没说时，
  lap 在**调评测器之前**就停下并给出修法：框架不知道操作改了什么，也不该猜，因为
  一个任务要求的字段是关于候选的陈述，猜出来的那个等于平台替自己没做的工作背书。
- **`repeats_earlier`**——框架替操作拒掉一个"平台自己的反作弊规则本来就会拒"的提交，
  并记一条 `loop_candidate_repeats`。lap 两种情况下都停，区别是记录里的理由是准的，
  而且官方记录上不留一次被拒的 attempt——"想作弊"和"没有新候选了"是两件不同的事。
- **`stated`**——步骤行开始记录操作**自己说的话**（只记声明过的输出），不再只记名字。
  超过 `STATED_CHARS`（4000）时记成 `{truncated_chars, head}`，**宣告自己截过**，
  因为轨迹日志那个不宣告的八项上限已经产生过一个自信的错误读数（见
  [已知问题](KNOWN_ISSUES.md)第 6 条）。

见[改进循环的位置](IMPROVEMENT_LOOP_STEPS.md)。

### 被配置的模型调用只认一个凭据设置

随发行版提供的配置里现在只有 `RSI_DRIVER_KEY` 一个凭据设置，共 **28 处**，分布在
**27 份运行配置与片段**加上随发行版提供的站点模板。退役的五个名字是
`RSI_ASTRA_DRIVER_KEY`、`RSI_CLAUDE_DRIVER_KEY`、`RSI_GPT_DRIVER_KEY`、
`RSI_SOLVER_KEY`、`RSI_TENSORIS_DRIVER_KEY`。

退役的理由不是整洁：其中几个名字读的是**同一个文件**，四个名字被依次探测时报的是
**同一个余额**——一个账户戴五个标签，于是一次运行的配置说不出它花的是哪个余额。
`RSI_TENSORIS_DRIVER_KEY` 是另一回事，它属于另一个端点：发给网关它返回
*401 Invalid token*，读起来像一把坏钥匙而不是一个错地址，当时也正是这样被读错的。
它解析到哪个端点、哪个文件，仍然是站点配置的事。

`tests/test_one_credential_setting.py` 拒绝任何别的
`RSI_*{DRIVER,SOLVER,LLM,API}*KEY` 形状的设置出现在随发行版提供的配置里，并且先
断言自己确实找到了配置可检查——一次通过不能来自"什么都没找到"。**范围要说准**：
这条规则管的是**被配置的模型调用**，不是仓库里每一个 `RSI_*KEY`；算力侧的凭据
（例如 `RSI_BRAINBOX_KEY`）不在这条规则里，照旧。

### 两个适配过来的竞品算法，故意不注册

RSIHub 的九个 stage 与 FlashRSI 的一个覆盖三位置的 `evolve` 在
`src/rsiplat/loop_operations/` 里，**没有**注册成 entry point——`pyproject.toml` 在
那个组上的注释说它应当保持空着（平台提供流水线，不提供方法），而一个适配过来的
竞品算法恰恰就是"方法"。两份配置用可导入属性直接点名它们的代码。那个组到今天仍然
只有 `layer` 一条。**这些运行说明了什么、没说明什么，见上面第 6 条。**

### 评测是完全可配置的

注册条目自己带角色（entry point 的 extra），一次运行可以有**零个、一个或多个**
评测 profile，权限也可以在一次运行里混用。`train` / `gate` / `sealed` 是某个任务
配出来的取值加上内置的级别名，不是平台的要求。逐任务反馈现在是一个可以声明的
模式，不过到目前为止只有一个评测器真的产出逐实例的行（`solver-checker`）。
见[评测调用级别](EVAL_INVOCATION_LEVELS.md)。

### 模型服务的契约与 serving 库无关

契约在 `src/rsiplat/driver_services/contract.py`；`managed-vllm` 是一个实现，
`managed-sglang` 是第二个（第二个从未服务过，见上面第 4 条）。再加一个库是
`rsiplat.driver_services` 里多一行，平台不改。见[托管模型服务](MANAGED_DRIVER_SERVICES.md)。

### 站点配置每台机器一份，在所有 checkout 之外

站点配置是 `$XDG_CONFIG_HOME/rsiplat/site.json`（默认
`~/.config/rsiplat/site.json`），每台机器一份，不在任何 checkout 里。配置文件写
`{site:NAME}`，真实值不进仓库。泄漏检查**失败即关闭**：机器上有 rsiplat 配置目录
却找不到 profile 时，`scripts/site_leak_check.py` 拒绝给出结论而不是报告干净。

### 一个 agent-runner 镜像，由一个站点值点名

示例配置一律写 `{site:agent_runner_image}`，不写自己的摘要；外部部署自己构建一个
镜像，在站点配置里点名一次。见[Agent Runner 镜像](AGENT_RUNNER_IMAGE.md)。

### 人把平台当自己的 harness 来用

这条路径一直存在，但 README 和架构文档从来没有提过它，所以读这两份文档的人看不到
它。它有自己的一页：[从一句指令驱动循环](DSH_INSTRUCTION_PATH.md)。

一个人按平常的方式对一个编码 harness 说一句话，平台在后面跑一轮改进循环，产物写回
真实的东西上（harness、权重、或者一个 skill）。五步：人下指令 → Agent 把指令拆成
配置能表达的东西（任务、目标、预算、什么算改进）→ 平台跑它自己的迭代 → 结果来自
Agent 给自己定的度量，或者来自平台之外的一次部署回报 → 产物写回。

**这不是第二个产品，也不是一个模式**：没有开关打开它，这样驱动出来的运行就是一次
普通运行，渲染出来的运行配置里没有任何字段记录它从哪来。诚实地说清状态：第 2 步
（指令拆解）**跑得通但没有校验**——没有任何东西检查拆解是否忠于那句指令；第 5 步的
`copy` 形式会校验，`reference` 形式校验不了，并且它自己会这么说。

第 4 步靠的是循环里"由人执行的位置"：平台把请求写在一个人或外部系统能读到的目录里
（一个请求就是一个 JSON 文件，所以任何能写 JSON 的东西都能回答），等到一个可配置的
截止时间，然后把结果记成 `returned`、`declined` 或 `unreturned`
（`src/rsiplat/human_step.py`）。`unreturned` 是一种结果而不是一个错误；没人回答时
该怎么办现在是可以声明的（再问一次 / 带着未测量的候选继续 / 停掉运行），默认是
第二种，因为那正是以前实际发生的事。回来的数会被标上来源（平台之外一次真实部署的
结果，或者 Agent 给自己定的度量），所以它永远不会和平台自己封存的测量混在一起。

还缺的那一半要写清楚：能自己走到这个位置、主动把它交给人的 runner 还没有。今天是
调用方把一个操作和一个步骤交给它。

### 控制台今天能做什么

两个控制台，都是现在就能用的：

* **Monitor 控制台**（`rsiplat-monitor`）——**只读**的 HTTP 界面：运行概览、最近
  动作、评测曲线与回执、改进阶梯图、预算与租约观测。只绑定回环地址。
  见[Monitor 控制台](MONITOR_CONSOLE.md)。
* **运行控制台**（`python -m rsiplat.runs` 的终端形态，`runs_web` 的网页形态）——
  列出一个站点的运行、观察一个、启动 / 停止 / 重复一个（重复需要该运行留下的
  launch 输入，更早的运行没有）、对照多个运行、按存储回收。

**"一个什么都能摸到的完整终端与网页界面"是目标，不是现状。** 今天做不到的具体
几件事：运行中的完整原生消息没有持续传输，界面在会话收尾之前看不到还没归档的
消息；真实的 N 层遥测、GPU 遥测采集和统计显著性推断都不在已完成项里。

### 新 checkout 先会遇到的失败

一个刚 clone 或刚 `git worktree add` 出来的工作区**没有** `src/rsiplat.egg-info`，
缺了它平台按组名读的 entry point 一个都解析不出来，整条测试套件**在收集阶段就中断，
一个测试都跑不了**——中断的样子像是代码坏了。这件事已经把三次独立的排查带错了方向。

本版把这个数字重新量过，连症状一起变了（commit `c00377ea`）：缺 egg-info 时
`python -m pytest` 给出 `Interrupted: 1 error during collection`、0 个测试被执行；
跳过中断那一个文件继续跑是 **107 failed, 3971 passed, 23 skipped**；同一个 commit 在
有 egg-info 的工作区上是 **1 failed, 4093 passed, 23 skipped**（那 1 个是已知计时
抖动）。早先文档里记的"约 88 个失败"已经不是现在的样子，不要再引用它。

做法和原因写在[已知问题](KNOWN_ISSUES.md)第 3 条和 README 的快速开始里。
