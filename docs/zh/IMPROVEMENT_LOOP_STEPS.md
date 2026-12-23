# 按位置划分的改进循环

`src/multivac_rsi/loop_structure.py` 声明各个位置，
`src/multivac_rsi/loop_runner.py` 负责执行它们，`run_config.py` 让一次普通的配置化运行能够携带循环结构，而 `src/multivac_rsi/loop_operations/layer.py` 是本发行包在 `multivac_rsi.loop_operations` 中注册的唯一算法对象。
相关测试：`tests/test_loop_structure.py`、`tests/test_loop_runner.py`、`tests/test_run_config.py`。

## 结构

三个块（block）构成一个循环：**observe → change → experiment → observe**。跑完一圈（lap）就是平台今天所说的一轮（round）。

中间那一块叫 **change**，而不是 "improve"。它产出的是一个*候选方案*（candidate），至于它究竟算不算改进，要等到实验（experiment）之后才知晓（FlashRSI 称之为 proposal，RSIHub 称之为 mutate；两者都不预先假定结果）。况且整个循环本身已经叫作改进循环（improvement loop），再把其中一个块命名为同一个词就会产生冲突。

可以定义两类位置：

* **填充位（fill）** —— 组成某个块内部的操作；
* **连接位（connection）** —— 在块*之间*执行的操作。共有三个：observe→change、change→experiment、experiment→observe，最后一个负责闭合整个循环。

合计六个位置。`CYCLE_ORDER` 是依次走完它们的一圈，而 `LoopStructure.steps(round)` 将这一圈展开为可标识的各个步骤。

## 比划分本身更重要的两条性质

### 自由必须显式声明，而非靠推断

`loop.positions` 是一份**完备（total）**声明：六个位置必须全部声明，否则 `parse_declared_loop` 会拒绝该配置，并点名指出遗漏了哪些位置。每个位置取以下三种形式之一：

| 形式 | 含义 |
|---|---|
| 操作列表 | 原有形式，保持不变 |
| `{"performer": "agent"}` | 由 Agent 通过工作台（desk）执行该位置 |
| `{"nobody": "<reason>"}` | 刻意不安排任何执行者，并记录原因 |

`experiment` 是框架自有位置（`FRAMEWORK_OWNED_POSITION`），因此它的写法只能是 `{"framework": "<reason>"}`、一个操作列表，或由锚定在其他位置的粗粒度操作所覆盖。在*这个位置*声明 `{"nobody": ...}` 会被拒绝，因为评测执行器（harness）在每一圈都会评估候选方案并写入 `FRAMEWORK_OWNED_OUTPUT`，说“无人执行（nobody）”与事实不符；声明 `{"performer": "agent"}` 也会在那里被拒绝，因为裁决权归框架所有。而在其余五个位置上声明 `{"framework": ...}` 同样会被拒绝，因为那些位置不会发生任何归属框架的操作。列表可以不包含任何操作：空列表就是把这套声明机制所要取代的“省略”显式写出来。

**这一设计取代了“没有操作即自由”的旧规则。** 旧规则用同一种表现形式混同了三种截然不同的意图——*算法在此处确实未指定任何操作*、*该位置交由 Agent 负责*，以及*配置编写者不小心漏掉了它*。没有任何机制能把这三者区分开来，本应彼此一致的三处逻辑实际上互相矛盾：`free_positions()` 声称 Agent 会在每一个未填充的位置上行动；`LoopRunner.perform_outside` 根本没有可借以行动的工作台，因为宿主路径上没有任何地方传入 `outside_desk`；而 Agent 实际上是在 `loop_finished` **之后**、脱离这套循环结构去行动的。由此造成的代价已有实测记录在案——`ac001-val-gepa-20261106a` 以 `ok: true / stop: selected` 结束，最终入选的尝试其实是自由行动的 Agent 在门控得分 1.2793 时对 `solver/map.py` 所做的修改，而 GEPA 自己产出的四个候选方案（1.4729、2.1155、1.4142、1.4050）一个都未被选中，导致记录在案的所有算法对照组没有一个是纯粹针对算法本身的干净测量。

因此，现在所有查询都直接依据声明作答：

* `free_positions()` **仅返回声明为 `nobody` 的位置**，不含其他任何位置。它不再声称 Agent 会在那里行动。
* 当声明把某个位置交由 Agent 负责时——即采用 `{"performer": "agent"}` 形式，或是列表中每一个操作的执行者都是 `Performer.AGENT` 时——`agent_drives(position)` 为真。
* `missing_positions()` 表达的是前两者都无法表达的状态：没有任何声明提及的位置。`is_total` 是同一答案的布尔值形式。
* `reason_for(position)` 返回记录下来的原因。

**任何地方都不再从“缺席”中推断含义**，`agent_drives()` 也不例外。它的早期版本曾对一个什么都没声明的结构返回真，理由是“未划分的循环归 Agent 主导”——这其实是把同样的混淆往上挪了一层，因为“这里什么都没写”依然无法区分*由 Agent 主导*与*根本没人表态*。因此，`LoopStructure.empty()` 原本承载的两种含义现在拆成了两个构造函数：

* **`empty()`** 是结构上的零元：无任何声明，无任何推断。`agent_drives()` 在所有位置均为假，`missing_positions()` 包含全部六个位置，`steps()` 为空。它用于**被刻意省略**的循环——`loop_operations.layer.own_level` 用它替换下层循环，因为下层那一圈是由下层自己的 Agent 在其独立进程中走完的；对于当前进程根本不去走的循环，若声称“Agent 主导了全部六个位置”，那就不仅是信息量不足，而是直接失实了。
* **`all_free()`** 是显式陈述出来的未划分循环：五个算子位置均声明为 `{"performer": "agent"}`。**是五个，不是六个**——`FRAMEWORK_OWNED_POSITION` 声明为 `framework`，因为在由 Agent 主导的运行中它同样归框架所有：Agent 决定*何时*调用 `eval.submit_attempt`，随后由框架执行计费评测并得出裁决。无论如何 `is_agent_driven` 均为真，因为没有任何位置持有操作列表，宿主会和以前完全一样跳过循环运行器——这正是平台至今无需引入“由 Agent 决定顺序”这一伪操作的原因，也是“Agent 主导模式保持一等公民地位”能够由测试直接*验证*的原因。`RunConfig.loop_structure()`、`InstructionBreakdown.loop_structure()` 以及多层栈的底层循环（`loop_operations.layer.declare`）全都解析为这一结构。

**没有 `loop` 块**的配置并不属于声明内部的遗漏，因此不会被拒绝：已提交的 58 份运行配置中有 54 份没有 `loop` 块，它们都会解析为 `all_free()`。真正会被拒绝的，是写了 `loop` 块、声明了其中部分位置、却对其余位置只字不提的配置——而且仅在该入口处拒绝，因为 `with_operations()` 与 `empty()` 本就是为了刻意构建部分（partial）结构而存在的，`from_dict` 也需要读取嵌套和持久化的结构。通过构造函数构建出来的结构不是外部配置：`loop_operations.layer.level` 构建的结构只声明两个位置，其余四个位置既不是 `nobody` 也不归属 Agent，而只是单纯未声明，因此它们会出现在 `missing_positions()` 中，既不进 `free_positions()` 也不使 `agent_drives()` 为真。对于分层运行而言，这只改变了记录里的表述——过去报告为自由（free）的四个位置现在如实报告为未声明（undeclared），而控制流中没有任何逻辑会读取这两者。

**声明给 Agent 的位置也是一个步骤。** `LoopStructure.at()` 会合成该声明所代表的那唯一一个操作——执行者为 `Performer.AGENT`、不指定插件、不声明输入输出——从而让 `steps()` 产出它，并让运行器走到它。自 2026-11-06 起，`loop_host` 在主路径上会传入工作台，因此在实际运行中该位置会被正式交接，并记录下一个数值或一次拒答。未传入工作台而构建的运行器——即调用方未传 `outside_desk=`，这也是单元测试的做法——会记录 `performed=False`，并附上说明 *this position is the Agent's and no desk was passed to this runner*（该位置归属 Agent，但未向此运行器传入工作台）。第一步改变是让这条记录明确说出唯一一件事，而不是无法解读；下一步改变是在真实运行中让这条记录真正带有返回值。声明为 `nobody` 的位置、由粗粒度操作覆盖的位置，以及未作任何声明的位置，则依然不产生步骤。

**`stages` 形式同样是完备的，并且需要搭配旁边的 `positions` 才能完备。** 九个阶段（stage）名只能触达六个位置中的四个，这套词表里根本没有另外两个位置的叫法，因此按阶段命名的循环必须同时用位置词表声明那两个位置。同时指定这两个键在过去会被拒绝，原因一贯如此——它们会把同一个操作放置两次——而现在检查的正是这一原因本身：与 `stages` 并存时，`positions` 只能包含不放置任何操作的形式。在那里写操作列表仍会以同样的错误消息被拒绝。

**缺席不等于已被覆盖。** 划分这些位置是为了服务想要分别控制各个阶段的算法，但这只是合法形态之一，而非唯一形态。FlashRSI 的 OPRO 在单次 `evolve()` 内部同时完成了基线评测、重排选优以及探测评测，因此它确确实实在观察（observe），也确确实实在实验（experiment）——只不过是作为一个工作单元整体完成的。在引入 `Operation.covers` 之前，“空”在同一种表示里同时意味着两种截然相反的含义：*此处无人负责，因此 Agent 可自由行动*；以及*已有算法正从别处完成这项工作，因此其他任何方都不应插手*。详见下文“粗粒度算法属于专门设计的情形”；修复之道绝不是给“空”再起第三个名字。

### 结构是递归的

`newloop` 操作本身就是另一个完整的三块循环，其观察对象是下层循环的轨迹与结果。因此，分层（layering）并不是什么特殊机制——它只是把完全相同的结构应用到另一种对象上，三层不过是两次嵌套（`LoopStructure.depth`）。这也正是为什么 `loop` 必须作为一种改进对象存在（`improvement_object.ObjectKind.LOOP`）。

`LoopRunner` 执行 `newloop` 的方式，是把它的内部结构当作另一圈来跑，并将外层步骤的 id 作为其 `path`，因此嵌套步骤的路径形如 `round/1/change/0/round/1/observe/0`，运行器中的递归与声明中的递归严丝合缝。`layer_operation()` 是最常见的形态：一个*覆盖*了其所在循环若干完整位置的 `newloop`，这正是架在运行中循环之上的 Agent 层所做的事。`examples/algorithm_packages/rsihub_hill_climb_layered.json` 把整个 `hill_climb` 循环写成上层循环单个操作的 `newloop`，并以 `looprunner-layered-20261103a` 实际运行过：`depth` 为 2，在 `round/1/change/0` 之下有六个嵌套步骤，上层的 `change` 与 `experiment` 填充位均记在该单一操作名下。

**`layers.py` 已不复存在。** 它当中属于算法的那一半现在是 `src/multivac_rsi/loop_operations/layer.py`，即本发行包在 `multivac_rsi.loop_operations` 中注册的唯一条目：`declare()` 将配置好的多层栈渲染为嵌套的 `LoopStructure`，协调器在每个轮次边界执行**其自身层级的一圈**，因此轮次边界就是已声明循环中的 `experiment->observe` 步骤，而不再是一套独立机制。保留下来成为 `src/multivac_rsi/layer_link.py` 的，是不属于算法的那一部分：运行实例与其上层运行实例之间的通信线协议、向绑定工作区安装 harness，以及 ssh 授权。本文末尾的表格记录了这次收敛迁移了哪些内容，以及唯一无法迁移的那件事。

这也让单层与多层的对比在结构上彻底对齐：两个实验组仅相差一个嵌套操作，其余一无所异——相同的运行器、相同的数据划分、相同的预算、同时启动。曾导致 ai4ai 对比失效的四项缺陷——预算 300 对 30、启动时间相隔 12 小时、运行时长 20.2h 对 8.3h、僵死 7h45m 无人察觉——再也不可能因为两组配置方式不同而被引入，因为需要区别配置的只有唯一一处。

## "stage" 不是原语

它只是针对位置的一种命名约定。RSIHub 的九个阶段落在**六个位置中的四个**里：

| 阶段（stage） | 位置（position） |
| --- | --- |
| `select` / `rollout` / `analyze` | observe 填充位（observe fill） |
| `mutate` | change 填充位（change fill） |
| `novelty` / `validate` | change→experiment |
| `reflect` / `gate` / `record` | experiment→observe |

**其中三个映射起初是错的，直到一次真实运行证伪了它们**——修正来自实跑结果，而非重新揣摩阶段名称。`rollout` 原本被放在 `experiment`：它实际上负责运行父代并产出供 `analyze` 与 `mutate` 消费的证据，而 `CYCLE_ORDER` 把 `experiment` 排在 `change` 之后，放在那里就导致它在自己本应提供依据的变异*之后*才运行。`validate` 原本也被放在 `experiment`：它与 `novelty` 同属一个阶段，是在任何评测发生之前针对未提交 diff 执行的检查。`reflect` 原本被放在 `observe`：它发生在拿到认证得分之后，放在 `observe` 会导致它被排进下一圈并归入错误的轮次。按照错误映射表构建的配置退出码为 0，每轮都报告 `Succeeded`，但 `feedback` 为空且 `evidence: none`。切勿仅凭阅读阶段名称去重新推导这张表。

有两个位置没有任何阶段去填充，原因各不相同：

* `experiment` —— `FRAMEWORK_OWNED_POSITION`。这里发生的事情是“评估候选方案”，无论在 RSIHub 还是 FlashRSI 中它都归框架所有，在两边也都不是阶段名；它由 harness 直接运行。这一核心块不是算子位置，而 `Performer` 枚举中也留有与之对应的空缺。
* `observe→change` —— 单纯没有命名。没有任何一个阶段对应“完成观察之后到决定改什么之间”的交接：RSIHub 的 `analyze` 产出分析结果，`mutate` 直接消费它，两者之间空无一物。这并非循环结构的漏洞，但现在也不再允许它静默滑过——按阶段命名的配置必须用位置词表写明此处发生什么，因为那九个阶段名里没有对应的词。这个位置原本就是未填充的，所以早先所谓“九个阶段严丝合缝落入其中、毫无余项”的说法从一开始就在这一点上不成立。

`from_stages()` 只是一层*翻译*，而非第二套机制；`stage_position()` 遇到第十个阶段名时会直接拒绝，并提示你改用位置名称来声明。因此，不存在“该以哪一方的粒度为基石”的抉择，也无需采纳任何阶段名称。

## 步骤消费的输入现已受检

过去，`Operation.inputs` 会被存储、序列化、解析，却唯独从不被检查。没有任何逻辑拿声明的输入去比对前序步骤产出的输出，这正是那张错误的阶段映射表当初能一路跑通的原因：`analyze` 在 `rollout` 产出结果*之前*两个步骤就去消费 `rollout`，居然只字不报地被接受了。

`LoopStructure.unproduced_inputs()` 会按 `CYCLE_ORDER`（即一圈实际运行的顺序）遍历，找出所有未被前序步骤产出的输入名称，并将“根本没有任何步骤产出该名称”与“产出时机太晚、读取时还未就绪”区分开来。`__post_init__` 会拒绝此类结构。对于在一圈开始时确实已经到手的数据——无论是从循环外部传入，还是因为循环周而复始而由上一圈留下的——都必须在 `LoopStructure.available` 中显式声明。这一个字段，就是“该数据来自前序上下文”与“根本没人注意到漏了”之间的全部区别。

**而且实际运行时的交接也严格按声明执行。** 静态检查只做了一半工作：过去执行循环的运行框架会把此前所有步骤返回过的一切内容攒成一个大包，原封不动塞给每一个算子，因此声明了 `inputs: ["rollout"]` 的操作只是*碰巧*在一个无人核验的键名下拿到了所需证据。现在，`LoopRunner.hand_over()` 只按名称精确传递已声明的输入，一旦缺失便抛出异常；同时只有操作**已声明**的输出才会进入当前圈的数据池，从而让静态检查与运行时交接在“一个步骤究竟产出了什么”上彻底达成一致。`lap(carried=…)` 与 `laps()` 让新一圈能够带着上一圈结束时持有的结果启动——这正是 `experiment→observe` 履行其连接职责的方式，而不是靠运行器末尾硬塞一段收尾逻辑。

设计阶段定下的验收标准——把 RSIHub 的 `hill_climb` 与 FlashRSI 的 OPRO 写成同一份配置结构下的两组取值，且代码中不出现任何以二者命名的分支——如今已落实为测试：`test_two_algorithms_are_two_sets_of_values_for_one_configuration`。整个模块中没有任何一处 `if algorithm == ...`。

## 操作对自身的声明

| 字段 | 作用与原因 |
| --- | --- |
| `performer` | `agent`、`plugin` 或 **`human`** —— 只有先划分出位置，“由人工完成其中某一步”这件事才得以表达 |
| `plugin` / `newloop` | 二选一且必居其一；一个 `newloop` 操作*本身就是*一个嵌套循环 |
| `inputs` / `outputs` | 显式声明，使得单步重跑无需重跑整圈——且现已在运行时严格按声明交接与校验 |
| `covers` | 该单一操作负责交代哪些位置，以及通过哪些输出来交代 —— 服务于粗粒度算法场景 |
| `fanout` | “对 N 个候选方案分别执行一次此步骤” —— 并发同级步骤 |
| `placement` | `inline` 或 `process`；步骤在哪里运行是步骤自身的属性 |
| `declared_by` | 由哪一方提供，供 `multivac_rsi.declarations` 记录溯源 |

## 粗粒度算法属于专门设计的情形

`Operation.covers` 将一个操作所覆盖的每个位置映射到**用于为该位置交账的输出名称列表**。该操作只执行**一次**——覆盖（covering）绝不是“把同一个算子放到三个位置上各跑一遍”，那样就成了三次调用——其余信息均由 `LoopStructure.coverage()` 推导得出：某个位置由某个操作负责交代，哪怕该操作锚定在别的位置上。这也是为什么粗粒度操作无需逐个点名自己所覆盖的位置就能使声明满足完备性——`declared_positions()` 会把它们计入已声明位置；倘若同时又把这样一个被覆盖的位置声明为 `nobody`，配置会被直接拒绝，因为这两种陈述不可能同时为真。

`covers` 永远无法表达的是另一半问题：一个**没有任何**操作负责交代的位置，究竟是归属 Agent、刻意留空，还是被疏忽遗漏了。前文所述的三种位置声明形式专门回答这个问题，并由 `free_positions()`、`agent_drives()` 与 `missing_positions()` 读取——提供 `is_agent_driven` 这一全局布尔值无法给出的逐位置答案。

`covers` 绝不能退化成“每个算法包一个大一统 `run()`”，否则就跟完全没有把算法适配到循环结构上毫无二致。因此有如下约束：

* `covers` 中的每一个名称都必须是该操作自身声明的 `outputs` 之一；
* 覆盖了某个位置却拿不出任何输出来为之交账的声明会被拒绝；
* 两个操作同时认领同一位置、同一位置既被认领又被直接填充，以及一个操作覆盖了别处却不覆盖其自身所在位置，这三种情况同样会被拒绝。

随后，`loop_runner.PositionCredit` 会针对每个被覆盖的位置记录该位置**自己的**步骤 id（即版本记录中写入 `produced_by` 的标识），以及该操作声明在此处用以交账的输出名称。这一机制坚守的标准是：哪怕平台看不到一次粗粒度调用的内部细节，在它运行完毕后，账本（ledger）依然能够说清楚究竟满足了哪个位置、凭据又是什么。

OPRO 就是鲜活的实例，它早先的配置说明里甚至写着它无法被表达：“尽管 OPRO 确实执行了观察和实验，observe 填充位与 experiment 填充位却都是空的”。如今，`examples/algorithm_packages/flashrsi_opro.json` 声明了 `covers = {observe: [selection], change: [candidate], experiment: [probe_scores]}`，而 `library/opro.py` 除了返回它所推举的候选方案之外，还会一并返回它据以挑选的重排历史记录以及它所做的探测度量结果——倘若没有这两项输出，平台根本不会允许它认领另外那两个位置。

## 真正执行它的组件

`multivac_rsi.loop_runner` 填补了此前缺失的执行层空白：在第一圈开始之前，它通过 `plugin_reference` 解析结构在 `OPERATION_GROUP`（`multivac_rsi.loop_operations`）中点名的每一个操作（包括嵌套循环）；按 `CYCLE_ORDER` 排列步骤；向每个步骤精确传入其声明的输入；当步骤未能返回其声明的输出时予以拒绝；为每个被覆盖的位置记账归功；并将 `newloop` 作为另一圈递归执行。

调用契约——单映射入、单映射出——逐键原样采纳自 `examples/algorithm_packages/PROTOCOL.md`，那是早先验收测试框架（acceptance harness）为了能把流程跑起来而不得不先行发明的契约。原样采纳是刻意为之：等到平台正式拥有运行器时，那些键名已经在真实目标任务上驱动真实算子跑起来了，此时再去改名无异于搞二次发明，而非接纳既有的第一版成果。平台自身保留其中六个键（`RESERVED_CALL_KEYS`：`step`、`position`、`round`、`options`、`inputs`、`run_dir`），并将一次运行自有的各类句柄原封不动透传过去。

运行器会明确拒绝、而非静默放行的三件事：

| 声明内容 | 运行器的处理方式 |
| --- | --- |
| 大于 1 的 `fanout` | 拒绝 —— `Step.id` 没有表示第 *n* 个并发同级步骤的坐标，若放行会导致所有同级步骤记录完全相同的 `produced_by` |
| 非 `inline` 的 `placement` | 拒绝 —— 尚无任何地方实现，若接受无异于宣称具备一项并不存在的能力 |
| `HUMAN` 或 `AGENT` 位置 | 当提供了工作台时，通过 `multivac_rsi.human_step` 执行；未提供工作台时，记录为**未执行（not performed）**，且不记任何产出归功 |

此外，宿主可通过抛出 `StopLap` 提前结束大局已定的一圈（例如护栏在候选方案进入评测前就将其拒掉）：已经跑完的步骤仍会如实记录在案，同时由 `LapOutcome.stopped` 写明停止原因。

`run_config` 携带 `loop` 字段，加载时通过 `loop_structure.parse_declared_loop` 解析（可写位置名，也可写 RSIHub 阶段名，但不可混用），并由 `check()` 将其中的操作与其他插件选择一并解析校验。在该字段出现之前，只有独立算法包才能声明位置，普通的配置化运行根本无法触达这套机制。

### 实际运行验证

2026-11-03 在 epfl6 目标任务上完成了三次 CPU 作业，每次运行一轮（见 `artifacts/loop-runner/HANDOFF.md`）。三次运行在门控划分上的基线得分均为 1.577306，与该任务此前记录在案的数值分毫不差，证明所跑的目标任务确系原任务本身而非另行重写的副本。

| 作业 | 实际执行内容 |
| --- | --- |
| `looprunner-hillclimb-20261103a` | 分布在三个位置上的六个算子；`analyze` 收到 `['rollout']`，`mutate` 收到 `['parents', 'observation']`，`record` 收到 `['gate']` |
| `looprunner-opro-covers-20261103a` | 单个 `change` 操作同时覆盖 observe、change 与 experiment —— 运行一次，记账三次 |
| `looprunner-layered-20261103a` | `depth` 为 2：整个 `hill_climb` 循环作为 `round/1/change/0` 之下的嵌套圈运行 |

`examples/algorithm_packages/run_algorithm.py` 不再自行遍历循环；它直接调用 `LoopRunner`，只通过 `before_step`、`after_step` 与 `StopLap` 保留属于宿主的那一半职责（目标任务、暂存候选方案、框架自有的评测以及归档）。

**这几次运行暴露出来、目前仍未闭合的一个问题。** 在 `EXPERIMENT` 位置执行的框架自有评测，在 `steps.jsonl` 中显示为 `round/1/experiment/0`、`performer: framework`，但它名下记账为**空（nothing）**：那里没有驻留任何操作，`Performer` 枚举中也没有代表平台自身的值，结果哪怕平台刚刚在那里评估完一个候选方案，这一圈在报告中仍把 `experiment` 列为自由位置。同一个缺口在 `record` 步骤需要消费评测裁决的循环里又从另一面显现出来——没有任何操作将该裁决声明为输出，导致它不得不被写进 `available`。这就是 `FRAMEWORK_OWNED_POSITION` 以及 `Performer` 中与之对应的空缺，如今不再只是文档字符串里的说明，而是在真实运行记录中清晰可见。

## 配置化循环自带的配置项

在 2026-11-05 之前，配置化循环只能承载负责读取与记录的操作。操作拿到的只有 `evaluate`、工作区、账本和改进对象，**完全没有任何途径访问大模型**，因此任何需要*提出*候选方案的操作——无论是 RSIHub 的 `mutate` 还是 FlashRSI 的 `evolve`——都无从调用模型。宿主手头也没有可借用的模型句柄：在配置化运行路径上，Agent 是通过其自身的 harness 访问模型的，因此 `run_config` 从不设置 `host.agent_driver`；恰恰在那些需要声明算法的运行里，这个字段是未设置的。

下面前两项配置分别源于一次因缺少它而停摆的实际运行；第三项则是运行为了能够*有计划地主动停止*所必需的机制。这三项全都是**可调配置而非硬编码常量**。

| 声明项 | 含义与机制 |
| --- | --- |
| `loop.driver` | 循环自身操作所调用的模型，采用与 `monitor_driver` 和 `judge_provider` 完全一致的 `AgentDriverSpec` 结构。`services["model"]` 是经由 `AgentContext.wrap_llm` 包装后的该驱动实例——与 Agent 自身句柄所受的包装完全相同——因此算法的模型开销与 Agent 计入同一份预算，操作不可能借着“我是算法而非 Agent”的名义为自己多买推理额度。配置加载阶段、尚未产生任何开销前即完成校验，而非拖到实际调用的步骤才报错。未配置驱动时，该名称绑定为 `NoModelConfigured`：布尔值为假，一旦被调用便按名称直接抛出明确异常——倘若传入 `None`，它会一路流进操作内部，在某行与真正原因毫不相干的代码上炸出属性错误（AttributeError）。调用方会从站点配置 `credential_files` 导出的环境中解析 `spec.api_key_env`，若指定的环境变量**未设置**，则直接点名拒绝——因为无密钥构建出的驱动根本不会发送 `Authorization` 请求头，服务端返回 401 时看起来像是密钥被拒，而非密钥缺失。 |
| `loop.reference_timeout_s` | 框架等待门控所配置的参考基线（reference）完成评测的超时时间。任务可以声明一个门控所依赖的基线——例如 epfl6 声明了未经修改的参考程序 `baseline-solver`——在该基线拥有已完成的评测尝试之前，`EvalBroker` 会拒绝一切候选方案。在 Agent 主导的运行中，任务简报会指示 Agent 去提交基线；但在配置化循环里没人做这件事，结果每一圈跑完了完整的 observe 与 change 块，最后却在门控处被拒之门外。这不是该由某个算法自己做的决定：在这类任务上，无论由什么算法驱动，每一次运行都需要这份参考基线；既然框架已经拥有 `FRAMEWORK_OWNED_POSITION`，这一前置条件自然也归框架负责。`reference_evaluated` 会以 HOST 身份提交基线评测、等待其完成并将结果记入日志，每次运行仅执行一次；若参考基线此前已完成评测则直接跳过，因为 `submit_reference` 会返回既有尝试而不会重复计费开销。之所以把截止时间做成配置，是因为参考基线评测是对未修改程序的一次完整计分运行——epfl6 的求解器需要跑四个分片、单实例限时 600 秒——若截止时间短于实际测量耗时，就会把一次本属正常的慢速基线评测变成整圈异常终止。默认值为 3600 秒（`RunConfig.loop_reference_timeout_s`）。 |
| `loop.deadline` | 当运行的**挂钟时间预算（wall budget）**即将耗尽、而非研究自然结束时，令循环主动停下的时机——这是此前无法告知运行实例的唯一一件事，而测试时扩展（test-time scaling）恰恰取决于此。通过 `{"remaining_wall_s": N}` 启用后，`run_configured_loop` 会在**轮次边界**将 N 与 `Budget.remaining().wall_s` 进行比对：绝不在操作执行中途打断，因为半途而废的操作拿不出任何可交接的产物，中途强杀只会白白丢掉运行已经付费买下的工作成果。此前此处没有任何逻辑查询过预算——主路径上唯一一次 `remaining().wall_s <= 0` 检查是在基线阶段，触发时直接抛错。该数值是一份*预留余量（reserve）*而非已用时长，因为交接收尾并非零成本：固定的终局协议仍需在留出集（held-out split）上测量最终指定的候选方案，倘若循环一直跑到预算归零才停，指定出来的候选方案将根本无力完成计分。到达截止线时，循环以 `stopped` = `wall_deadline` 结束，并在日志中写入 `loop_wall_deadline_reached` 及触发当时的预算读数，以便读者将其与停止策略正常关闭研究（`loop_stop_policy_closed`）以及单圈自身拒绝继续（携带该圈自己的原因）明确区分开来。随后收尾流程会走 `overrides.unselected_fallback` 已有的那条路径，指定已测得的最佳尝试，并在日志中记为 `deadline_handover_designated`；若尚无任何已计分的尝试，则什么也不指定并如实说明，因为去指定一个未经测量的候选方案无异于在毫无测量依据的情况下附上一份入选声明。不声明 `loop.deadline` 则与此前所有运行的行为完全一致。 |

### 框架向操作询问其自身候选方案的信息

`candidate` 输出可以是一个映射而不仅仅是一个裸路径，其中有两个键用于承载操作对其自身工作所作的陈述。两者都会在门控提交时由框架读取：

* **`changed_surface`** —— 任务可能要求每次提交都必须附带的提交字段。epfl6 就有此要求，而早先框架自有的提交流程既没填该字段也没填理由（rationale），导致该任务上的第一次配置化循环运行在首次评测时即遭拒绝。框架并不知道操作究竟改动了哪个受控面，也绝不能去猜：任务要求填写的字段是对候选方案的正式陈述，一旦靠猜去填，就成了平台在为自己并未做过的工作背书。当任务要求该字段而候选方案未作陈述时，当前圈会在**调用评测器之前**直接停止，并在消息中指明修复方式。
* **`repeats_earlier`** —— 让框架主动放弃一次它自己的反作弊规则本就会拒绝的提交。把平台明知必拒的载荷硬发过去不会带来任何新知，而且被拒的尝试在记录中读起来像是算法企图作弊，可真实情况不过是算法耗尽了新的候选方案。这是两件性质完全不同的事实。无论如何当前圈都会停止；改变在于停止原因变得准确无误，日志中会写入一条 `loop_candidate_repeats` 记录予以说明，且官方评测记录上不会留下一条被拒尝试。该字段是一份*回答*，因此缺省并不代表拒绝：未声明该字段的候选方案仍按原有流程正常提交。

这并不是让平台去迁就某个算法的私有词表。在这两种情形下，被满足的规则全都是平台自己的规则——任务所要求的必填提交字段，以及监控器自身的反作弊规则。

### 步骤记录行不仅承载输出名称，还承载操作所陈述的值

过去，步骤记录行只把 `outputs` 记为一个按字母排序的**名称**列表。当研究者想搞清楚 `mutate` 的重试机制究竟有没有触发——这本是操作对其自身工作的明确陈述——翻遍记录也找不到答案，只能靠监控器的拒单记录以及回执中缺失 `candidate_sha256` 去迂回倒推。操作自己作出的陈述，恰恰是研究记录理应留存的核心证据。

因此，现在步骤记录行还会携带 `stated`：以实际值的形式记录**已声明**的输出。只记已声明的输出，绝不记 `produced`——操作未声明的那一半产物不属于循环向任何方承诺的契约内容，当前圈的数据池也早已将其排除在外。

**截断上限会主动自我声明。** 长度超过 `STATED_CHARS`（4000）的值会记录为 `{truncated_chars, head}`，而非悄无声息地截短；`json` 无法序列化的值则会记录其类型名称，而非直接丢弃，从而让“这里原本是个句柄”与“它什么都没说”始终保持可区分。这一设计直接针对此前轨迹日志对列表字段静默截断至 8 项的教训——那次静默截断曾把一圈 9 个操作硬生生记成 8 个，酿成了一次言之凿凿的误读（见[已知问题](KNOWN_ISSUES.md)第 6 节，已于 2026-11-11 通过为该截断加上同类显式声明而关闭）。这项改动是纯增量的：针对步骤记录行的所有既有断言读取的都是 `outputs`、`inputs`、`satisfied`、`performer` 或 `note`，它们全部继续成立。

### `FRAMEWORK_OWNED_OUTPUT`：裁决不是外部名称

`loop_structure.FRAMEWORK_OWNED_OUTPUT`（`"gate"`）是框架自有评测落盘写入的输出名称，`unproduced_inputs` 将其计为在 `EXPERIMENT` 位置产出。没有任何算子声明自己产出它，因此过去凡是需要读取裁决结果的操作——`reflect`、`gate` 和 `record` 全都需要——都不得不把它声明在 `available` 里。此前所有调用方都是这么干的，旁边还附着一行坦白此事的注释：把裁决结果标为 `available` 等于声称它来自循环外部，可事实上它根本不是从外部来的。循环结构当时是在对这个名称的来源作失实陈述。

### 两个已适配但刻意不注册的竞品算法

`src/multivac_rsi/loop_operations/rsihub.py`、`flashrsi.py` 与 `part_edit.py` 分别是 RSIHub 的九个阶段、FlashRSI 的单一粗粒度 `evolve`，以及两边都需要用到、因而不应重复编写两次的部件编辑步骤（一个可编辑部件往往是一个*目录*，如果操作只暂存单个文本文件，暂存出来的东西根本无法运行）。它们**刻意没有注册为 entry point**，因为 `pyproject.toml` 在 `multivac_rsi.loop_operations` 组上的注释写得很清楚：该组理应保持为空——平台提供的是流水线骨架，而非具体方法——而经过适配的竞品算法恰恰属于具体方法。这两份配置改为直接按可导入属性路径点名引用代码，这也是 `plugin_reference` 原本就支持的方式。该 entry point 组至今依然只包含 `layer` 一项。完整对照表与设计理由见[三类注册](REGISTRATIONS.md)。

跨圈传递的反馈通过 `services["state"]` 流转，而不作为已声明的输入：后序位置产出的名称在一圈刚开始时并不在手头，若将其声明为输入会导致第一圈直接校验失败；而若将其标为 `available`，又会再次失实地宣称它来自循环外部。

**这两个算法的实跑结果证明了什么、又没有证明什么**，详见 [AC001 发布说明](RELEASE_NOTES.md)披露项 6。用一句话概括：这套机制确实跑通了，但这些运行结果并不对任何一个算法的优劣价值构成评判。

## 边界视图过去过于狭窄

此前在轮次边界交接的视图只携带四个键：`round`、`activations`、`last_activation_round`、`rounds`。这只够判断“已经过去了多少轮”，其余什么也决定不了。

`widen_boundary_view()` 新增了 `score_history`、`last_score`、`best_score`、`cost`、`last_verdict` 与 `step`，层算法的边界步骤正是通过它来构建视图的。这次拓宽是**纯增量的**，其单元测试在两种内置激活策略与四种视图上做了参数化覆盖，断言每种策略在窄视图与宽视图上做出*完全相同*的决定——因为 `schedule` 与 `stalled` 只读取 `round`、`rounds` 和 `last_activation_round`。

拓宽后的视图所点名的步骤是 `L<k>/round/<n>/experiment->observe/0`：轮次边界**本身就是** experiment 到 observe 的连接位，这也解释了为什么无需为了在那里产出新版本而另设触发点。`cost` 取自 `budget.remaining()`，当无法读取时直接缺省而不会引发致命错误——绝不能因为记账偶发抖动就让轮次边界卡死。

## 尚未触及的部分：其余重锚定工作

这项特性的主要成本在于重锚定（re-anchoring），而非划分位置本身。有三样东西挂在“轮（round）”这个锚点上，目前只完成了其中一样：

| 锚点 | 当前状态 |
| --- | --- |
| `BUILTIN_ACTIVATIONS` 的 `schedule` 与 `stalled` 仅检查 `int(view["round"])` | **保持不变**（刻意设计）—— 它们继续正常工作；同时由于视图现已携带 `step`（且已是当前圈自身的 `Step.id`，而非手工拼凑的字符串），现在已经可以编写感知步骤的激活策略 |
| `control/layer/history.json` 的结构为 `rounds[].score` | **未改动**。将其重塑为按步骤组织意味着迁移一份在线运行正在写入的文件。旁边新增了按步骤组织的 `control/layer/laps.jsonl` |
| 层边界事件仍为 `layer_boundary_held` / `layer_boundary_released` | **未改动**。仍然是每轮一个边界，而非每个位置一个边界 |

运行器现在已经能按 `LoopStructure` 遍历执行（见上文），但它底下的这三个锚点原封未动：边界依然是每轮一次而非每个位置一次，因此感知步骤的激活策略目前是“写得出来，但还没有谁去写”。

将分层机制收敛到 `newloop` 操作之上究竟迁移了哪些内容，以及唯一无法迁移的那件事：

| 过去的形态 | 现在的形态 |
| --- | --- |
| 一个层就是一次子运行（`child_runs`、`base_config` / `base_patch`） | 下层依然通过子运行来执行，但它现在被正式**声明**为一个覆盖上层 change 与 experiment 填充位的 `newloop` 操作。分层运行实例自身实际*执行*的嵌套循环是 `LoopStructure.empty()`（`own_level()`），因为下层的那一圈是在下层自己的独立进程中走完的；下层产出的结果通过 `available` 传入 |
| `BUILTIN_ACTIVATIONS` 在 `layer_boundary_held` 处基于以 `round` 为键的视图做决定 | 它们在已注册的操作内部、于 `experiment->observe` 步骤处、基于同一份拓宽后的视图做决定 —— 该视图的 `step` 现已是当前圈自身的 `Step.id`，形如 `L2/round/3/experiment->observe/0` |
| `activations.jsonl` 是层自有的日志 | 保持不变，且 `LapOutcome.to_dict()` 现在会在每个边界携带所执行的步骤、每个步骤收到的输入，以及它所满足的位置 |
| `multivac_rsi.task_evaluations` 中一个什么也不评测的条目 | 作为分层配置一贯书写的**选择入口**予以保留，使过去能跑的配置今天依然表达完全相同的实验。它内部不再持有任何分层逻辑：只是调用 `declare()` 并将结果交给算法对象 |
| 独立的 entry point 组 `multivac_rsi.layer_activations` | 作为该算法自有的扩展选择点，以增量方式读取，且一如既往不在平台自身的 `pyproject.toml` 中声明 —— 过去也从未在那里声明过 |

**唯一无法迁移的事情，是把多层递归塞进同一圈的单个进程内执行。** 多层栈是每一层对应一个独立的操作系统进程：L(k-1) 拥有它自己的 Agent、自己的门控和自己的评测会话，因此 Lk 的运行器不可能跨过去直接遍历下层的各个位置。这种递归是跨进程的，而 `layer_link.py` 正是它跨越进程边界的桥梁。这就是为什么嵌套循环在此处只作声明而不直接执行，也是为什么倘若硬要宣称它在此处被直接执行，反而恰恰造出了本次改造力图避免的那种空壳桩代码（stub）。

至于分层究竟**有没有助益**，那是一个独立的开放性问题。以上所有内容均不构成对该问题的任何证据。

**三类执行者中的这一类现已落地执行。** `multivac_rsi/human_step.py` 负责运行执行者为 `HUMAN` 的位置——它在人工或外部系统可触达的位置开启请求，在可配置的截止时间前等待响应，并如实记录 `returned`、`declined` 或 `unreturned`。它同样接受 `AGENT` 位置，但拒绝 `PLUGIN` 位置，因为插件按平台自己的时钟同步运行，而工作台（desk）专为不按平台时钟运行的工作而设。由此，`human_operation()` 终于有了真正的调用方；并且自 2026-11-06 起，运行器在主路径上就能自行触达它：`loop_host` 会在主路径上传入 `OutsideDesk(<run_dir>/loop/desk)` 以及针对 Agent 位置的 `answer` 回调，由循环自己声明的驱动（`loop.driver`）负责作答——若返回单个有限数值则予以记录，其他任何返回均记为拒答并附带拒答原因。目前尚缺的那一小块范围更窄，已记入 `KNOWN_ISSUES.md`：如果一个循环里除了 `nobody` 和归属 Agent 的位置之外再无其他声明，由于它没有任何待调度工作，宿主会直接跳过循环，工作台也就永远不会被触达。详见 `docs/DSH_INSTRUCTION_PATH.md`。

这条执行路径也解释了为什么保持 `Performer` 枚举封闭并不会给 `HUMAN` 场景造成任何损失。在平台外部完成的工作并不需要第四个枚举值：真正部署到现实世界去跑的实验*本来就是* `HUMAN`，因为平台既决定不了它何时返回，也无法自行核验它汇报的结果是否为真，而且它消耗的是现实世界里的代价而非 GPU 秒。`Operation.by_a_person` 用于标识此类位置，`LoopStructure.waits_on_a_person` 则可在任意嵌套深度查找此类位置，从而让运行器在提交算力租约（lease）之前就能预先知晓：这个循环里包含一个不由平台自己驱动的步骤。

这**绝不是**声称现有的三个枚举值已经够用。它们并不够用：负责评估候选方案的平台自身，在这三个值里依然没有名字——由驱动拉起评测的 harness 既不是 Agent，也不是已注册的插件，更不是自然人。这正是从执行者视角看到的、与 `FRAMEWORK_OWNED_POSITION` 所标记的同一个缺口，目前依然悬而未决。之所以将它与 `HUMAN` 路径分开记录，是因为补上这个缺口并非打通 `HUMAN` 路径的前置条件。

本模块中还有一样东西目前仍可声明，却不执行任何操作。`Placement.PROCESS` 在任何地方都尚未实现：请求该放置方式的配置可以正常解析，但当一圈运行到该步骤时，`LoopRunner.perform` 会直接拒绝它。它不会被静默降级为内联（inline）运行——尽管在 2026-11-04 之前该枚举自己的文档字符串曾声称会那样做。保留该枚举值只是为了让既有配置仍能正常反序列化。

守护这一约束的测试，过去只断言 `src/multivac_rsi/` 下除 `loop_structure.py` 之外没有任何模块提及 `Placement` 这个类名。这条断言今天依然为真、也依然保留，但它其实从未真正扛起它表面上看似扛起的那份保障：`loop_runner` 直接读取 `operation.placement.value` 而根本无需写出类名，结果在运行器早已开始读取该枚举的情况下，类名计数断言依然轻松通过。如今该测试改为直接断言拒绝行为本身：实际运行一个 `process` 步骤，并验证其抛出 `LoopRunError`。

`is_agent_driven` 依然是针对整个循环的单一布尔值，仅当没有任何位置持有操作列表时为真，且我们刻意**没有**将它拓宽到新的声明形式上。读取它的调用方真正问的问题是“这里有没有待调度的算子工作”：`loop_host` 据此决定要不要启动循环运行器，`run_config` 据此决定要不要解析算子插件。一个只把位置声明为 `nobody` 或归属 Agent 的循环没有任何待调度的算子工作，因此返回真恰恰是正确的答案——至于宿主如何*处理*声明给 Agent 的位置，答案是交给工作台，而 `loop_host` 现已在主路径上将其传入。需要知晓的推论与此前一致，并已记入 `KNOWN_ISSUES.md`：仅包含 `nobody` 与归属 Agent 这两类声明的循环会被判定为 `is_agent_driven`，因此宿主会跳过循环运行器，那些位置不会留下任何步骤记录，工作台也不会被触达。工作台服务于实际被运行器执行的循环，也就是同时包含待调度算子工作的循环。

部分声明了算子的循环真正需要用到的查询接口，是 `free_positions()`、`agent_drives(position)` 与 `missing_positions()`。前两者均具备覆盖感知（coverage-aware）能力——由粗粒度操作所覆盖的位置既不属于自由位置，也不归属 Agent，哪怕该位置本身并没有直接驻留任何操作；因为那里的工作已经在别处被完成了，倘若再让 Agent 去跑一遍，就会把同一件事重复做两次。
