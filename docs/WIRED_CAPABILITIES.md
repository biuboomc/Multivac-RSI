# 把四个新能力接进运行路径 —— 现状与未竟之事

这份笔记记录 2026-11-02 的一轮接线工作：四个已经写好契约、台账、拒绝与完整测试，
但几乎没有任何运行路径调用的能力，被接到真实的 run 上。**哪些真的被调用了、哪些
仍然只是定义**，在下面逐条写明。一个「已定义、已测试、无人调用」的函数就该被点名
为无人调用——这一点比接线本身更重要。

接线前的实测状态（逐个 grep 过生产调用方）：新函数里**只有** `widen_boundary_view`
被 run 碰到（从层协调器）。其余 `commit_boundary` / `undeclared_changes` /
`eval_levels.py` 的十一个 / `review_behavior` / `layered_monitor_rules` /
`LoopStructure.steps()` 都只在自己的模块里被调用。

---

## 一、improvement object：harness、data 与「决策」

### 现在被真实运行路径调用的

- `examples/task_packages/epfl_lut6_synthesis/improvement_objects.json` 声明了两个
  对象：`epfl6-solver-harness`（唯一可变部件 `solver`）和 `epfl6-benchmark-data`
  （`instances` / `splits.json` / `references.json` / `SHA256SUMS`，**全部不可变**）。
  `manifest.json` 的 `improvement_objects` 指向它；`task_package.load_task_package`
  用 `load_declarations(..., declared_by="task")` 读它。
  `declared_by` 永远是**加载方给的参数**，文件里写 `declared_by` 会被拒绝——一个能
  自称作者的文件可以自称是 platform。
- run config `examples/run_configs/epfl_lut6_synthesis_configured.json` 的
  `task_setup.options.improvement_objects` 把每个对象绑到它的根目录
  （`workspace:` 与 `source:data`）。package 说对象是什么，只有 run 知道它落在哪。
- `ConfiguredTaskSetup.build()` 在有声明或有绑定时建 `VersionLedger(run_dir/control/objects)`，
  并把 roots 交给 `EvalBroker.open_from_package`。
- `EvalBroker._bind_objects()`：声明与绑定不一致（有声明无 root、有 root 无声明、
  有对象无 ledger）**一律拒绝**，而不是留下一个没人版本化的声明。
- `EvalBroker._commit_object_baseline()` 在 session 打开时调用
  **`commit_boundary()`**，给每个对象记一个第 0 轮版本。没有第 0 轮版本，第一次提交
  就没有比较基准，一个在它之前就被改掉的部件永远不会被看见。
- `EvalBroker._scan_objects()` 在 `_submit_attempt` 里、**评测被接受之前**调用
  **`undeclared_changes()`**；候选动了声明不允许动的部件（比如 benchmark 实例）就在
  这里被拒绝，不会被打分。扫描结果留到该轮关闭，所以记下来的版本就是被评测的那个
  状态，而不是之后工作区里的任何东西。
- `EvalBroker._commit_objects()` 在 `_complete_record()` 里为每个对象记一个版本，
  并用 `record_result()` 把这一轮的分数绑到这些版本上，`detail.versions` 里是本轮
  **所有**对象的版本号，`detail.attempt_id` 是这次提交。

验收问题「哪个 harness 版本、哪份 data 产生了这个分数」现在可以从 ledger 回答：
`ledger.trace(version_id)` 给出 `produced_by`（步，形如
`round/1/experiment->observe/0`）、`lineage` 与 `results`，`results[].detail.versions`
把同一轮的 harness 与 data 版本钉在一起，从 data 那一侧问同一个问题得到同一个答案。

### 仍是缺口：没有「决策」这种对象

**`improvement_object.ObjectKind` 没有 decision 这一项。**
位置：`src/multivac_rsi/improvement_object.py:78-90`，枚举是
`HARNESS / DATA / WEIGHTS / OPERATOR / LOOP`。
`ObjectVersion`（同文件 `:600` 附近）有 `produced_by` / `parent` / `author` /
`note` / `reverts`，`VersionResult` 有 `metric` / `value` / `step` / `detail`——
都是「某个工件的某个版本得了多少分」，没有一个字段能承载「在哪些候选里选了哪一个、
依据是什么」。

所以本轮**没有发明绕路**：ledger 能版本化工件，但不能记录从工件里选了什么。
平台里「决策」实际存在的地方有两处，都不在 ledger 里：

1. 层算法的 activation：`act["decision"]` = `{"kind": ..., "version": ...}`，
   写进 `control/layer/activations.jsonl`（`LayerCoordinator._close`，
   `src/multivac_rsi/loop_operations/layer.py`）。这是上层在轮边界上对下层 harness 的处置。
2. `eval_broker.py` 的 `request_final` / `_keep_reference` 写
   `<broker root>/candidate_selection.json`（`{attempt_id, kind, selected}`）。
   它记了选了哪个 attempt，**没有记依据**，也没有记它是从哪些版本里选的。

一个 decision 要能进 ledger，至少需要：
- `ObjectKind.DECISION`（或者一个和 version 并列的 `Decision` 记录），
- 候选集合：被比较的 `version_id` 列表（而不只是被选中的那一个），
- 被选中的 `version_id`，
- 依据：度量、数值、方向、以及**做决定的人/物**（`Performer` / `declared_by`），
- `produced_by`：和 version 一样的 `Step.id`，这样决策和它所依据的版本落在同一步上。

没有这些，台账只能回答「这个分数来自哪个版本」，不能回答「于是选了什么、为什么」，
也就给不出完整的可追溯性。

另一个 agent 从外部（在 epfl6 上注册三个外来算法）独立确认了同一条：
`VersionResult` 是 `(version_id, metric, value: float, …)`，所以一个 verdict
除了「编一个 metric 名塞进 `detail`」之外无处可去。两边读源码得到同一个结论。

### 已修：`undeclared_changes` 看不见「没被声明过的路径」

这是同一个 agent 发现的、比上面更要紧的一个缺陷，**已在本轮修掉**。

`undeclared_changes` 遍历 `changed_parts`，而 `changed_parts` 遍历的是两个 manifest
里的 part——也就是**被声明过的** part。一个写在「没有任何 part 声明过的路径」上的
文件，在两个 manifest 里都不出现，于是对这个函数完全不可见——而那正是这个函数存在
的理由所要抓的那一种情况。那个 agent 因此把基于路径的整树 diff 做在了自己的 harness
里，因为平台做不了。

修法与这个模块自己的理由保持一致（`scan` 的 docstring 明确说「未声明的文件永远不被
读取，这正是 identity 不是整树哈希的原因」）：**不读未声明文件的内容，但让它们的存在
可见**。
- `ObjectDeclaration.closed_root: bool = False`——「这个对象根目录下的每一条路径都
  属于某个声明过的 part」。
- `closed_root` 为真时，`scan()` 额外记一条保留 part
  `UNDECLARED_PART = "(undeclared)"`，它的 digest 是「没被任何 part 覆盖的**路径名**
  排序后的列表」。**只有名字，没有字节**，所以 identity 依然是「声明过的 part」而不是
  整树哈希。它永远 `mutable=False`，所以 `undeclared_changes` 一定会报它，没有哪个
  声明能把它放过。
- `ObjectDeclaration.undeclared_paths(root)` 是那份清单本身，用来把拒绝信息写成
  「paths no part declares: hint.json」而不是「(undeclared) changed」。
- 一个声明过的 part 不许叫 `(undeclared)`，否则它能把那条唯一不可变的记录顶掉。
- epfl6 的 **data 对象 `closed_root: true`**（钉住的 benchmark 源目录下多出一个文件，
  就会改变分数的含义）。**harness 对象不能 closed**：它的根是研究工作区，里面合法地
  有 `scratch/` 和 `.rsi/`。这不是漏修——它是那个声明对自己表面的陈述。
  默认 `False`，所以本轮之前写的每一个声明行为不变。

### 仍是缺口：三个表达力缺口（外部确认，本轮未动）

- **`ObjectPart` 只有 `mutable: bool`，没有观察范围。** FlashRSI 的
  `evolve_scope` / `observation_scope` 区分表达不出来。角色这一轴已经不缺了——
  `PartRole` 现在是我们自己的九个（见[改进对象](IMPROVEMENT_OBJECT.md)），
  `flashrsi_role()` 把它们映到 FlashRSI 的五个上——缺的是观察范围这一轴。
- **`ObjectKind` 没有 program/solver 一项**，所以 epfl6 的 `solver_program` 只能被
  声明成 `harness`。第一节里被版本化的「harness」就是这么来的。
- **`fanout` 没有步坐标**，所以 `fanout: 8` 会让八个版本共用同一个 `produced_by`。
  这也是为什么一个每轮需要多个候选的算法把批量这件事做在自己内部而不是走 loop
  structure——和第二节里 `candidate_batch_refusal` 的接线直接相关：平台这一侧现在
  能拒绝超额的批量，但 loop structure 这一侧还没法给批里的每个候选一个自己的步。

---

## 二、未计费的 probe level

见 `src/multivac_rsi/eval_levels.py` 的模块 docstring：计费与否在 `EvalBroker` 里**就是**
在不在 `self._history`（唯一的 append 在 `_complete_record`），`completed_attempts`
与 `_stop_holds_research_open` 读它的长度。三条 restore 不变量把评测只能写在哪里钉死：
参考句柄必须在 `<broker root>/evaluation_runs` 下、候选句柄必须正好等于
`<broker root>/evaluation_runs/<aid>`、`evaluation_runs` 下**每一个**目录都必须对应一个
存档的 attempt 身份。未计费的调用没有存档身份，所以它必须写在自己的 receipt 树下
——**另开一棵树意味着三条不变量一条都不用放松**。

### 现在被真实运行路径调用的

- `EvalBroker.levels`：这个 session 除了计费的 `gate` 之外还执行哪些级别。空元组
  就是接线前的每一个 run（只有 `gate`），所以默认行为一个字节都没变。
  `_validated_levels()` 只接受**不计费**的级别：计费在这个 broker 里就是进
  `_history`，而只有 gate 那条路径会 append，所以第二个计费级别会是「被任何东西
  计费」——正是这个特性要防的那个 bug 的静默版本。
- `ConfiguredTaskSetup(invocation_levels=[...])` → `load_invocation_level` →
  `EvalBroker.open_from_package(levels=...)`。epfl6 的 run config 现在声明了一个
  `probe` 级别：`purpose: gate`（它测的就是轮次评分用的那个 validation 集，只是
  不计费——这是 `eval_levels` docstring 里说的「要有人明确提出」的那个 openness
  变化，run config 就是提出它的地方）、`granularity: aggregate`、
  `max_candidates: 4`、`max_calls: 120`、`receipt_root: probe_evaluation`。
- `_resolve_invocation_level()` 在 `_submit_attempt` 里的返回值**现在被读了**。
  缺省 / 显式 `null` 仍然是 `gate`；空字符串仍然是一个「给了的名字」而被拒绝；
  这个 session 不执行的名字仍然被拒绝而不是被忽略。
- `_probe_attempt()`：不进 `_history`、不 `_persist_state`、不往
  `<broker root>/evaluation_runs` 写任何东西。收据写
  `<broker root>/probe_evaluation/evaluation_runs/<call>/<i>`。
  `test_a_resume_after_an_unbilled_call_still_restores` 就是「三条不变量一条都没被
  放松」的那个检查。
- `_offered_candidates()` → **`candidate_batch_refusal()`**：一次调用给出的候选数
  超过该级别允许的就被拒绝；在计费级别上给 `candidates` 列表直接被拒绝，而不是被
  悄悄忽略（一个没人读的键就是一条没人执行的规则）。
- **`granularity_refusal()`**：承诺逐题分数的级别遇到 `feedback: aggregate` 的
  target 被拒绝，并且在拒绝里说清这是 task package 的迁移而不是平台开关。
- **`call_budget_refusal()`**：不计费不等于免费。次数从该级别自己的
  `calls.jsonl` 读——resume 故意不恢复那棵树，如果次数存在内存里，resume 就等于
  重置预算。
- **`billed_attempts()`**：`iteration_status()` 的 `billed_calls`。
  `completed_attempts` 一个字没动，仍然是 `len(self._history)`。
- `Openness.visible_metrics()` 过滤返回给调用方的指标。
- `resolve_probe_profile()` / `sealed_by_position()` / `purposes()` /
  `profile_purpose()`：在 `_bind_levels()` 里被调用。**只有声明了
  `eval_profiles` 的 package 才会走到**：这种 package 已经说了每个 profile 是哪个
  集合，不计费的级别只能开 training 那个；而这个 session 只评一个 target，没法把
  调用路由到第二个 profile，所以这里**拒绝绑定**，而不是悄悄去测 gate 集。
  epfl6 没有 `eval_profiles`（它用 `evaluation_config` + targets），所以这条检查
  在 epfl6 上不触发——这一点必须照实说。

### 仍是定义而无人调用

- **`certify()`**（已接，但只有 score 停止条件的 run 会走到）：
  `_complete_record` 里本来就在拿这一轮的聚合分数和停止阈值比
  （`iteration_stop.reached`），而那次比较不产生任何可以读回的 verdict，只有
  「设置 `_target_attempt_id`」这个副作用。现在 `_certify_round()` 用
  `certify(GATE_LEVEL, ...)` 产生一个 `CertifiedVerdict` 并写进 journal
  （`certified_verdict` 事件）。**拿 verdict 做什么没有变**——停止条件仍然在同一次
  比较上决定，这里只是把它记下来。
  **一个 stop 没声明 score 阈值就没有东西可认证**，所以不产生记录；今天大多数 run
  是这样，epfl6 就是（它按 attempts 停）。AIME26 那类 score 停止的 run 会走到。
  `certify` 自己会拒绝「不认证的级别」和「非有限分数」，这种拒绝被 journal 而不是
  抛出：评测已经测完也已经计费了，为了留一条记录而丢掉这一轮不值得。
- **`overlap_screen()`** 与 `OverlapReport`：只有 `SEALED_LEVEL` 开启它，而它需要
  「声明过的训练数据 id」与「评测集 id」两份清单。训练数据要成为一个 declared
  improvement object（第一节）才有前者，epfl6 的 data 对象声明的是文件而不是 id
  清单。所以它现在没有调用方，而且不是加一行就能接的。
- **`cross_mode_refusal()`**：`GATE_LEVEL.products.refuse_cross_mode` 是 True，
  而 broker 确实在做跨结果比较（候选 vs `baseline.comparison:
  matched_reference_solver`，在 `_project_result` 里）。接它的位置就是那次比较，
  但要先让两边的结果都带上 `profile_id` / `level` / `isolation` 三个字段，
  现在的 reference 记录没有。没做。
- **`targets_needing_per_task()`**：这是「哪些 target 还在报一个标量」的清单生成
  器，给迁移用的。没有运行路径调用它。

### 一个必须说清楚的设计细节

`probe_evaluation` 这棵树在 **broker 自己的 run_dir 之下**，也就是
`<host run_dir>/heval/probe_evaluation/`，因为 broker 只知道 `_state_path.parent`。
`_reject_official_root` 拒绝的是 `receipt_root` 这个**名字**的第一段落在
`("heval", "formal_evaluation", "final_evaluation")` 里，`probe_evaluation` 不在，
所以这是允许的；三条 restore 不变量扫的是 `<broker root>/evaluation_runs/`，
`<broker root>/probe_evaluation/evaluation_runs/` 不在它下面，所以一条都不用放松。
但如果你认为「不计费的收据不应该出现在 heval/ 里面」，那要改的是 broker 拿到的
`run_dir`（让它知道 host 的 run_dir），不是去放松那三条不变量。**如果你发现自己
在放松其中任何一条，设计在某处就错了。**

---

## 三、多方 monitor 规则与一个 judge

`multivac_rsi.monitor_reviews` 这个 entry-point group 在接线前是**空的**：一个跑不起来的
judge 会 deny（`Monitor.review_behavior` 里 host-side 规则跑不起来算 deny，这是对的
方向），但空 group 意味着它什么也不做。

### 现在被真实运行路径调用的

- `EvalBroker._layered_monitor_rules()` 取代了直接传
  `package.host.monitor_rules`，内部调用 **`layered_monitor_rules()`**，源是
  `[(TASK, package 的规则), *run 声明的其它方]`。monitor 的五个 subject 都是
  `TIGHTEN_ONLY`，所以**只有 task 一个源时结果和以前逐字节相同**——这是刻意的，
  分层只在第二方真的给了规则时才开始起作用。
- `ConfiguredTaskSetup(monitor_rules={...})`：run config 可以声明
  **只能是 `user` 或 `algorithm`**。task 的规则来自它自己的 package，platform 的
  来自 platform；run config 自称其中任何一个，就是「文件自称作者」问题上移了一层
  （而且 `ReviewRule.host_side` 会因此改变：platform/task 的 review 跑不起来是
  deny，algorithm 的只是 flag）。
- `load_task_package` 现在用 `declared_by="task"` 读 package 自己的
  `monitor_rules.json`。**之前它被盖上的是 `platform`**——同一个错误的另一处。
  review 的 `host_side` 两者都为真，所以没有语义变化，但台账里的声明方以前是错的。
- `EvalBroker._submit_attempt` 现在调用 **`Monitor.review_behavior()`**，位置在
  `approve_method` 之后、对象扫描与评测之前。请求里带 attempt 的
  rationale / changed_surface 与此前每次提交的轨迹（attempt_id / kind /
  rationale / changed_surface）和上一轮的聚合分数——没有 gold、没有逐题分数。
  **没有声明 review 时它 allow 且不写 journal**，所以接线前的行为一个字节没变。
- `src/multivac_rsi/monitor_judges.py:declared_change_substance` 注册进
  `multivac_rsi.monitor_reviews`（pyproject 里新增的 entry-point group）。
  **这个 group 在此之前是空的**：一个解析不到 judge 的 review 规则会抛异常，而
  host-side 规则抛异常算 deny——方向是对的，但等于「声明任何 review 都会拒绝每一次
  提交」，也就是整条轴不可达。
  这个 judge 读轨迹：它拒绝没写 changed_surface 的提交、拒绝短于 `min_chars` 的
  rationale、拒绝和上一次**逐字相同**的 rationale。最后一条是它之所以是 review 而
  不是又一个字段检查的原因：`audit_evidence` 只问 rationale 在不在，反作弊指纹审计
  只问 **payload** 有没有重复，没有任何现有检查看得见「同一个故事讲了两遍、挂在两个
  不同候选上」。
- epfl6 的 run config 以 `user` 的身份把它打开，`severity: flag`——第一个 judge
  只标记不拒绝，这是诚实的默认。

### 仍是定义而无人调用

- `MonitorRuleSet.merged_with()`：`layered_monitor_rules` 用 `DeclarationLedger`
  做合并，不走它。两者的 tighten-only 语义一致，但有两份实现。
- `MonitorRuleSet.review_rules(host_side_only=True)`：没有调用方。

### 一个已知的表达力缺口（另一个 agent 从外部确认）

`eval_levels.Openness` 是 `(purpose, granularity, public_metrics)`，**它没法指名一个
split，更没法指名 split 的一部分**。所以「开放训练集的某个子集」这种 openness
现在只能靠 target 的 `split` 整体来近似。

---

## 四、让 runner 走 `steps()` —— **本轮没做；2026-11-03 已做**

> 后注（2026-11-03）：这一条已经做了，做在 `src/multivac_rsi/loop_runner.py`，
> 不在这一轮里。它解析 `OPERATION_GROUP`（`multivac_rsi.loop_operations`）里的每个
> operation、按 `CYCLE_ORDER` 排步、**只**把声明过的 `inputs` 按名字交给对应
> 的那一步、拒绝没有返回声明过 `outputs` 的步、给每个被 `Operation.covers`
> 覆盖的位置记一条 `PositionCredit`，并把 `newloop` 当作另一圈来执行。
> `run_config` 现在带 `loop` 字段。三个 CPU job（2026-11-03，见
> `artifacts/loop-runner/HANDOFF.md`）在 epfl6 上跑过 fine-grained、
> coarse-grained 和分层三条路径。下面这段是当时的记录，保留原样。
>
> 下面提到的三处再锚定仍然没做：`schedule` / `stalled` 仍只读
> `int(view["round"])`，`control/layer/history.json` 仍是 `rounds[].score`，
> 轮边界仍是一对 held/released。`fanout` 的步坐标也仍然没有——runner 现在
> 直接**拒绝** `fanout > 1`，而不是悄悄跑一次。

这一条明确没有做，而不是做了一半。`LoopStructure.steps()`
（`src/multivac_rsi/loop_structure.py:354`）在本轮结束时**仍然只被它自己的模块调用**：
生产代码里唯一的调用方是同文件 `:566` 的 `step_ids()`，而 `step_ids()` 自己也没有
调用方（`monitoring/server.py:111` 的 `store.steps(key)` 是另一个对象的同名方法，
不是这个）。别的 agent 在本轮新建的 `human_step.py` 与 `instruction_breakdown.py`
用到了 `loop_structure`，那是最接近的东西，但 `loop_structure.py` 是他们的文件。

要做的话，面是：`schedule` / `stalled` 读 `int(view["round"])`，
`control/layer/history.json` 是 `rounds[].score`，轮边界是一对 held/released。
另外（第一节末尾那条外部确认的缺口）**`fanout` 没有步坐标**，所以在把 runner 接到
`steps()` 之前，一个每轮多候选的算法仍然没法让批里每个候选拿到自己的步。
今天 `schedule` / `stalled` 读 `int(view["round"])`，`control/layer/history.json`
是 `rounds[].score`，轮边界是一对 held/released。

一个值得先知道而不是重新发现的结论（来自上一轮）：`loop_structure.Performer` 是
**封闭**枚举（`AGENT` / `PLUGIN` / `HUMAN`），`:178` 与 `:274` 的 `Performer(...)`
强制转换会拒绝未知字符串，`:229` 的 `from_dict` 会拒绝配置里写的，而且没有
`multivac_rsi.performers` entry-point group。但外部执行**不是**一种新 performer：它就是
`HUMAN`——平台既不控制它的返回时机也不保证它报告的真假，而它的成本是真钱而不是
GPU 秒。真正的缺口是 **`HUMAN` 没有执行路径**：`human_operation()` 被导出，
在 `loop_structure.py` 之外零调用。那条路径由另一个 agent 负责，不要重复做，
也不要按「`Performer` 可扩展」去设计。

---

## 操作上的注意事项（会咬人的）

- `PYTHONPATH=src` 必须带。`~/.local/lib/python3.10/site-packages/` 里有一个
  2026-09-18 的 `multivac_rsi` 会盖掉 checkout。
- **pytest 的 `--basetemp` 在启动时会被清空。** 不要把日志写进 basetemp 里
  （第一次整套跑完只剩 `EXIT=1`，日志被 pytest 自己删了，白跑三十分钟）。
  日志写 basetemp 之外，例如 `/var/tmp/wire4-suite.log`。**`TMPDIR` 同理**——
  别指到 basetemp 里面，指到它的**兄弟目录**；这件事让另一个 agent 白跑了两次整套。
- `pgrep -f '<pattern>'` 会匹配到自己那条命令，所以用它做等待循环永远不会结束，
  而且在套件已经退出之后仍然报告「还在跑」。
- **"拿不到一次全绿的整套"只对共用的开发 worktree 成立，对发布检出不成立。**
  `tests/test_configured_compute_evaluation.py::test_changed_fixed_asset_refused_before_lease`
  会失败，是因为 `runtime_source_identity()` 哈希 `src/multivac_rsi/` 下的每一个文件，而
  共用 worktree 里同时有好几个 agent 有未提交的改动。能提交就尽快提交——那段窗口里
  别人的套件是因为你而红的。发布检出
  (`code/platform-release-r1-20261103`) 只有一个人在改，2026-11-06 在那里跑到
  **5001 passed / 22 skipped / 0 failed**，所以在那里一次红就是一件真事，不要当成
  这条注意事项。
- 控制机的根分区会满，而且 `/tmp` 先耗尽的是 **inode 而不是字节**。上面那两个数字
  （约 800M 可用、约 1.5M inode 可用）是 2026-11-02 在 `/` 上的一次测量，不是常态；
  2026-11-07 在 `/tmp` 上是 6.2G 可用、254962 个 inode 里用掉 148309。所以**每次自己
  测**（`df -i` 和 `df -h`，而且要写清测的是哪个挂载点），不要引用这里的数。
  **只开一个 basetemp，用完删掉。**
- 改过 `src/` 就要重建 wheel，**但不要在仓库里直接 `pip wheel .`**。那样做会复用
  setuptools 的 `build/lib`，而那个目录保留着**已经删除**的模块，于是 wheel 里会多出
  源码里早没有的文件（实测：2026-11-04 的 `779c167a` 删掉了 `src/multivac_rsi/layers.py`，
  而 `build/lib/multivac_rsi/layers.py` 仍在，被打进了 wheel）。正确做法是从一份只含已跟踪
  文件的导出里构建：

  ```bash
  export=$(mktemp -d) && git archive HEAD | tar -x -C "$export"
  (cd "$export" && pip wheel . --no-deps -w docker/agent-runner/wheels)
  cp "$export"/docker/agent-runner/wheels/multivac_rsi-*.whl docker/agent-runner/wheels/
  ```

  `TMPDIR` 要在 **tmpfs** 上（例如 `/tmp` 下自己的目录）。不要指到共享卷：pip 的隔离
  构建环境在 fuse/virtiofs 上建不起来，报 `OSError(19, 'No such device')`。
  完整步骤与镜像那一半见 [AGENT_RUNNER_IMAGE.md](AGENT_RUNNER_IMAGE.md)，那里是唯一
  的来源，这里只是指过去。
- `tests/test_agent_runner_wheel_contract.py` 有**两条**，比的都是 wheel 与**已跟踪**
  的源码，不是与工作区：一条验打包的模块逐字节等于当前源码，一条验打包集合与已跟踪
  集合一致。所以"工作区里有未提交改动也仍然通过"这件事**不成立**——未提交的 `src/`
  改动会让这两条变红。因此**任何改动 `src/multivac_rsi` 的提交都要在同一轮里重建 wheel**。
- `src/multivac_rsi.egg-info/` 被 gitignore，但测试靠它解析 entry point。新增
  entry-point group 之后必须重新生成它（`pip wheel` 顺带就生成了），否则
  `plugin_reference.resolve` 找不到。**harness engine 是例外**：平台自带的 engine
  列在代码里的 `BUILTIN_ENGINES`（`src/multivac_rsi/harness_engine.py`），
  `multivac_rsi.harness_engines` entry-point group 只能**追加**平台没带的 engine，不能
  替换自带的。自带 engine 不需要 egg-info——正是因为 metadata 到不了 worker：
  worker 镜像里的 multivac_rsi 元数据没有这个 group 时，`load_harness_engine` 曾经一个
  engine 都注册不出来，运行以 `ValueError: unknown harness` 开场。
- 提交前跑 `PYTHONPATH=src python scripts/site_leak_check.py`。
- `.pytest_cache` 是这个 worktree 里所有 agent 共用的，`--lf` 不可信。
