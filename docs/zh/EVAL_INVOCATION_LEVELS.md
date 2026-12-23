# 评测调用级别（Invocation Levels）

`src/multivac_rsi/eval_levels.py`，外加 `eval_contract.EvalProfile` 上的一个字段。
测试：`tests/test_eval_levels.py`。

“改进侧能否低成本地向评测器发起查询？”看似是一个问题，实则是三个相互独立的问题。由于三者各自独立变化，代码将其拆分为三个对象。

| 维度 | 决定内容 | 类型 |
| --- | --- | --- |
| 公开度（Openness） | 哪个数据集可见、以何种粒度公开、暴露哪些指标 | `Openness` |
| 访问量级（Access volume） | 何为*计费*（billed）尝试、单次调用候选数、单任务重复次数 | `AccessVolume` |
| 评测产物与拒绝策略（Products / refusals） | 认证结论（certified verdict）、重叠筛查（overlap screen）、跨模式拒绝（cross-mode refusal） | `EvaluatorProducts` |

`InvocationLevel` 是上述三个维度再加上其回执写入根目录的一个具名组合。平台内置三种级别：`probe`、`gate`、`sealed`。

## `probe` 探测级别，以及为何它不是简单调大预算

`stop: {mode: attempts, max_attempts: 15}` 正是种群进化算法无法在此直接运行的原因：OPRO、EvoPrompt、GEPA、ADAS、DarwinX 等算法往往需要数百次候选评测。直接调高 `max_attempts` 是错误的解法，因为那会改变一次正式运行（official run）的语义。

`probe` 是一种*不计入尝试配额的独立调用（unbilled invocation）*。`billed_attempts()` 仅统计计费调用，因此在上限为 15 次尝试的任务中执行 300 次 `probe` 外加 3 次正式尝试，计费尝试数仍为 3——这正是由单测严格守护的不变量。

有两条极易忽略的约束直接在 `InvocationLevel` 构造函数中强制执行，而非交由调用方自觉遵守：

* **绝不允许写入正式回执路径。** `OFFICIAL_RECEIPT_ROOTS` 包含 `heval`、`formal_evaluation`、`final_evaluation`——即当前真实运行回执所在的运行目录根路径。任何非计费级别只要将回执根目录指向其中之一，都会被直接拒绝。`probe` 统一写入 `probe_evaluation`。
* **绝不允许使用封存（sealed）评测配置**，否则封存即告失效。

因此，`probe` 绑定到**训练（training）**评测配置。当没有任何评测配置声明 `purpose: train` 时，`resolve_probe_profile()` 会直接**拒绝**，因为另一种做法——悄无声息地对门控集（gate set）发起非计费探测——属于未经授权的公开度变更。调用方可以显式传入 `allow_gate_fallback=True` 作出这一选择，此时解析结果会携带 `fallback=True`，以便探测回执如实记录实际命中的数据集。无论是否允许回退，封存配置都绝不会被返回。

`AccessVolume.max_calls` 的存在是因为“不计尝试配额”不等于“零成本”：`probe` 依然消耗算力，因此调用级别可以在不将这些调用转化为正式尝试的前提下限制总调用次数（`call_budget_refusal`）。

## 基于现有评测配置划分三类数据集

`task_package.py` 中的 `eval_profiles` 一直以来都是 `tuple[EvalProfile, ...]`，其中 `primary` 仅取 `[0]`；而 `multivac_rsi_evals_ai4ai/ai4ai.py` 在生产环境中早已将 `eval_profiles[1]` 用作封存集（配备 `evaluator_fingerprint`、不可偏离原始版本的选样意图文件、`expected_rows=413` 以及 `audit_final_replays`）。此处唯一新增的，是一个标明每个评测配置**用途**的字段：

```json
{ "benchmark_key": "gpqa", "purpose": "train", ... }
```

`EvalProfile.purpose` 默认为 `""`，此时 `profile_purpose()` 会回退到唯一依赖位置语义的任务包所约定的含义：`[0]` 为 `gate`（门控集），其后的所有项均为 `sealed`（封存集）。任何配置都不会因意外而变成训练配置——任务包必须显式声明。这也是 `probe` 默认拒绝而非静默回退的原因：目前*没有任何*任务包声明训练配置，诚实的做法是要求“显式声明一个”，而不是提供静默默认值。

### 位置回退规则在一个现有任务包上并不成立

`examples/task_packages/godel_gpqa_drop` 声明了 `["eval/gpqa.json", "eval/drop.json"]`：这是两个基准测试，并无封存集。按位置回退会把 `drop` 误判为 `sealed`，而事实并非如此。由于目前尚无任务包声明 `purpose`，且运行主循环中还没有代码读取 `profile_purpose()`，这一误标暂时处于潜伏状态而非线上触发——但它说明位置回退只是针对 ai4ai 结构（先 `eval/proxy.json` 后 `eval/formal.json`）的兼容便利，并非通用准则。`sealed_by_position()` 会返回所有仅因索引位置而被视作封存的评测配置，在将任何调用级别绑定到这些配置之前，必须先为该列表中的配置显式声明 `purpose`。

## 复用既有能力，而非重复造轮子

* **avg@k** 即 `EvalProfile.official_eval.n_attempts`（例如 Harbor 的 AIME26 基线为 0.358 avg@4）。`AccessVolume.effective_repeats(profile)` 默认遵循该配置，仅在调用级别显式指定数值时才予以覆盖。
* **单指标 `public` 标志**即 `eval_config.MetricGoal.public`。`Openness.visible_metrics()` 会与之取交集，因此在 `public_metrics` 中点名某个非公开指标也无法将其公开。该标志只能收紧（隐去）指标，不能放宽。

## 逐任务得分是一场迁移而非开关——已有五个任务包完成迁移

启用逐任务（per-task）反馈意味着显式声明 `EvaluationTarget.feedback: per_task`。`targets_needing_per_task()` 会精确列出尚未声明该模式的目标，而非凭空猜测；`granularity_refusal()` 则阻止逐任务调用级别去服务仅支持聚合（aggregate）反馈的目标，避免返回伪造的逐题拆解明细。此前受阻于这一能力的算法正是 GEPA 与 RSIHub 的 `gepa`。

`EvalBroker` 现已支持执行该模式（`eval_broker.FEEDBACK_MODES`），且五个计分切分包含多于一个实例的 `solver-checker` 任务包均已声明启用：`epfl_lut6_synthesis`、`iea37_wind_layout`、`miplib2017_primal`、`roadef2020_rte_maintenance`、`roadef2026_segment_routing`。十个 `fewshots` 任务包则无需声明：每个任务包仅以 `score: objective` 评测单个实例，其聚合值本身*就是*该实例的测量值，且 `solver_checker.extra_metrics` 早已上报 `measured_value` / `record_value`。

三条规则确保该模式稳固受控：

* **每一行仅包含实例自身的原始测量值，绝不包含相对得分。** `eval_broker.per_task_rows()` 仅放行 `measured_value`、`record_value`、`feasible`、`note` 与 `seconds`，并*按字段名*拒绝 `score`、`ratio`、`gap`、`relative_gap` 及其同类衍生项。差值（gap）为零会被误读为已达理论上限——此前在单实例切分中正是通过公开 `measured_value` / `record_value` 修复了这一缺陷；逐任务模式只是将该披露推广至每个实例，而字段名拒绝机制则防止相对得分从单实例层面卷土重来。
* **封存集绝不允许按实例读取。** 凡设置 `final_protocol=True` 的会话，或绑定到 `purpose` 为 `sealed` 的评测配置的会话，一律直接拒绝 `per_task`——这与该类会话绝不执行任何非计费级别的规则互为孪生约束。
* **计费路径的可见粒度绝不窄于非计费路径。** 门控级别（gate）直接投射*评测目标（target）*所声明的粒度，因为 broker 的主评测路径正是 gate 级别，且 `_validated_levels` 拒绝注册第二个计费级别。非计费级别则读取自身的 `openness.granularity`，因此它看到的粒度只能比 gate 更粗或相同，绝不可能更细；声明为 `aggregate` 的 `probe` 只能获得聚合结果。

## 评测器新增的能力与拒绝边界

* `certify()` —— 由声明具备认证资格的调用级别对照预设阈值给出认证结论（verdict）。给出认证结论是评测器的职责；至于拿到结论后*采取什么行动*，则属于循环中“实验到观测（experiment-to-observe）”连接线上的职责。
* `overlap_screen()` —— 筛查哪些评测样本同时出现在已声明的训练数据中。它并不解锁任何新算法，而是为“相信评测分数”提供依据。它筛查的是*已声明*的样本 ID，因此依赖于将训练数据作为已声明的改进对象（`multivac_rsi.improvement_object`）纳入管理。
* `cross_mode_refusal()` —— 仅当评测配置（profile）、调用级别（level）与隔离模式（isolation mode）三者完全一致时，两个分数才具备可比性。任何不一致都意味着把两种不同的测量伪装成同一个数字。这是放开非受限模式（unrestricted-mode）路径的前置条件。

## 三类数据集对应三个会话，而非同一会话的三个级别

一个 broker 会话严格绑定到**唯一一个**评测目标：`evaluation_target` 在 `__post_init__` 中即被冻结，后端仅针对该目标协商一次，所有计分路径发送的也都是这同一个目标。`_bind_levels` 对此有明确表述。因此，门控集与封存集分属两个独立的会话，正是这一点使安全语义成为结构性隔离而非运行时检查：非计费级别之所以无法触达封存集，是因为它所在的会话根本就不评测封存集。

`_validated_levels` 仅接受将**非计费**级别作为附加级别，因为在 broker 中“计费”的定义*就是*写入其 `_history`，而只有 gate 路径会向 `_history` 追加记录。`SEALED_LEVEL` 属于计费级别，因此永远不能作为附加级别挂载——封存评测是其专属独立会话中的计费主路径。

### `EvalBroker.open_final` 与指定候选物（DesignatedCandidate）

`open_final(target, receipt_root=...)` 用于开启这一终评会话：仅限 Host 调用，禁止绑定任何非计费级别（`probing a sealed set voids the seal`），且其回执根目录必须属于 `OFFICIAL_RECEIPT_ROOTS` 之一。它不维护单独的状态文件——回执目录树本身*就是*它的状态，Host 断点恢复时同样直接从该回执树还原。

传入该会话的是 `DesignatedCandidate`——这一此前缺失的操作原语，正是过去运行终评测量不得不绕开 broker 的原因：常规提交是在 **Agent** 工作区下解析 `path`，而终评协议所测量的候选物则是冻结在*产出该候选物的会话*的 Host 私有存储中的产物。它同时携带同一组字节的两种身份摘要：

* `recorded_sha256` —— 产出会话所记录的 `payload_digest`（即 `SubmitRecord.payload_sha256`，或绑定引用的摘要）。终评会话会**重新计算摘要并在不匹配时直接拒绝**。正是这一步把“最终接受评测的产物就是当初通过门控的那个产物”从约定变成了硬性机制。在此之前，`configured.finalize` 只是向回执上下文写入一个没有任何地方会去比对的 `candidate_sha256`。
* `candidate_sha256` —— 所配置的评测器用于生成指纹的身份标识，供 `validate_evaluation_receipt` 与回执中的 `model_fingerprint` 进行比对。通常与上述摘要相同；但 `multivac_rsi_evals_rsibench/gpqa_harness.py` 使用的是 ArtifactStore 摘要（对同一组字节采用另一种哈希函数计算）。默认等于 `recorded_sha256`。

终评回执写入 `<receipt root>/<label>`，与历次运行存放回执的位置完全一致，因此 `final_evaluation/*/receipt.json` 可以无差别地读取新旧运行目录。`configured.finalize` 以 `final_evaluation` 调用该接口，`multivac_rsi_evals_ai4ai/ai4ai.py` 的 Formal 阶段以 `formal_evaluation` 调用该接口；如今整个代码库中唯一向评测后端分配回执目录的模块就是 `eval_broker.py` 本身（外加在提交已分配好的目录内部组合子组件的 `evaluators/group.py`）。这一收口清单由专门的单元测试严格守护。

## 尚未在此处实现的部分

目前非计费级别仍只能通过任务安装配置（task setup）自身的选项进行绑定，且 `resolve_probe_profile` 对未声明训练配置的任务包依然直接拒绝而非静默回退。逐任务反馈现已可实际执行，但仍需按任务包逐一声明（见上文），目前仅由 `solver_checker` 评测器产出，且 `UnifiedEvaluationConfig.execution_target()` 拒绝在评测组（evaluation group）层面组合逐任务反馈：评测组会为各成员的指标添加命名空间前缀，而逐实例明细行没有这类命名空间，强行组合会把单个成员的实例冒充为整个评测组的实例上报。
