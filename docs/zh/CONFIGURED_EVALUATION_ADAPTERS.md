# 配置评测后端

Task Package 的 evaluation target 决定 evaluator。`Host.from_task_package()` 统一装配配置、Broker、评测后端与 Monitor；Agent 通过 Gate 提交冻结候选、查询进度、读取反馈和选择结果。支持同步提交，以及返回句柄的异步提交。真实库验收见[进度记录](../PLATFORM_PROGRESS_2026-10-08.md)。

## 内置后端

`command` 执行配置命令并读取 `metrics` JSON 回执。`lm_eval_harness` 可直接调用官方 `python -m lm_eval`，解析原生结果目录；也可使用自有包装命令。运行环境负责依赖，平台不会自动安装。官方 CLI 路径会校验原生 task 定义实际使用的 split，并保存实际样本数和 task version。

以下是 evaluation target 的配置片段，放入现有 evaluation config 的 `targets` 数组：

```json
{
  "id": "main",
  "modality": "llm",
  "adapter": "lm_eval_harness",
  "backend_api_version": "multivac_rsi.evaluation_backend.v1",
  "execution_mode": "async",
  "required_capabilities": ["asynchronous"],
  "suite": "arc_easy",
  "split": "test",
  "candidate_kind": "final_model",
  "feedback": "aggregate",
  "metrics": [{"id": "arc_easy.acc,none", "direction": "maximize", "public": true}],
  "evaluator_runtime": {
    "fingerprint": "evaluator-image@sha256:<实际镜像摘要>",
    "python": "/evaluation_env/bin/python",
    "model_args": {"device": "cpu", "dtype": "float32"},
    "limit": 2,
    "batch_size": 1,
    "seed": "23,23,23,23",
    "timeout_s": 7200
  }
}
```

这仍是配置片段，需填入已有任务包并替换实际环境路径和 fingerprint。已验证的环境为 lm-eval 0.4.9.2、Transformers 4.57.6、HF Hub 0.36.2；ROLL 原环境的 Transformers 5.2 不兼容此版本 lm-eval。ARC 两题仅证明接口执行，不是五类任务复现。任务名、split、prompt 和 metric 必须按实际库版本及研究协议核对。

原生CLI配置已按官方`v0.4.9.2`接口补充以下能力（本轮为本地协议检查，未重新
运行真实库）：

- `model_args`使用JSON对象传递；`pretrained`绑定提交候选，不可覆盖。模型路径
  中的逗号、引号或花括号不会改变参数语义。`model=vllm`可选择库内vLLM模型
  后端，但不因此证明vLLM/MiniCPM已可加载。
- `samples`是`{"task_name":[题目索引,...]}`对象，索引必须唯一且非负；不能同时
  设置`limit`。回执检查对应任务实际effective题数，保存requested_samples。
  请求索引和题数是执行证据的一部分，不是原始数据身份或逐题答案的独立认证。
- `gen_kwargs`是生成参数JSON对象；`device/system_instruction`按原生CLI传入。
  `apply_chat_template`可为布尔值或模板名；多轮fewshot要求启用模板。
- `include_path`绑定可信自定义任务目录，必须给出`include_path_sha256`。摘要
  使用平台`payload_digest(kind="final_model", answers={}, path=目录)`；评分前后
  都核验源码，回执保留其摘要。目录可包含YAML和相关处理代码，不对任务名称
  写Kernel分支。源码固定不等于外部数据已经固定；数据来源仍由任务协议绑定。

原生runtime拒绝未知字段、错误参数类型和不合法的timeout/seed/采样组合。
新增CLI能力不通过自动升级依赖获得；选定版本必须支持这些参数，版本声明可
用`version/dependencies`绑定并由同一解释器检查。自有`command`仍是明确选择的
独立包装协议，原生CLI选项不会自动补入它。

`fingerprint/image`声明用于协议身份；仅填写它们时，适配器仍执行配置解释器中的
本地子进程。现在可以通过`evaluator_runtime.execution.transport=compute`显式
选择公共算力执行层，申请HEVAL环境、传入冻结输入并取回回执。具体资源、
源码摘要和资产绑定见[配置算力评测执行](../CONFIGURED_COMPUTE_EVALUATION.md)。
训练/推理插件装配已有初版；独立三库小模型smoke已验证训练权重、vLLM生成和
lm-evaluation-harness HF评分。该smoke未经过同一个Agent配置运行，仍不能作为
公共Agent闭环或五任务复现验收，见[镜像准备记录](FRAMEWORK_IMAGE_PREPARATION.md)。

## 生命周期与 Agent 操作

```bash
multivac-rsi eval submit-attempt --kind final_model --path artifacts/model-001 --async \
  --rationale "Agent chosen change" --changed-surface weights
multivac-rsi eval attempt-status <attempt-id>
multivac-rsi eval wait <attempt-id> --timeout 30
multivac-rsi eval last-result
multivac-rsi eval request-final --attempt-id <attempt-id>
```

`wait` 超时仅结束本次观察，保持原句柄和正在运行的评测；不取消、不重跑。读取 status/wait 不代替 Agent 读取反馈。`--timeout` 是观察超时；evaluator runtime 的 `timeout_s` 默认 7200，任务总时间限制单独配置。

版本化后端实现 `capabilities/evaluate/status/wait/cancel/resume/receipt/usage`，以 `evaluation_backend` 类别注册。内置线程桥支持异步执行、取消排队任务及恢复已完成回执；不支持中断已开始的 scorer 或 Host 重启后重接正在运行的评分任务。任务要求不支持的能力时，启动拒绝。GPU 和 token 用量未测量时返回 null。

注册后端和直接绑定Broker的后端经过同一能力协商。能力标志必须是布尔值，
模态/候选/反馈集合冻结为非空名称的frozenset，不能用字符串`"false"`或一个
字符串代替集合。配置`execution_mode=async`本身就要求asynchronous能力，无需
另加required_capabilities；Agent不能用`--async`绕过已协商的同步限制。

required_capabilities是共享生命周期操作列表：asynchronous、cancel_pending、
cancel_running、resume_running、resume_completed。列表中的未知名称、重复项、
错误类型及不支持的API版本在构造插件前拒绝。仅绑定同步scorer不能满足生命周期
声明；可用注册的EvaluationBackend或显式线程桥承载。Broker投影aggregate、per_task
或none反馈（`eval_broker.FEEDBACK_MODES`），不支持的反馈模式也在绑定时拒绝，避免
评分后才发现不能返回。

per_task每个实例一行，只报该实例自己的测量值和它所对标的记录值
（`measured_value` / `record_value`）；`score`、`ratio`、`gap`、`relative_gap`
这类相对分数按名字拒绝——gap 归零会被读成天花板，问题自身的数值不会。三条约束
同时成立：目标声明该模式才会投影；final/sealed 会话与 sealed profile 直接拒绝该
模式；未计费的 level 只有自己声明`openness.granularity: per_task`时才看到行，
所以它只能看到比计费路径更少的信息，永远不会更多。

modality是用户可扩展的非空名称。llm/vlm/agent是常用标签，自定义物理/仿真
评测可以声明其他名称；是否支持由后端capabilities判断，Kernel不添加领域枚举。

指标保留原始量纲。第一个公开声明指标为主指标；其他指标独立返回。`minimum_delta` 与 `direction` 控制主指标改善判定。当前不支持隐式组合指标或外部 adapter 的 bit/per_item 反馈。

## 配置与回执的公共边界

Broker深度冻结评测配置。同步scorer、异步backend与插件factory获得独立JSON
副本，不能通过修改嵌套对象改动权威目标。每次候选或reference调用都带有Host
生成的`execution_context`，包括attempt_id、candidate_sha256、purpose和requester。
同步与异步采用同一候选身份，不以训练模型名或运行目录代替冻结摘要。

公共`validate_evaluation_receipt`检查`EvaluationReceipt`类型、配置声明的
evaluator fingerprint、冻结候选digest、全部声明指标、有限数值与JSON内容，并
生成不可变副本。Broker对原生第三方后端重新核验，不依赖后端自称完成；恢复的
未完成候选/reference在读取回执时经过同一验证。线程桥恢复已完成回执也检查其
结构和数值，Host当前配置的身份仍由Broker核验。错误回执不产生可选择候选；
原始异常留在Host，Agent仅收到固定失败分类。

旧`restore_completed_code_attempt`已删除，不允许直接注入分数重建完成候选。
当前恢复使用记录过的候选、评测句柄和实际回执，不新增旧格式迁移入口。

插件返回的metrics必须是非空字符串键对应的Python int/float有限数值，不能用
布尔、数字字符串或NaN代替。metadata为JSON对象。所有配置声明指标都须存在，
包括私有指标；Broker随后按可见性过滤反馈。未声明身份的独立后端调用只能验证
已知部分，不能作为固定协议验收证据。

命令适配器可把原生库的metrics输出包装成平台回执：未提供的身份字段由受信任
适配器绑定配置fingerprint和本次execution_context。若原生输出显式给出身份，
空值、错误类型和不匹配值不能被默认值替换。失败调用清空适配器当前receipt，
不返回上次成功回执。fingerprint是身份一致性检查，部署者仍需核验它对应的
实际版本/环境，不能以随意填写字符串证明依赖已固定。

## 自有评测插件

### 失败分类

异步状态可以提供 `EvaluationStatus.failure=EvaluationFailure(kind, retryable)`。`kind` 仅支持 `infrastructure`、`candidate`、`evaluator`、`provider`、`unknown`；`retryable` 必须为布尔值。未声明分类时，Broker 返回 `unknown/false`。分类不包含自由文本，原始报错留在控制侧。

同步库适配器通过共有异常显式声明语义，线程桥会将它持久化到原句柄：

```python
from multivac_rsi.evaluation_backend import EvaluationExecutionError

raise EvaluationExecutionError(
    private_diagnostic,
    kind="infrastructure",
    retryable=False,
)
```

不要将所有 `ValueError` 或非零退出猜成候选失败；只有适配器了解任务语义时才标明类别。Broker 校验回执失败属于 `evaluator`。Agent 的 `attempt-status/wait` 只获得通用错误及 `failure` 的两个白名单字段。`retryable` 是诊断声明，平台不会因此重跑评分、切换 driver 或产生研究方案；provider refusal 也不能用于自动绕过或重试。当前线程桥仍不支持恢复失败/正在运行的句柄，新增分类不改变这些能力。

### 逐项结果类别

评测的分数是若干项（实例、任务、会话）的平均。有些项并不是测量：会话超时或没
交答案时拿任务的罚分（AISLE 的 14.0、120），被截断的 Agent 运行拿 0。平均进去
后它们看起来像测量值——pKa 冒烟里 7.20 是两个 14.0 罚分加两个真实误差 0.044 与
0.756。

插件可以逐项说明发生了什么：把 `multivac_rsi.outcome_classes.summarize(classes,
scores, metric=...)` 的记录放进回执的 `metadata["outcomes"]`。类别只有五个：

| 类别 | 含义 |
|---|---|
| `scored` | 评测器测量了这一项的答案，分数是测量值 |
| `rejected` | 交了答案，但检查器按任务规则拒绝（格式错、越界、不安全），没有测量值 |
| `no_submission` | 正常结束但没有交答案 |
| `timeout` | 超出时限 |
| `error` | 其他原因失败：崩溃、非零退出、检查器或容器故障 |

记录含每类计数、每项类别，以及只在 `scored` 项上的主指标均值
（`scored_mean`）。类别由插件判断，平台不猜。它**只是旁注**：回执 metrics、
主指标、gate、promotion、relative gap 照旧计算且不读它，Agent 的反馈投影也不
带它。`control/result.json` 的每个回执与 `python -m multivac_rsi.runs`/网页控制台的回执行显示
它；没有记录的评测显示 `unclassified`，记录不自洽显示 `malformed`。多运行对比
（终端 `C`、网页 compare）在曲线下列出每个运行的计数：留出回执合计、全部回执合
计，各说明有几个回执没有记录；计数不做跨回执平均。同一次测量只算一次：复用另一
标签回执的最终标签（`same_candidate.json`）不计，适配器逐字节抄写的参考回执副本
（Harbor、GPQA、OSWorld 的 `heval/baseline_receipt.json`）按回执内容摘要去重，
两份中保留最终评测那份。

现在报类别的评测：

| 评测 | 每项是 | 怎么分 |
|---|---|---|
| `solver_checker`、`checked_plan_harness`（AISLE 等） | 实例 / 会话 | 会话超时 `timeout`、失败 `error`、无计划块 `no_submission`；有计划时按检查器 |
| WildClaw 内外两个适配器 | 任务 | 运行器 `scored`；否则 `agent_timed_out` 为 `timeout`，其余 `error` |
| OSWorld 内外两个适配器 | 任务（回执里按序号 `task-001`，不写任务名；任务名在旁边逐任务记录里） | 循环 `scored`（含模型请求中途失败但检查器已测的）；否则 `timed_out` 为 `timeout`，其余 `error` |
| Harbor（AIME26 等，权重与 harness 两种） | trial（读 Harbor 每个 trial 的 `result.json`） | 无异常且有 reward 为 `scored`；`AgentTimeoutError` 为 `timeout`（照旧按 0 分算进 accuracy）；其余异常为 `error`。trial 记录对不上 `n_total` 时不写记录 |
| RSIBench GPQA（权重与 harness） | 题 | harness 会话超时 `timeout`、失败 `error`；有 A–D 字母为 `scored`；没有 `FINAL:` 字母为 `no_submission` |

AAR 仍是 `unclassified`：上游 native composite 只交回每个基准的均值、置信区间和
有效样本数，被它的有效率 / 去混淆规则排除的样本不说原因，逐样本类别会是猜测。
要分类得让上游 runner 交出逐样本结果（它是评测指纹的固定源文件之一）。

**`checked_plan_harness` 只在没有会话触达模型时整批作废。** 触达模型指会话以
`ok` 结束，或它的原生轨迹里记有模型响应（`tokens.model_calls` > 0；只有轨迹事件
不算，请求全被拒的会话也会写事件）。一个会话都没触达时，测的是环境而不是
harness，照旧是 `infrastructure` 失败（`retryable: true`：基线会自动重测至多两
次，练习与参考 Agent 可以重交；最终评测目录封存后从不重测）。触达了模型却全部
超时的，照常出回执：每个实例按检查器的不可行罚分计，类别 `timeout`，与部分超时
时超时实例的算法一致，也与上游 AISLE"没提交记 0 分、不作废"一致。2026-11-19 之
前的条件是"没有会话以 `ok` 结束"，`aisle-pka-smoke-20261118g` 的最终评测因此在
两个会话各调用模型 47、59 次后被整批作废。`plan_harness.json` 另记
`sessions_reached_model`。

**`checked_plan_harness` 可以并行评测。** 选项 `max_parallel_evaluations`（缺省 1，
即一个评测结束才开始下一个，与以前相同）与 Harbor 同名选项一样：同时最多跑 N 个
已提交的评测，其余按提交顺序排队。每个评测各用自己的运行目录、自己的 Driver 代理
scope 和自己的 env 租约（`session.cpu`、`session.mem_gb`，0 卡），所以 N 个评测同时
持有 N 个 env 租约、最多 N × `session.concurrency` 个会话。会话之后的 checker 步骤
（只复制并检查计划，几秒）仍在评测 Host 上一次一个评测地跑。它不进评测身份：指
纹、协议和每个分数在任何取值下都一样。插件用 `required_gpu_leases()` 声明一个评测的
env 租约（0 卡），启动检查按 `max_parallel_evaluations` 乘 N，与常驻租约一起对照
`max_concurrent_leases`（见 [运行入口](CONFIGURED_RUN_ENTRY.md)）。

**评测指纹因此变了。** 每个评测的 evaluator fingerprint 都对它自己的源文件取
sha256，所以给它加分类记录（或会话时长）就换了指纹，分数的算法并没有变。
`v02/p2-classes-more` 换了这 7 个：OSWorld 内层 `osworld-harness` 与外层 outer
harness、Harbor 的权重与 harness 两种（`harbor_evaluation.py`、`harbor_weights.py`）、
`rsibench-gpqa` 与 `rsibench-gpqa-harness`、`checked-plan-harness`
（`plan_harness_backend.py`）；此前 `v02/p2-outcome-classes` 换过
`solver-checker`、`checked-plan-harness` 和 WildClaw 内外两个；
`v02/plan-harness-all-timeout` 又换了 `checked-plan-harness`（上面的作废条件），
`v02/plan-harness-parallel` 再换一次（它的两份源文件加了并行选项，算法不变）。同一运行里参考与候
选用同一份代码快照，不受影响；改动前写下的 baseline 回执会被之后测的候选按"协议
不同"拒绝，需要重测参考。

### 回执旁的其他事实

都只是新字段，分数、gate、晋升和 Agent 反馈都不读：

- `checked_plan_harness` 回执的 `session_seconds`：每个被评测会话自己的墙钟秒数
  （worker 行的 `elapsed_s`，超时的也算）。`per_task.seconds` 不变——它量的是检
  查器跑打包后计划程序的时间，那个程序只把计划吐回来，所以总是 0.0；`per_task`
  会进 Agent 的逐项反馈，因此没有改它。
- `control/result.json` 的 `held_out.split_reuse`：留出回执的分片是否也是练习过
  的分片（练习分片 = 最终评测前所有回执的分片，加 run intent 配置的评测分片）。
  `same_as_practice` 为 `true` 时（AIME26 的 `full_30_2026`）留出分数其实是练习分
  数；`held_out` 键名不变以保持兼容。两个控制台在 measured 视图顶部打这句话。
- 轨迹 journal（`monitor_trajectory.jsonl`）每行字段仍截到 240 字；Agent 每轮理由
  （`declared`、`rationale`）更长时，全文（单条至多 16000 字、整个文件至多 4 MiB，
  同一进程里同一理由只存一次）写在旁边的 `monitor_trajectory_texts.jsonl`，该行的
  `full_text` 字段给出文件名、sha256 和字数；超出上限或写失败时写明没保存，写行本
  身从不因此失败。这两个字段按控制器持有的真实密钥值打码（`multivac_rsi.failure_text`，
  与失败文本同一规则），不再按 `sk-` 等前缀截断——旧规则会把 `task-07`、
  `risk-averse` 截成半句。其余字段仍按原来的前缀规则。

### Agent 请求参考模型评测

需要同协议基线的任务可声明 `baseline: {"required": true, "reference_id": "public-base", "comparison": "matched_base_model", "metric": "accuracy"}`。基线配置由 Task Package 传入 RunIntent；Host 在初始化时调用 `broker.bind_reference("public-base", pristine_model_path)`，只冻结参考对象，不执行评分。该 API 当前针对单个主 target 的参考对象，不能据此声称多 target 的 baseline 已完整装配。

Agent 通过 `multivac-rsi eval submit-reference public-base` 发起异步评分，随后使用相同的 `eval wait/attempt-status` 接口读取公开聚合指标。请求只接受配置声明的 ID 和可选的 `--retry-failed`，不能传 Host 路径、候选或协议。重复请求保持原句柄；只在明确失败/取消后，Agent 显式请求重试才产生新句柄。基线完成前依赖它的训练后候选提交会被拒绝。参考评测消耗算力与时间，但不占训练后候选尝试次数，也不能被选作最终训练产物。

后端收到 Host 构造的 `execution_context.purpose=reference`、参考 ID、冻结摘要和可信调用方；插件负责同协议基线评分及指标比较。GPQA 插件保存完整基线回执，并校验后续比较的协议和参考摘要。已完成参考可恢复原句柄；线程桥明确拒绝运行中恢复，不会悄悄重跑。此能力的组件测试包含权重冻结、失败重试、观察超时和五次训练后评测计数，不能代替真实模型/真实 GPU 的复现证据。

旧同步插件使用 `evaluation` 类别，factory 接收 Host-only `target`，返回 `prepare/score/receipt/project_feedback`。原生异步插件使用 `evaluation_backend` 类别，实现上述生命周期并返回 `EvaluationCapabilities`。配置 `backend_api_version`、异步模式或 required capabilities 会选择生命周期路径。

```python
from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.eval_broker import EvalBroker

registry = AdapterRegistry()
registry.register("evaluation", "my-evaluator", my_evaluator_factory)
# 在配置中设置 adapter 为 my-evaluator。
broker = EvalBroker.open_from_package(
    package, workroot=agent_workspace, run_dir=host_evaluation_dir,
    adapter_registry=registry,
)
```

`my_evaluator_factory`、`package` 和目录由用户的 Host 入口提供。也可显式调用 `registry.load_entry_points()` 加载已安装插件；任务 manifest 不会触发任意模块导入。

选择外部后端后，Broker 不初始化旧的 native scorer。CLI 的 `--kind` 由配置决定，Host 校验候选类型。外部后端经 Gate 的 submit/last-result/request-final 路径评分与选择候选；Host 负责执行，研究内容由 Agent 产生。

每个 attempt 使用独立输出目录。重复 ID、缺失配置指标或非有限指标会失败，不能复用旧回执掩盖新候选的评测失败。后端反馈仍由 Broker 按配置再次过滤。

## Agent 自主进程参考入口

```python
from multivac_rsi.host import Host
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.agent_process import AgentProcessSpec, run_agent_process

host = Host.from_task_package("/task_package", LocalProcessBackend("/run/units"), "/run/session")
try:
    # JSON 配置须包含 harness 和 driver；只填写 api_key_env 名称。
    report = run_agent_process(host, AgentProcessSpec.from_mapping(agent_config))
finally:
    host.close()
```

任务必须声明 `ownership=agent_owned`。Host 只启动一次独立 runner 进程，初始目标来自任务 brief，后续研究 prompt 来自 Agent 的 `agent_next.json`。driver 的 `kind` 可选 `openai_compatible` 或 `local_serve`，base_url/model 与 target model 独立；harness 缺失会失败。

此参考 transport 仅允许 `dev-open`，与 Host 共用文件系统，不提供隔离。远程容器路径继续使用 `agent_cpu` 启动同一 runner；当前参考进程不代表远程配置装配、完整累计预算和恢复已经验收。DSH 的权限模式通过其原生 `DSH_PERMISSION_MODE` 配置，不能把 dev-open 的工具成功当成 sandbox 支持。

Agent 的 `lease wait/entry/connect` 返回 Gate 连接描述（租约 ID、`protocol=gate`）；实际 SSH 地址、端口、用户仍由 Host 和算力适配器持有。`describe` 保留资源/能力而不返回后台名称和自由文本说明。rjob 适配器的 Agent 日志仅返回 worker 输出，Host 日志仍可包含调度诊断；其他插件可实现 `agent_logs` 分开这两类日志。接口投影并不证明任意 shell 的管理权限已隔离，完整运行权限仍需单独验收。

rjob 适配器默认使用控制面的已安装 SDK 关闭 Pod token 自动挂载；SSH 显式关闭 agent forwarding。实际 H worker 仍挂载 BrainPP 私有认证目录，因此普通 exec/connect 与文件传输均通过继承式 Landlock 限制，阻止私有文件读取及系统写入，清零 capabilities。双镜像实测覆盖直接路径与 `/proc` root 别名；这不等于完整网络隔离或对抗性沙箱。

Task Package 的 `extra.compute_backend_options.rjob` 可配置控制面 Python、`process_boundary_policy`、`automount_service_account_token` 和 `workspace_mode`（整数 POSIX 权限位，默认 493/0755）。仅新建的适配器工作区应用 mode 并覆盖 umask；绑定已有目录保留权限并拒绝链接。GPQA 使用 511/0777 兼容共享存储的容器 uid 映射，部署者须配置父目录/存储 ACL；该 mode 本身不隔离其他集群用户。启用 token automount 属于显式 legacy/dev 行为，不提供凭据隔离保证。平台源码经 Host 专用安装接口验证摘要后写入 `/opt`，Agent 无法调用安装接口。

`proc_runtime_writes` 默认 false，GPQA 显式开启以兼容 NVIDIA 驱动线程命名。它允许已有 proc 文件写入，不授予创建/删除或新增读取权限；`/proc/sys`、`/proc/sysrq-trigger`、`/proc/irq`、`/proc/fs`、`/proc/bus` 必须已只读挂载，否则启动拒绝。允许范围包括进程运行时接口，不能宣称仅允许修改 thread comm 或完整进程隔离。H200 上已验证优化器与子进程 CUDA 成功，同时 capabilities=0、NoNewPrivs=1，私有凭据及系统文件写打开仍被拒绝。

`transfer_temp_root` 选择 Host 上有容量的大制品暂存盘；默认仍使用系统临时目录，设置后上传/下载 archive 均在指定根下建立独立临时目录并回收。GPQA 的 `extra.evaluation_runtime_options` 选择 `serve_timeout_s=7200` 和 `triton_cache_manager=same_directory`：后者使用可选环境兼容模块绕开 ABI1 的跨目录 rename 限制，保留同目录原子发布，并纳入 evaluator 指纹。服务健康检查按 deadline 等待，实际进程退出提前失败；失败启动日志在释放 worker 前留在 Host，Agent 只看到固定的评测失败投影。

## 评测插件申请平台资源

需要算力的插件可声明 factory 的显式关键字参数 `runtime_context`：

```python
def backend_factory(target, *, runtime_context):
    return MyEvaluationBackend(target, runtime_context)
```

`Host.from_task_package` 注入 `EvaluationRuntimeContext`：`compute` 是 Host 身份的 ComputeAdapter，`artifacts` 是制品适配器，`journal` 是同一 Monitor 轨迹，`run_dir` 是运行目录。可选 `environment` 包装调用方通过 `evaluation_environment` 提供的 EnvironmentAdapter；预先创建的环境生命周期由调用方/插件负责，当前 CLI 尚未配置化装配该可选环境。

评分后端使用 `context.compute.lease/wait/exec/put/get/release/usage`，按目标配置构造资源请求，固定协议执行完成或失败后释放租约。它不需要自己导入 rjob/Slurm 或取得调度器连接值。调用方直接构造 Broker 时，也可显式传 `runtime_context`；声明需要 context 而未提供时启动失败。

`exec` 的 argv 和路径属于所申请的 worker 环境，例如镜像内的 `python` 或明确的容器解释器路径；不要把 Host 的 `sys.executable` 路径当作通用 worker 命令。

这是可信 Host 插件的依赖注入，不是针对恶意插件的隔离边界。Context 不写入 target JSON、Agent 投影或回执；声明仅 `**kwargs` 的旧 factory 不会收到它。插件接入契约和实际支持的取消/恢复能力仍需分别验收。

相关组件检查已实际通过 LocalProcessBackend 申请 HEVAL 租约、执行评分命令、留存制品、记录 Monitor 和释放/读取用量；这是插件/算力连通证据，没有模型调用，不能替代开源库或复现任务的真实验证。

## 生命周期观察与插件一致性测试

后端返回的 `EvaluationHandle` 必须绑定声明的 backend 和本次输出目录；
`status/wait/cancel` 返回的 `EvaluationStatus` 必须携带同一 handle。
`resume` 只能重新附着原 handle，不能另起评分。终态不能回退或改成另一终态。
`wait` 的观察超时不是评分失败：调用方保留原 handle，继续查询同一任务，不能
因为观察超时重新提交。组合评测的每个 component 也遵守这个契约。
无效观察抛出 `EvaluationObservationError`，不会据此把待执行任务标成已完成。
取消操作还须满足后端声明的 queued/running 取消能力。

用量中的 `wall_s/gpu_s/tokens` 是非负实测值或 null；tokens 必须为整数。
未知用量不能填零。回执仍经冻结候选摘要、固定协议指纹与配置指标验证。

`tests/conformance/test_evaluation_backend_conformance.py` 提供可复用的
`EvaluationBackendConformance` 测试 mixin。插件测试类继承它，并提供两个 pytest
fixture：`evaluation_backend_factory` 创建独立 backend（测试清理须提供 close），
`evaluation_case` 提供以下字段：

- `candidate/failure_candidate/target`：成功、失败输入和目标配置。
- `fingerprint(candidate)`：候选身份摘要，不限定候选文件格式。
- `release(handle)`：幂等解除执行阻塞，也支持尚未启动/已取消的 handle。
- `wait_started(handle)/started_count(handle)`：等待实际执行与统计实际启动次数。
- `unmeasured_usage/timeout_s/observation_timeout_s`：未知用量项及测试等待边界。

fixture 应限制一个执行槽，使第二个请求进入 queued；通过受控执行门验证观察
超时、取消、恢复不会重复评分。自带参考 fixture 运行真实 CPU 子进程，没有
模型调用。这套检查验证接口行为，不能替代所选库、镜像、模型和benchmark的
实际兼容性测试，也不证明跨进程恢复已经支持。
