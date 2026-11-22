# 配置训练库适配

状态：公共TrainingAdapter/TrainingPlan、注册装配及TrainService.run_plan已实现。
LlamaFactory首批SFT/DPO全参recipe可编译为同一计划。CPU协议检查使用显式
fixture命令/metadata，不代表实际LlamaFactory、MiniCPM或GPU已验收。

## 适用范围：长度过滤与 recipe 字段拒绝只在 trl 适配器上

两件事常被当成平台属性，实测**都是 `trl` 适配器的属性**（2026-11-20 核，`src/multivac_rsi/trainers/`）：

| 适配器 | 超长样本丢弃并计数 | 拒绝会改变样本长度的 recipe 字段 |
|---|---|---|
| `trl` | 有 | 有 |
| `llamafactory` | 无 | 无 |
| `ms_swift` | 无 | 无 |
| `pinned_program` | 无 | 无 |
| `python_method` | 无 | 无 |

机制上的分工要说清楚，否则容易误读成"平台做了一半"：`TrainingPlan.length_filter`
这个字段、它的校验、以及启动前的下界检查 `check_training_sequence_length` 都在平台侧
（`multivac_rsi/training.py`），而**把它填进计划的只有 `trl`**（`trainers/trl.py:493`）。另外四个
适配器构造计划时不带这个字段，于是 `TrainService._length_filter_note` 对它们返回
`None`——**不是丢了零条，是从未度量**。

收据这一层**分得清**这两者，而且是故意分清的：从未度量是 `data_length_filter`
**字段缺席**，丢了零条是 `{kept: N, dropped: 0}`，两者不同形，并有一条提交了的对照测试
钉着（`tests/test_training_agent_entry.py::test_a_job_whose_plan_declares_no_filter_reports_no_count`，
注释写明"absent is not measured 0"）。

**但缺席的原因不在收据里**：读到没有 `data_length_filter` 的人，无法区分"这个适配器
根本不度量"和"这份计划恰好没声明过滤器"，除非他另外知道跑的是哪个适配器。这同样是
范围声明：若 `trl` 是往后唯一用于权重运行的适配器，这件事写在这里让人读到即可，不必
在收据里补。

所以："超长样本丢弃并计数、不截断"这条规矩，以及拒绝 `assistant_only_loss` /
`packing` / `chat_template_path` / `skip_prepare_dataset` / `eos_token` 这类会改变一条样本
渲染长度的字段，**走另外四个适配器的训练运行都不受其保护**。它们的同类开关没有任何
东西在看。

这是一条**范围声明**，不是待办：是否补齐取决于 `trl` 之外的适配器要不要用于权重运行。
要在别的适配器上起权重运行的人，这段是该先读到的东西。

## 公共接口

`TrainingCapabilities`声明算法与生命周期能力；`TrainingAdapter`提供
`capabilities/prepare/train`。用户可通过AdapterRegistry的training类别注册自己的
factory，选择已安装entry point时仍需显式加载。公共服务不包含训练库命令或任务
名称。计划中冻结模型/数据/recipe等ArtifactRef、命令、环境、依赖、TRAIN资源、
元数据以及平台执行器摘要；计划sha256绑定完整执行请求。

`TrainService.run_plan`复用现有ComputeClient、Gateway、预算和ArtifactStore。
输入在申请前解析校验，worker在训练前后验证输入摘要，按配置解释器检查库版本，
运行一个命令并收集非空输出目录；返回TrainResult、候选来源和租约用量。框架
插件再验证自己的输出结构。观察超时/暂时观察失败等待同一资源至配置期限，
不自动申请替代资源。成功或失败均执行释放；释放失败不返回成功结果。

库适配器接口仍是同步调用；公共TrainingAction已在其外提供Agent异步提交、
状态查询和观察等待，并接入统一启动配置。已接入终态和显式tracked恢复，不宣称
五项任务已迁移到新接口。fixed_recipe模式明确拒绝任意run_plan，
其现有固定命令入口保留；后续须根据任务允许的修改范围绑定插件入口，不能
靠调用新接口绕过已有模式约束。这不是旧Host循环或旧实验格式兼容。

## LlamaFactory配置与调用

下面是Host端Python装配示例；环境、版本及数据准备需填真实值。框架依赖可在
启动前由 `multivac-rsi-images resolve/prepare` 按配置装入固定镜像并生成回执，
见[镜像准备记录](FRAMEWORK_IMAGE_PREPARATION.md)；训练Adapter本身不修改镜像。

```python
from multivac_rsi.training_runtime import training_adapter_from_config

adapter = training_adapter_from_config({
    "adapter": "llamafactory",
    "version": "<实际安装的固定版本>",
    "lease": {
        "image": "registry.example/llamafactory@sha256:<真实镜像摘要>",
        "timeout_s": 7200, "gpu": 1, "cpu": 8, "mem_gb": 128, "disk_gb": 40
    },
    "python": "python3",
    "required_algorithms": ["sft", "dpo"]
})
plan = adapter.prepare(
    model=model_ref, data=dataset_ref,
    recipe={"stage": "sft", "finetuning_type": "full", "dataset": "train",
            "learning_rate": 1e-5, "max_steps": 10},
    artifacts=host.artifacts,
)
result = adapter.train(plan, service=host.agent_context().train,
                       artifacts=host.artifacts)
```

model_ref与dataset_ref是已授权、冻结的目录ArtifactRef；Agent不接收Host路径。
模型目录包含初始模型，数据目录按LlamaFactory格式提供dataset_info.json和
对应数据文件。recipe的dataset必须在冻结数据注册表中存在。具体SFT/DPO列
结构和MiniCPM兼容性仍需由选定库/模型版本实测，不由这份示例认证。

默认库命令是配置解释器的`-m llamafactory.cli train <recipe.json>`，与已检查的
官方CLI/JSON参数入口一致。库命令、版本和数据格式属于插件；镜像提供库依赖，
平台不把LlamaFactory安装进Kernel。依赖probe使用配置解释器与训练环境，训练
前后核验版本。角色固定为TRAIN，env经过Gateway校验，不能绕过策略注入变量。

model_name_or_path、dataset_dir、output_dir、do_train、overwrite_output_dir由
插件绑定，prepare拒绝用户recipe覆盖，train再次检查，不能手工改计划绕过。
其他科学参数仍传给库校验，后续Agent入口需按启动配置进一步限制可修改字段。
现在公共TrainingRecipePolicy可冻结base_recipe和mutable_fields。Host使用
prepare_training_request编译Agent提交的JSON pointer改动，不接收任意整份recipe
替换。字段权限按路径段比较，允许配置一个子树或某个叶字段；父字段替换不能
绕过叶字段权限，混合父/子替换请求会拒绝。缺省mutable_fields为空，即不可改。
计划记录policy摘要、改动及原始模型/数据摘要。示例：

```python
from multivac_rsi.training import TrainingRecipePolicy, prepare_training_request

policy = TrainingRecipePolicy(
    {"stage": "sft", "dataset": "train", "finetuning_type": "full", "learning_rate": 1e-5},
    ("/learning_rate",),
)
plan = prepare_training_request(
    adapter, policy=policy, changes={"/learning_rate": 2e-5},
    model=model_ref, data=dataset_ref, artifacts=host.artifacts,
)
```

字段名来自用户配置，不是Kernel的训练参数白名单。Host端编译现经配置绑定到
Agent入口；模型来源和数据读取目录也由启动配置限定。完整后端隔离、制品发布
与评测衔接仍未落实，不据此宣称端到端授权已经完成。同步training注册装配拒绝声明异步或运行恢复的插件，避免把尚未
实现的生命周期能力传给调用方。

当前只声明sft/dpo与finetuning_type=full；LoRA导出未实现，不能把adapter权重
当作完整模型。输出至少须有config.json和非空model*.safetensors或
pytorch_model*.bin；这只是结构检查，不替代推理加载验证。

## ms-swift配置与调用

`ms_swift` 和 `llamafactory` 是同一个契约下的两个 trainer，因为 ms-swift 收同一种输入：
`swift sft <config.json>` 是它自己的入口——`swift.cli.main` 读第一个以 `.json` 结尾的位置参数，
把每个 key 展开成 `--key value` 再分发——所以 recipe 是适配器写出并绑定的一份 JSON 文档，
不是每次请求拼出来的参数向量。

```python
adapter = training_adapter_from_config({
    "adapter": "ms_swift", "version": "<实际固定版本>",
    "lease": {"image": "<固定训练镜像>", "timeout_s": 7200,
              "gpu": 1, "cpu": 4, "mem_gb": 100, "disk_gb": 200},
    "python": "python3",
    "required_algorithms": ["sft"]
})
plan = adapter.prepare(model=model_ref, data=dataset_ref, recipe={
    "model_type": "qwen3", "template": "qwen3",
    "tuner_type": "lora", "tuner_backend": "peft", "lora_rank": 8,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "max_steps": 6, "torch_dtype": "bfloat16", "report_to": "none"
}, artifacts=host.artifacts)
```

适配器绑定 `model`、`dataset`、`output_dir`、`add_version` 四个字段；recipe 自己设其中任何一个
都会被拒。另外三件事是 ms-swift 自己的，写在这里而不是留到 GPU 上去发现：

- **数据是一个文件，不是目录。** ms-swift 也收目录，但走那条路它把目录交给
  `datasets.load_dataset`，并且会把目录里的 `dataset_infos.json` 改名——那是在改一份已经验过
  摘要的输入，执行器跑完之后的再次校验就会失败。单个 JSON Lines 文件也是库锁量过的那条路。
  它被绑定到 `/job/training/inputs/dataset.jsonl`，后缀是有用的：ms-swift 按后缀决定怎么读
  一个本地数据集。
- **哪种行能用是 ms-swift 自己的判定，不是猜的。** `AutoPreprocessor` 见到
  `conversation`/`conversations`/`messages` 用 MessagesPreprocessor，见到 `instruction` 和
  `input` 都有用 AlpacaPreprocessor，否则用 ResponsePreprocessor（要一个 query 列加一个
  response 列）。三种都不满足的第一条记录在申请资源之前就被拒，错误信息把这三种形状列出来。
- **`add_version` 被钉成 false。** 保持默认时 ms-swift 会在 `output_dir` 后面追加一个
  `v<n>-<时间戳>` 目录，于是 checkpoint 落在一个由时钟决定的路径上；钉死之后它是
  `<output>/checkpoint-<step>`。`validate_result` 读回那里，要求什么跟着 `tuner_type`：
  `full` 要一个模型，其余 tuner 要一个 PEFT adapter。

`swift rlhf` 是另一条路线，这个适配器不走，所以 algorithms 只声明 `sft`。4.6.0 的两处 API 变化
记在库锁证据里：没有 `swift.llm`（`sft_main`/`SftArguments` 从顶层 `swift` 导出），以及没有
`train_type`（选 tuner 的字段是 `tuner_type`）。它跑到哪一步、还差什么，见
[库支持矩阵](LIBRARY_SUPPORT.md)里它自己那一行。

## 与其余模块的关系

训练执行通过Agent身份的ComputeClient发起，因此沿用资源/预算/角色边界；
服务不调用rjob、不产生下一轮研究决策。候选记录模型来源、训练计划摘要、算法
和父候选，可交给后续推理/评测。Driver始终独立于训练目标。

接下来仍需：训练状态恢复、安全制品发布及评测提交、远端工作区与隔离验收、
vLLM加载验证，以及三库真实组合和
五项固定评测协议验证。本地fixture结果不能替代这些验收。

## 统一启动配置与Agent CLI

正式multivac-rsi-run配置现可包含training字段。下面是片段，占位符需要替换实际模型
目录、ArtifactStore摘要、版本和镜像；不会在启动时自行训练。

```json
{
  "training": {
    "adapter_config": {
      "adapter": "llamafactory",
      "version": "<实际固定版本>",
      "python": "python3",
      "lease": {"image": "<固定镜像>", "timeout_s": 7200, "gpu": 1, "cpu": 8, "mem_gb": 128}
    },
    "model": {"path": "assets/model", "sha256": "<ArtifactStore目录摘要>"},
    "recipe": {"stage": "sft", "dataset": "train", "finetuning_type": "full", "learning_rate": 1e-5},
    "mutable_fields": ["/learning_rate"],
    "data_roots": ["data"],
    "allow_model_evolution": false,
    "max_parallel": 1,
    "max_data_bytes": 268435456,
    "max_request_bytes": 65536
  }
}
```

model和可选assets各包含path/sha256，path相对启动配置目录解析；摘要采用
ArtifactStore的身份格式，不与evaluation的payload_digest目录算法混用。
资源角色固定为TRAIN。assets提供固定额外输入，不允许覆盖model/data/recipe。
自定义训练factory来自明确选择的training entry point；内置使用相同注册契约。

绑定发生在Agent开始前、评测提交工作区确定后；默认任务用Host工作区，worker
任务用其实际提交工作区。当前只通过本地入口检查，远端worker路径尚未实测。
模型与固定资产在启动时冻结并核验，数据请求文件和数据目录在提交时冻结。
大小限制现在由ArtifactStore在复制时累计执行，共享文件树的内容字节预算；
超限中止且回收临时快照，源文件变大也不能使本次复制写入超过预算。
这不是文件数量、目录元数据或磁盘块的操作系统配额。POSIX使用descriptor
锚定的无链接遍历；Windows便携路径保留链接检查，但不宣称对恶意路径替换已有
同等的descriptor隔离保证。

Agent写一个提交工作区相对路径的JSON文件，例如request.json：

```json
{"data_path":"data/round1","changes":{"/learning_rate":0.00002}}
```

再由Agent执行：

```bash
multivac-rsi train describe
multivac-rsi train submit --path request.json --request-id trial-001
multivac-rsi train status trial-001
multivac-rsi train wait trial-001 --timeout 30
```

request_id必填。同一ID及同一冻结输入复用原任务；变更数据或recipe后必须用
新ID。submit只接受路径/身份，JSON只接受data_path、changes和可选base_job_id；
不能传任意执行计划、镜像、资源、命令或Host模型路径。数据路径必须在data_roots
中，禁止绝对路径、越界或链接。底层文件隔离仍依赖通过验收的后端，LocalProcess
不是对抗性沙箱。

**held-out指纹检查**（`multivac_rsi.heldout_guard`）：评测插件冻结划分时若把held-out实例的
指纹写入 `control/heldout_fingerprints.json`（Host私有，Agent挂载不到），每次
train.submit在申请训练租约之前检查数据快照：实例id等精确字符串、定义实例的数值组
（逐个落在容差内的连续数字，格式改写也能识别）、held-out文件的字节摘要、以及图像
base64中段探针（转录里内联的图像）。命中即拒绝提交，拒绝信息只说哪个数据文件、哪类
命中，不带held-out的值；Host日志 `training_data_refused` 记录实例与划分。
train.describe 的 `held_out_check` 说明该检查是否生效。没有指纹记录的运行行为不变。

wait的超时仅结束本次观察，不取消或重提；可再次观察原job_id。Host不自动改数据
或再训练。allow_model_evolution=true时，Agent可选择当前运行内已完成训练的
base_job_id作为模型来源，候选记录父版本；默认禁止。这个选择不更改Driver。

状态返回候选ArtifactRef及已知用量，未知为null；失败诊断留在Host，公开响应
不带任意stderr。Monitor记录Agent提交和任务结束、计划与输入身份、资源用量。
当前权重没有自动发布到Agent文件系统，也没有代Agent提交评测。Agent可显式
选择已完成的训练任务发起评测，走下面的制品提交通路。启动配置若要求训练
恢复，入口明确拒绝，不默默重跑。

## Agent选择训练产物发起评测

```bash
multivac-rsi train evaluate trial-001 --attempt-id eval-001 \
  --rationale "选择本轮训练产物验证数据改动" --changed-surface training_data
multivac-rsi eval wait eval-001 --timeout 30
multivac-rsi eval last-result
# 后续修改与再训练仍由Agent决定；最终选择也必须显式请求。
multivac-rsi eval request-final --attempt-id eval-001
```

training配置绑定原有Broker，不另建评分器或改变协议。evaluator必须配置为
async，candidate_kind必须属于训练插件声明的产物表示；LlamaFactory初版
声明weights/final_model。目标不兼容时describe显示handoff未启用，evaluate拒绝。

请求只接受job_id、attempt_id、rationale和changed_surface。job必须在本次
训练服务中完成，产物由服务查找和核验；不能指定Host路径、原始ArtifactRef、
其他运行的任务或未经完成的候选。attempt_id必填，同一身份不能换任务或元数据；
已取得回执的重复请求观察同一attempt，没有隐式再次评分。提交仍在处理时，
响应submission_pending；提交未返回确认时，不自动重提，调用方先观察原attempt。

Broker的submit_artifact是可信服务端接口，接收CandidateArtifactBinding，
包含带摘要的制品、来源和已由服务解析的Host源路径；网络Gate不接受该对象。
它会复核源身份，在Broker自己的制品存储中重新冻结并复核，随后走共同的
kind、停止预算、Monitor元数据/反作弊、回执验证、反馈和最终选择机制。
MethodSubmission无需伪造Agent工作区路径，来源记录在候选provenance中。
训练与Broker可使用不同存储，不假设ArtifactRef.id在其他存储中可直接解析。

输入身份检查以及私有冻结目录复制不证明实际后端隔离；最终模型加载、真实
Agent根据反馈迭代、容器/远端环境、训练恢复与五项协议仍需分别验收。

## 请求级训练回执

训练与推理复用ReceiptCapture，在Compute释放边界收集本次请求的实际回执。
不再按plan摘要缓存并查询失败回执；相同计划的不同请求也有独立用量与租约
证据，执行前失败不会继承另一请求的用量。Gateway继续承担记账，投影不扣费。

Agent状态包含usage和resource_receipts。没有已返回回执时为null和空列表，不
推断零消耗；未知测量保留null。多租约时长累加、峰值取最大，缺失值使对应
汇总未知。Monitor逐条记录training_resource_released，并记录终态汇总用量。
成功、候选或失败终态与回执在同一锁内发布，不先报告完成再补账。

插件输出校验抛错仍保留释放回执，失败不返回候选或私有异常文本。此机制只
完善资源证据，不提供恢复、自动重跑或新的研究决策。Agent仍显式决定下一轮。

训练请求在执行前保留不可覆盖的私有manifest，包含完整计划、请求、父候选、
输入引用及启动授权摘要；Agent只看到manifest_sha256。max_manifest_bytes
可配置，默认4194304，超限不创建执行。新读取器核验所有输入及授权；正式
已有封存终态的作业可正式恢复；运行中恢复需显式tracked模式和支持原资源接回的后端。见[研究作业恢复契约](RESEARCH_OPERATION_RECOVERY.md)。

## 将资源入口限定为授权服务

仅配置training.recipe/mutable_fields并不能阻止Agent另行申请TRAIN执行任意
命令。需要强制通过受控接口的任务，应在TaskSpec.extra中配置：

```json
{
  "service_only_roles": ["train", "infer"],
  "service_scopes": {
    "train": {"roles": ["train"]},
    "infer": {"roles": ["infer"]}
  }
}
```

可复用片段见examples/config_fragments/research_service_routes.json。配置在启动
前进入TaskSpec及RunAuthority；不是运行中开关。原始AgentGate lease.request或
ComputeClient.request会在Backend provision前拒绝这些角色；授权训练/推理服务
仍以Agent requester请求资源，继续受原角色权限、配方权限、预算和资源上限约束。
describe.request_routes显示direct与可用service名称，不暴露访问凭据。Host仍能
按明确的Host权限执行监督和固定协议；该配置不会让Host决定研究迭代。

自定义服务可以按service_scopes声明自己的角色；service_only_roles只能选择
已经Agent-requestable、且至少有一个服务覆盖的角色。不配置时保留直接申请
能力，适用于授权Agent研究任意代码的任务。API入口约束不能替代物理隔离，
也不能防止Agent使用另外获授权的算力角色，任务需要同时约束其余资源权限。
GPQA已迁移并开启该限制。尚使用直接lease命令的任务须先迁移其Agent操作说明
与执行接口，避免宣称受控实际无法启动。

TrainingCapabilities.input_contract由Adapter声明数据格式和受管字段，并经
train describe投影给Agent；公共TrainingAction不判断库名。TaskSetup可声明
required_research_services并验证配置关系，缺失服务在Backend构造前拒绝。

终态另封存在terminal.json，并以terminal_sha256关联state及Monitor。
max_terminal_bytes默认8388608，可配置。可信Host可显式restore_terminal=True
并提供原Ledger，恢复typed plan、候选、父版本和原回执；核验全部作业后安装
注册表，重复请求不重训，不再记账。证据不完整显示unresolved或拒绝恢复。
正式native resume与评测handoff已联合装配，真实环境和模型仍未验收。

配置factory恢复时使用启动时的冻结模型/asset引用，原路径缺失不会重新导入。
训练到评测提交现用公共EvaluationHandoffs，提交前保留意图，确认后封存ack；
恢复核对Broker原attempt与候选来源，确认丢失时观察原评分，不再次提交。
未确认的原ID保持unresolved，Broker身份冲突拒绝。正式native入口在后端构造
前核验研究证据，worker就绪后再次核验。不能确认原评测时拒绝启动，不重发。

运行中提交调用本身抛错时，该attempt_id同样保持unresolved——这是为了不让不确定
变成重复派发。解开它的动作是**观察**：`eval.attempt_status`（或不带id的
`eval.status`）会对未确认条目做与恢复路径同一套带身份校验的对账，并在响应里给
出`handoff_reconciled`：
`acknowledged`表示Broker确实收了这次提交，ack按Broker所说封存，此后再提交只回
报它、不再派发；`absent`表示Broker在这个身份下什么都没有，响应给出
`submission_absent`与`next_step`，并**只允许同一binding再提交一次**——那不是重复
派发，因为已经positively观察到上一次没有落地。这一次用完即止：再失败就重新
latch，要再观察一次才会再放开。拒绝文案点名`eval.attempt_status`，因为只被告知
"observe"的Agent无法知道哪个观察才算数：v02lora-chain-20261116e里gen0的Agent
就是在这里反复撞了约240步，整代没有产出候选。恢复路径仍比它严格：
retained条目Broker没有时保持unresolved、不放开重投，因为
validate_retained_sources已经先拒绝过那种情形。

可信评测插件可调用TrainingAction.authorize_artifact(provenance, frozen_path,
require_gpu=...)，核对公共训练注册表中的完整候选、计划、摘要与终态证据。
GPU要求还核对已释放的TRAIN资源回执。provenance来自Broker的可信artifact
handoff execution_context.artifact_source；Agent直接提交的同名metadata不投影
为执行权威。不能靠候选目录内自写的trainer_meta或device=cuda声明证明训练来源。
