# 可配置Target批量推理

状态：InferenceAdapter/InferenceCapabilities、注册装配和vLLM文本batch插件初版
已实现，复用InferService，已接正式配置和Agent推理CLI。当前验证仅为CPU协议
fixture；2026-10-12独立三库smoke已在H200上用真实vLLM加载LlamaFactory训练后
的小模型权重并生成输出。平台配置入口、serve部署和五任务验收仍未完成。

## 接口与分工

公共接口是capabilities/run/project_outputs/project_artifact，按inference类别注册factory。能力声明输入类型、
异步和serving支持；当前batch装配拒绝未实现的异步/serving声明。用户插件不必
修改Kernel，库命令与原生输出规则放在inferencers插件中。

InferService统一申请INFER角色、传输候选与输入、执行runner、收集制品、释放
和资源回执。资源观察失败继续等待原租约至配置期限；不因此创建第二个任务。
env仍经过Gateway，不能替换策略注入变量。库依赖由所选镜像提供；启动前的
`multivac-rsi-images resolve/prepare`可按配置构建或验证镜像，推理Adapter不会在
运行中安装vLLM或改变Driver绑定。这个batch接口与ModelServingAdapter的长生命周期
deploy/health/infer/handover/stop是不同能力，后者仍需配置化接入和实际验证。

## vLLM配置示例

下面需要替换真实版本、镜像和已授权制品，没有默认MiniCPM模型或集群路径。

```python
from multivac_rsi.inference_runtime import inference_adapter_from_config

adapter = inference_adapter_from_config({
    "adapter": "vllm_batch", "version": "<实际固定版本>",
    "lease": {"image": "<固定推理镜像>", "timeout_s": 7200,
              "gpu": 1, "cpu": 8, "mem_gb": 128, "disk_gb": 40},
    "python": "python3",
    "engine_args": {"dtype": "auto", "max_model_len": 8192},
    "sampling": {"temperature": 0, "max_tokens": 512, "n": 1},
    "required_input_types": ["text"]
})
result = adapter.run(candidate, items_ref,
                     service=host.agent_context().infer, artifacts=host.artifacts)
```

candidate为WEIGHTS且只有一个完整模型目录ArtifactRef。items_ref为冻结JSON文件：

```json
{"items":[{"id":"example-1","prompt":"完整提示词"}]}
```

ID必须唯一，输入只有id/prompt文本。默认不套chat template、不改写提示词，
提示词语义由研究者或固定benchmark插件决定。配置`"chat": {"template_kwargs": {...}}`
时，每条prompt作为一条user消息，由checkpoint自带的chat template渲染（如
`enable_thinking: false`）；`chat`计入protocol_sha256，describe的input_contract写明
所用格式和固定采样。engine_args不能重绑model/tokenizer，
它们取自提交checkpoint。其余引擎/采样参数由固定库版本验证，未知参数失败而非
默默忽略。多模态、token输入和serve当前未声明支持。

lease只接受image、timeout_s、gpu/gpu_mem_gb、cpu、mem_gb和disk_gb，role固定
为INFER；服务沿用候选标签，并在执行timeout外保留120秒资源收集余量。配置
解释器负责runner和库，配置版本/依赖在同一环境中核验，不取Host解释器路径。

## SGLang 与 LMDeploy 配置

`sglang`、`lmdeploy` 和 `vllm_batch` 是同一个契约下的三个 inferencer：配置字段、items 格式、
predictions.json 的身份校验和 protocol_sha256 的构成都一样，只有三处不同，而这三处都是库自己
决定的，不是选择。

```python
adapter = inference_adapter_from_config({
    "adapter": "sglang", "version": "<实际固定版本>",
    "lease": {"image": "<固定推理镜像>", "timeout_s": 3600,
              "gpu": 1, "cpu": 4, "mem_gb": 100, "disk_gb": 50},
    "python": "python3",
    "engine_args": {"dtype": "bfloat16", "tp_size": 1, "mem_fraction_static": 0.7},
    "sampling": {"temperature": 0, "max_new_tokens": 48, "n": 1},
    "chat": {"template_kwargs": {"enable_thinking": False}},
    "required_input_types": ["text"]
})
```

`lmdeploy` 多一个 `backend`（默认 `turbomind`，另一个是 `pytorch`）；它的 `engine_args` 是对应
EngineConfig 的字段（`tp`、`cache_max_entry_count`、`dtype`…），`sampling` 是 `GenerationConfig`
的字段（`do_sample`、`max_new_tokens`、`temperature`…）。

三处不同：

- **引擎是进程内的 Engine/pipeline，不是它们各自的 HTTP server。** 一次 batch 请求没有 serving
  部署可寻址，而 SGLang 的 `Engine` 和 LMDeploy 的 `pipeline` 就是 server 包着的那一层。
- **prompt 对齐靠 token 数，不靠回显。** vLLM 的 worker 比对引擎回显的 prompt 原文；这两个库都不
  回显 prompt，所以 worker 用 checkpoint 自带的 tokenizer 自己编码，并要求引擎报回的 prompt token
  数等于它编出来的长度，不等就让这条请求失败。SGLang 直接收 `input_ids`；LMDeploy 不收 token，
  收的是渲染好的文本加 `do_preprocess=False`，于是这个长度检查同时也是
  “`do_preprocess=False` 真的没有再套一层模板”的证据。
- **`sampling.n` 由适配器实现，不交给库。** LMDeploy 的 `GenerationConfig.n` 自己写明只支持 1。
  worker 把每条 item 的输入在同一个 batch 里重复 n 次，再按位置分组还原，所以 n 在三个 inferencer
  里是同一个意思，也不依赖某个版本怎么拼 `n`。

`chat` 在三个 inferencer 里也是同一个意思：一条 user 消息，由 **checkpoint 自带的** chat template
渲染。LMDeploy 另有一套自己的模板机制（按模型路径匹配模板类，匹配不上要手工指定），适配器刻意
不用它——被评测的 checkpoint 才是“它该怎么被提示”的权威，按文件名猜出来的模板不是。

这两项各自跑到哪一步、以及还差什么，见[库支持矩阵](LIBRARY_SUPPORT.md)里它们自己那一行。

## 身份、结果和证据范围

worker评分前后校验模型与items的ArtifactStore摘要、依赖版本；runner摘要及
固定配置形成protocol_sha256（包括镜像声明和代码）。输出数量、原始prompt
顺序、ID、完成项数量、文本和token计数均检查。结果为predictions.json目录
制品，包含输入/模型/协议身份、逐条文本和已测token计数；资源用量由租约回执
返回。Target生成的token记录不作为Driver请求扣费，也不声称已有独立Target
token预算执行。未知资源用量保持null。

输出结构校验失败不返回有效结果；命令失败或输入变化不收集成功输出，资源均
释放。结构/身份通过不是模型数值或benchmark语义已验收；tokenizer、模型架构、
硬件/驱动、实际镜像内容和采样语义仍须验证。LocalProcessBackend没有隔离，
只用于真实CPU子进程协议检查，测试内的vLLM模块和版本元数据为显式fixture。

接下来需要真实vLLM加载、serving装配、恢复及统一
训练→推理→固定评测的模型证据。五项复现和多层RSI目标保持完整。

## Agent入口和启动配置

GPQA的`examples/config_fragments/inference_vllm_minicpm.json`是一份完整的推理配置示例
（MiniCPM基础模型、训练产出、框架镜像回执中的vLLM镜像），开放方式见
[RUN_ACCESS_POLICY.md](RUN_ACCESS_POLICY.md)。

正式运行配置的inference字段包含adapter_config、models、training_outputs、
input_roots以及max_items_bytes/max_request_bytes/max_result_bytes/max_parallel。
models为名称到固定path/sha256的映射，相对路径以配置文件目录解释；
training_outputs=true开放本次运行内已完成且制品可验证的训练输出，需要同时
配置training。Agent用initial等固定名称或training/<job_id>选择模型，不能提供
任意Host路径或原始ArtifactRef。Driver不会因此切换。

```json
{"model_id":"training/trial-001","items_path":"queries/items.json"}
```

上述请求文件由Agent放入工作区，使用以下命令：

```sh
multivac-rsi infer describe
multivac-rsi infer submit --path request.json --request-id query-001
multivac-rsi infer status query-001
multivac-rsi infer wait query-001 --timeout 30
```

提交冻结请求与输入内容，输入必须位于配置开放的根目录；复制时累计内容字节
受上限约束。固定ID绑定模型内容与输入语义，相同请求再次提交只观察原任务，
不同输入复用ID失败。观察超时不终止也不重发执行。Host侧Gate拒绝研究操作。
失败作业的命令stdout/stderr尾部总是写入Host私有的`private_failure.json`；配置
`failure_feedback: "stderr_tail"`时，Agent在失败结果的`failure_detail`中看到退出码和
脱敏后的stderr尾部（默认`code`只给失败码），与训练的同名选项一致。
输出包含规范化预测、制品引用和资源回执；命令、传输、校验或结果解析失败
仍返回本次请求已释放的回执和用量，不公开失败输出和私有异常文本。申请前
拒绝返回空回执、usage=null；释放失败未获得回执时不推断为零。Gateway继续
承担权威记账，展示层不再次扣费。

回执按请求隔离，不按模型/输入摘要共享缓存；同一请求内重复释放同一租约
不重复累计。多租约时长相加、峰值取最大；任一缺失测量使对应汇总值未知。
Monitor逐条记录资源释放事件及终态汇总，避免嵌套回执被转为截断文本；
Monitor省略未知字段，持久化任务状态和Agent结果保留null。

任务终态持久化供审计并支持正式native终态恢复；执行中作业仍拒绝恢复，
不会重新执行原命令。结果字节上限在插件投影后检查，尚不是
流式内存限制。关闭时等待当前请求排空；没有Host自动启动下一轮。

执行前保留不可覆盖的Host私有manifest，绑定冻结请求、输入、候选及启动
配置/授权摘要。Agent只看到manifest_sha256，不能提交自己的manifest。
max_manifest_bytes可配置，默认4194304；超限不创建执行。已有但未登记的
清单不能覆盖重跑。正式终态恢复见[研究作业恢复契约](RESEARCH_OPERATION_RECOVERY.md)。

成功/失败终态封存在terminal.json并以terminal_sha256关联state及Monitor。
max_terminal_bytes默认8388608，可配置；证据写入失败显示unresolved，不重发。
可信Host的restore_terminal=True要求原Ledger、所有作业已封存、配置及制品
一致；复用原请求身份和预测，project_artifact只解析保留制品，不执行推理。
正式native resume在新worker申请前预检查，worker就绪后重新核验并装配。

配置factory在首次启动保存固定模型目录和Candidate身份；恢复使用保留的
ArtifactRef与模型ID，不重新读取原模型路径。training/<job_id>仍从已恢复、
已完成的训练作业解析，不改变Driver或隐式选择最新模型。正式native启动
预检查已接入；执行中作业接回、受管Driver重建和真实库/模型验收仍待完成。
