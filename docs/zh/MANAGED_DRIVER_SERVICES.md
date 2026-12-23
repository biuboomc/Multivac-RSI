# 托管模型服务

托管模型服务本质上是一种**库注册（library registration）**：将一个推理服务库注册为向当前运行的 Driver 提供 OpenAI 兼容端点。它并非独立于设备、库与算法之外的第四类注册机制，而是直接复用现有的 `multivac_rsi.driver_services` entry-point 组。

用一句话概括该契约：输入**权重位置** + **锁定镜像** + **资源声明**，输出一个 **OpenAI 兼容端点**。它通过设备层的租约机制获取算力，受运行预算与 Host 进程身份守卫（process-identity guard）约束，并按生存时间（TTL）回收。它**不执行训练、不执行评测、也不筛选候选**，且不能返回研究提示词，亦不能修改所选模型、生成额度、超时时间、任务策略或迭代停止条件。

`driver_service` 是可选配置，且独立于任务设置（task setup）与 Compute 后端的选择。

## 契约及其实现

`multivac_rsi.driver_services.contract.ManagedModelService` 定义了核心契约。无论底层由哪个服务库提供推理，所有共性逻辑均由该契约统一持有：DEPLOY 租约申请、权重传输、平台运行时暂存（staging）、地址观测、就绪等待、进程身份绑定、请求边界探针（request-bound probe）、固定单 token 结算以及经审查的回执（reviewed receipt）。契约本身不包含任何特定推理服务库的名称。

| 插件 | 库 | 模块 |
| --- | --- | --- |
| `managed-vllm` | vllm-project/vllm | `multivac_rsi.driver_services.vllm` |
| `managed-sglang` | sgl-project/sglang | `multivac_rsi.driver_services.sglang` |

具体实现只需提供真正属于该服务库自身的部分：

* `server_argv(...)` — 启动其 OpenAI 兼容服务端的命令行参数。
* `endpoint_serves(models, driver)` — 如何通过其模型列表确认服务端确实采用了给定的上下文长度。OpenAI 的 `/v1/models` 标准响应中并没有上下文字段，因此契约选择向实现询问而非自行解析：vLLM 与 SGLang 均通过 `max_model_len` 回答，但这只是这两个库的自身特性，而非通用保证。
* `bound_probe_source()` — 在部署环境内部运行、用于证明**该**服务端严格执行提示词与补全长度边界约束的探针脚本。
* `receipt_schema_version` 与 `evidence_kind`。
* 完整显式声明的构造函数关键字参数。实现严禁接收 `**kwargs`：运行配置层会将配置项与构造函数签名直接绑定校验，若用 `**kwargs` 吞掉未知参数，就会失去“配置中只能填写该服务真实支持的参数”这一校验保障。

因此，注册第三个推理服务库只需在 `pyproject.toml` 中增加一行指向对应子类的声明，无需修改任何平台代码。`tests/test_model_service_contract.py` 严格守护这一职责边界：它会检查契约自身的源码与签名中是否混入了具体库名，使用一个非内置的第三方模拟实现完整驱动契约主体流程，并强制要求任何平台模块不得导入或指名 `managed-sglang`。

## 四项禁令

契约规定托管服务不训练、不评测、不筛选候选，且不能反向输出研究策略。其中三项通过不授予句柄（withholding the handle）强制执行，一项在返回结果上强制执行，另有两项残余边界未在运行时封死。区分每项禁令的执行位置至关重要，因为 `host_compute()` 在设计文档中明确为**无门控（ungated）**客户端：设备层更下方没有任何检查会阻止托管服务申请 TRAIN 租约，因此安全保障必须建立在句柄分发处。

**不训练、不评测、不筛选候选** — 由契约接口形态强制保障。具体实现所能贡献的代码仅限 `server_argv`、`endpoint_serves` 与 `bound_probe_source`，而这三者均拿不到 Host、Compute 客户端或预算句柄：它们的输入仅为 driver 规格、两个路径、环境变量字典和模型列表，返回值则分别为字符串列表、布尔值和文件路径。Host 唯一调用的入口方法是 `prepare`，而 `prepare` 属于基类契约本身。`tests/test_model_service_contract.py` 精确锁定了这三个方法的签名，要求任何已注册实现均不得覆写 `prepare` 或 `served_model`，并针对一个“一旦触碰训练、评测或候选筛选句柄即抛出异常”的测试 Host 完整驱动契约主体运行。该测试已经过反向注入验证：当在契约中注入一行尝试访问 `bind_training_action` 的代码时，测试会如期失败并指出被触碰的句柄名称——一个永远不会失败的守卫证明不了任何事。

**不干预研究策略** — 在返回结果上强制保障。`multivac_rsi.managed_driver.prepare_managed_driver` 要求 `prepare` 精确返回 `base_url`、`service_binding` 与 `bounds_options`，且仅采纳其中的端点地址：所选模型、生成额度、超时设置、harness 以及任务策略全部沿用服务启动前已有的规格配置。`tests/test_managed_driver.py` 对此进行验证，其中包含对试图返回提示词的恶意服务的拦截测试。

端点所服务的代数（generation）是**上报核对的，而非自行选择的**。`served_model()` 负责报告端点背后的实际权重路径，而平台代码（而非服务自身）中的 `self_iteration.attach_driver` 会对绑定进行校验：除非该路径确实是当前运行事先声明的那一代权重，否则拒绝绑定。

有两项残余风险在此如实陈述，而非宣称已彻底封闭：

* **`close(host)` 可以被覆写**，因为接口文档将其定义为实现释放自身非 Compute 资源的钩子。覆写方法会接收到 `host` 对象，因此具体实现有可能在其中触及研究面接口。目前随附的两个内置实现均未覆写该方法，但尚无机制检查第三个外部实现不会覆写它。
* **运行时没有任何机制强制要求已注册的 `driver_service` 必须是 `ManagedModelService` 的子类。** `run_config._load_configured_factory` 会加载 entry point 指向的任何对象，而 `prepare_managed_driver` 仅按鸭子类型（duck-typing）调用 `prepare` 和 `close`；因此插件引用可以在该组中放入任意代码，从而绕过上述前三项禁令。目前已注册的两个名称均为契约子类这一事实由测试保障，而非启动路径强制。若在启动路径中收紧并拒绝非契约子类的 `prepare`，则会使上文针对不可信插件的返回结构校验（纵深防御）失去用武之地，因此此处保持原状并记录在案。

这四项禁令分别由何种机制强制执行、以及为确立这些结论所做的实测细节，均记录于 `docs/development_records/2026-11-04-r8-managed-service-audit.md`。

## 配置

```json
{
  "driver_service": {
    "plugin": "managed-vllm",
    "options": {
      "image": "REGISTRY/IMAGE@sha256:DIGEST",
      "model_source": "/trusted/model",
      "runtime_source_root": "/trusted/platform-source",
      "context": 262144,
      "output_allowance": 128000,
      "ttl_s": 21600,
      "ready_timeout_s": 7200,
      "gpu": 1,
      "cpu": 8,
      "mem_gb": 128,
      "identity_profile": "lifecycle",
      "environment": {},
      "max_concurrent_requests": 1,
      "server_args": ["--max-num-seqs", "1"]
    }
  }
}
```

契约通用选项包括：`image`、`model_source`、`runtime_source_root`、`context`、`output_allowance`、`ttl_s`、`ready_timeout_s`、`gpu`、`cpu`、`mem_gb`、`python`、`port`、`identity_profile`、`environment`、`max_concurrent_requests`。其中 `gpu` 默认为 1，也是唯一允许设为 0 的资源项——在纯 CPU 上运行的推理服务库无需申请加速器。

### 分层栈共用单个服务

`shared_with_lower_layers` 与 `plugin` 和 `options` 并列，而非位于 `options` 内部：它规定的是当前运行**下层**的子运行如何使用服务，这是该服务在分层编排上的属性，而非任何推理服务库会读取的选项。默认值为 `false`，与引入该键之前所有配置的行为完全一致；不共享服务的配置块根本不会携带该键——因此，运行写入 `control/run_config.json` 以及恢复运行（resume）时拿来比对保留运行状态的 `to_dict()` 输出，对这些配置而言保持完全不变。

开启该开关后，平台在启动每一个下层运行时会将下层配置中的 `driver_service` 块移除——逐跳（one hop at a time）传递，使三层栈中间那一层只需传递上层交给它的内容，而无需重复声明一份并非由自己编写的服务配置——最终所有下层运行均由当前运行所持有的同一个服务统一提供推理。

哪些分层栈允许共享服务由 `RunConfig.served_models` 决定，这是一个可在任意深度对运行自身配置求值的函数：持有者（holder）与其下所有运行求得的集合并集必须只包含唯一一个元素。每个元素由决定**实际服务内容**的四个选项组成（`SERVED_MODEL_OPTIONS`：`model_source`、`adapter_source`、`adapter_serving`、`base_revision`），并严格按照契约自身的解析规则读取——空适配器即无适配器，`adapter_serving` 默认为 `native`，权重目录按路径规范化处理（因此末尾带不带斜杠代表同一份权重）。上下层两端均通过同一个加载器读取，因此 `{self_base}` 与 `{self_adapter}` 均已绑定到各运行实际要服务的那一代；不会出现拿展开后的配置去与原始未展开配置比对的情况。下层运行原有配置块中的推理服务库名称**故意不纳入比对**：那个下层服务根本不会被启动，真正到达下层 Agent 的是通过 `agent.driver.api_protocol` 暴露的持有者端点，而协议本身是参与校验的。

将自身训练出的模型晋升为下一代服务权重的运行——即迭代主体为 driver 权重且跨越多于一代的 `self_iteration`——会携带一个任何其他配置都无法与之相等的元素，因此它既不能借用其他运行的服务，也不能把服务共享给其他运行：从第二代起，它服务的就是自己刚刚训练出的新权重。反之，晋升主体为 *harness* 的自迭代链不会改变所服务的模型权重，因而可以像普通运行一样共享服务。

当共享校验被拒绝时，错误消息只会列出存在差异的选项名称，绝不输出具体选项值：因为该消息会进入启动摘要与保留证据，而具体值包含权重的绝对路径与修订版本。启动回执会逐个运行记录：它是否自己持有一个服务、是否由上层为它代持服务、以及它的下一层运行采取何种方式；层号体现在回执存放的位置本身，回执内容不再重复记载。

#### 被服务运行获得什么、不获得什么

在切分下层运行预算的同一层覆盖补丁（overlay，`multivac_rsi.child_runs`）中，平台会移除下层运行的 `driver_service` 块并注入一个 `served_driver` 块，从而保证启动前检查的配置与实际启动的配置完全一致。该块携带上下层比对所用的四个选项、端点地址、持有者对其服务实际承载模型的读取结果（`served_model()`），以及持有该服务的运行标识。其中任何字段都不会写成 `null`，因为 overlay 采用合并补丁（merge patch）语义，`null` 会把目标位置原有的键直接删除。

被服务运行获得的是一个**端点，而非租约**。`register_driver_service` 要求在运行**自身**的网关中存在一个归该 Host 所有的部署租约，而实际租约位于持有者的网关中——下层运行是拥有独立网关的独立控制器进程——因此下层不会对同一租约做二次绑定，不设服务守卫，也不运行进程身份探针。作为替代，被服务运行执行以下操作：

* 保留其自身带预算计量的传输层（budgeted transport），从而针对父运行为它切分出的预算独立计量自身请求，并复用持有者的端点与边界回执（同一模型意味着相同的 token 成本）；
* 在其 Agent 启动前对端点的健康检查路径拨测一次，若部署早已消失则立即终止启动，避免在已计费会话的第一轮对话时才失败；
* 绝不释放该租约：`InheritedService.close` 仅记录 `served_driver_release_declined` 并直接返回。

由于租约不属于被服务运行自身，“该服务确实承载了**当前**运行所需权重”的证明来自持有者通过其编写的 overlay 传递下来的读取结果——而使用该结果进行校验的比对逻辑保持不变。`self_iteration.attach_driver` 会拒绝权重目录或适配器目录不属于当前代数的服务，因此共享的基础模型服务绝不可能冒充下层运行正在训练的权重。`check_driver` 则只要求存在一个合法持有者：要么是当前运行自有的服务，要么是上层明确为它声明共享的服务。

#### 生命周期

持有者最后释放其服务。运行在清理（teardown）时，会先关闭持有其子运行服务的评测组件，由该服务停止所有子运行，并等待已经进入收尾定稿（finalization）阶段的子运行自然结束；无论是操作员正常结束（finish）还是主动停止（stop），两条结束路径都经过这一流程。但执行顺序本身不等于不变量，因此释放逻辑还会做主动检查：若仍有消费者挂着尚未结束的被服务子运行，同一次释放调用会将其关闭，并将这些子运行 ID 记录为 `shared_service_served_runs_still_running`。无论如何加速卡最终都会被释放——消除无人使用却空占部署的资源浪费，正是本功能存在的意义。

清理流程不会向已处于自身定稿阶段（finalization）的被服务子运行发送中断信号——在此时打断会丢弃该运行已经计费产出的工作成果——因此释放操作会等待该子运行完成。由此可见，共享加速卡会一直持有到**最后一个被服务运行彻底结束**，而非持有者自身的尝试结束为止；而这段尾期往往正是留出集评测（held-out evaluation）阶段，即整个运行中最可能停止发出推理请求的时段。任何测量共享加速卡上最长无请求空闲间隔的人，都必须测量到租约真正释放那一刻，而不能只测到持有者的最后一次尝试。

如果持有者进程意外退出，它所服务的所有子运行也会随之终止：每个子运行原本就会监听父进程并在失去父进程时停止，而在共享服务场景下，这一机制直接决定了子运行是干净地停止，还是对着一个已死端点徒劳发问。

被服务运行还可以主动询问端点自称正在服务什么模型。存活性拨测会读取端点的模型列表，一旦发现共享邀约（offer）中指名的模型不在列表中——即自邀约生成后该端点已被指向了其他模型，这是单靠转发静态读取结果唯一无法反映的一种过期状态——便会直接拒绝启动。只有明确的模型不匹配才会触发拒绝：无法解析的列表响应不算意见冲突，因此这不会产生对特定推理引擎列表格式的新依赖。该检查不涉及本地权重目录。

**共享单个服务与原地热重载（in-place reload）目前互斥。** 共享邀约携带的是持有者在某一时刻的读取快照，而原地热重载后的服务承载的已是另一份模型。两条拒绝规则守住了这条红线：其一，当存活服务实际承载的内容已不再与邀约一致时，新发起的子运行启动会被直接指名拒绝，而不会拿到一份过期的邀约；因此运行中途若发生重载，必须重新生成邀约并重新通过比对，服务才能再次向下传递。其二，已经在接受服务的下层运行根本无法感知热重载的发生，因此任何重载操作在执行前都必须先询问该服务当前是否正为其他运行代持：`refuse_reload_while_serving` 就是这道检查，且测试守卫强制要求：未来任何落入 `multivac_rsi.driver_services` 的重载实现一旦漏调该函数即直接失败。目前还没有托管服务实现热重载，这里预先确立了未来实现时必须遵守的契约。

`max_concurrent_requests` 控制该服务同时响应的请求数量，默认值为 1。**该数值由当前运行指向该服务的所有调用方共同分享**：当前运行的 Agent、共享该服务的下层运行的 Agent（验收矩阵第 5 行与第 6 行即由单个 27B 服务同时支撑上下两层），以及在当前运行自有 Driver 上执行 harness 评测的每一个受评会话。它不是每个调用方各自独享的配额。调高该值必须与受评会话的截止时间（`evaluation.options.session.session_timeout_s` 与 `split_session_timeout_s`）统筹权衡：并发请求数增加会提升总吞吐量，但也会拉长单个请求的响应耗时，因此单独调高并发上限可能会把原本能按时完成的会话推过未同步放宽的超时线。此外，在它背后还有两道不会被它自动抬高的底层限制：第一道来自推理服务库自身（vLLM 为 `--max-num-seqs`，SGLang 为 `--max-running-requests`：如果服务端启动时只允许 1 条运行序列，那么无论此处设得多高，实际执行依然是串行的）；第二道来自 token 预算账本，字节内容完全相同的请求会在它们共享的账本 `ref` 上串行化，同样不受此并发数影响。在这两道限制中，只有第一道需要核查随附的现有配置文件，而目前没有任何正式运行配置会踩中它：在携带 `driver_service` 块的 17 个配置示例中，16 个使用 `managed-vllm` 且均未锁定 `--max-num-seqs`；唯一锁定了运行序列上限的是一个 SGLang **配置片段（configuration fragment）**，而非完整运行配置。因此在这些正式配置上直接调高该键即可生效，无需修改第二个文件——但上文给出的 JSON 示例确实锁死了 `--max-num-seqs`，如果是从上文示例复制出去的配置，不论怎么改 `max_concurrent_requests` 都会保持串行。在断定“调高并发上限没起作用”之前，请先检查你自己的 `server_args`。

`request_queue_wait_s` 定义了请求在被拒绝前最多可排队等待并发槽位的秒数，默认值为 600 s。处于排队等待中的请求尚未发送任何数据，也未预留任何预算：排队发生在 token 预留与上游调用之前，因此排队只消耗时间，不消耗 token。一旦超过等待上限，服务返回 `429 driver_service_busy` 并附带 `Retry-After` 响应头——此处刻意不使用 `409`，因为服务本身运转正常，同一请求稍后重试大概率能够得到响应。

**达到上限时返回的 429 并不保证请求一定会被重试。** 请求是否会重发完全取决于客户端自身的重试策略，而不同客户端的策略并不相同：内置 driver 最多重试 4 次并设有延迟上限，一旦 `Retry-After` 超过该上限便直接放弃；而 harness 客户端则有自己独立的可重试状态码列表与尝试次数。在共享文件桥（shared-file bridge）上甚至根本不存在 `Retry-After`——该信封只携带状态码与错误码，没有 HTTP 响应头——因此那里的重试间隔完全由消费方自行决定。请将此类拒绝视为一次**未能获得服务**的请求，合理规划 `max_concurrent_requests` 使触达排队上限成为小概率事件，而不要指望靠重试来兜底修复。

一次推理服务实际运行所依据的四项限流与重试参数——`max_concurrent_requests`、`request_queue_wait_s`，以及客户端的 `retry_attempts` 与 `retry_max_delay_s`——会以 `service_limits` 字段写入服务回执，因此事后核查一次已完成运行的实际配置时，无需靠“当时应该是默认值且没人覆盖它”去反推。`python` 指定的是镜像内部供平台运行**自身**探针（进程身份观测器与边界探针）所使用的解释器路径；具体服务实现既可以用它来启动推理服务端，也可以不用。

`server_args` 与 `tool_parser` 是 **vLLM 专属选项**，而非通用契约选项。两个内置实现都提供了 `server_args`，因为这两个推理库都支持传入自由格式的服务端启动标志，但各自都会拒绝自己保留的受控标志集——即那些会篡改契约已锁定参数的拼写形式。对于 vLLM，禁止传入的标志包括 `--model`、`--served-model-name`、`--max-model-len`、`--port`、`--host`，以及在选定 `tool_parser` 后的三个工具解析器标志；对于 SGLang，禁止传入的标志包括 `--model-path`、`--served-model-name`、`--context-length`、`--port`、`--host`，外加 `--allow-auto-truncate`（其默认值 `False` 正是使超长上下文请求触发硬性拒绝而非静默截断的关键）、`--api-key`（Driver 采用无凭据设计）以及 `--tokenizer-path`。

当需要服务那些工具调用格式不被 vLLM 原生支持的模型时，可在 `managed-vllm` 上设置 `tool_parser`（例如 `"minicpm5"`）；对应的解析器插件会随平台运行时一并暂存投递。

Agent Driver 必须选择 `local_serve`、所服务的模型名称、Chat Completions 以及 `max_tokens`。配置中的初始端点仅作占位符，启动时由插件替换为实际端点；最终生效的端点与证据会被冻结记录在 `control/managed_driver.json` 中。

`prepare(host, driver)` 精确返回 `base_url`、`service_binding`、`bounds_options`。服务绑定必须归属于当前 Host，并包含存活的进程观测器。常规的预算代理（budgeted proxy）依然是强制必经路径。`close(host)` 用于释放插件自有的非 Compute 资源。Host 清理流程（包括启动失败时的回滚清理）会先排空已授权的评测器，再关闭其托管的 Compute 租约。

## 边界校验插件

请在 `agent.driver_transport.bounds_plugin` 中选择 `vllm-reviewed-context`。目前它依然是唯一已注册的名称，背后的取舍值得明确说明——因为核心问题在于：一个看似绑定了特定实现的边界校验插件，是否应该放在通用插件组里？

事实上它从未绑定特定实现。该插件所检查的内容从头到尾都不是 vLLM 私有的：它读取的是“经审查的单序列 OpenAI 兼容聊天端点”的回执，并放行该回执所覆盖的聊天 API 子集。真正不恰当的只是当初暗示了特定库归属的插件名与模块路径。因此，实际实现代码已迁移至中立模块 `multivac_rsi.driver_services.reviewed_bounds`（其文档字符串与报错信息均准确描述其通用职责），而 `multivac_rsi.driver_services.vllm_bounds` 仅作为 entry point 所指向的兼容导入路径保留。

注册名称本身则保持未动。我们曾尝试并排注册一个中立同义名 `reviewed-context-bound`，随后又将其移除：因为 `tests/test_plugin_selection.py` 会拒绝任何没有任何出厂配置实际选用的注册名称，为一个已被广泛选用的插件增加同义别名恰好会触发该规则；而直接彻底改名又会破坏所有选用旧名称的既有配置。最终方案是：单一边界逻辑、单一注册名称、中立实现模块，并用本段说明代替冗余的第二个 entry point。

该插件同时接受两种回执 schema。`multivac_rsi.vllm_context_bound.v1` 是 `managed-vllm` 一直以来写入且仍在继续写入的格式：回执属于操作员可能已经审查并归档留存的证据，因此其字节内容保持原样不动。`multivac_rsi.reviewed_context_bound.v1` 则是契约拆分后新增实现所采用的中立 schema 名称，也是 `managed-sglang` 写入的格式。因此，`managed-sglang` 的运行依然选择 `vllm-reviewed-context`，并由该插件校验一份 schema 中完全不涉及 vLLM 的回执；不一致仅存在于插件名称字面上，而保留旧名正是上一段所阐明的权衡结果。

## 预算与进程身份

任务预算必须在训练/评测 GPU 租约之外，显式容纳常驻 Driver 所占用的 GPU。上文配置示例使用 1 张 GPU 以及可配置的 CPU 与内存；不会在账外额外创建任何未计入预算的 Host 或外部作业。其固定的单 token 推理探针同样走预算预留/结算流程，计入基础设施开销，不算作 Agent 的研究迭代。反向拒绝测试不会生成任何补全 token。

Linux 进程观测器默认采用更严格的 `executable`（可执行文件）配置集。在部署隔离环境禁止访问 `/proc/PID/exe` 的场景下，请显式选择 `lifecycle`：该配置集观测的是 PID、启动时间、boot ID 与命令行身份，而非端点鉴权或原地二进制文件篡改。物理隔离限制与缓存环境变量属于部署层配置，位于 Kernel 职责之外。

托管服务的原生续跑（native continuation）目前会在资源分配前直接拒绝。未来的恢复适配器必须提供全新审查过的进程身份与边界回执，严禁复用已停止端点遗留的旧回执。

## 各实现的验证进展

`managed-vllm` 是目前拥有完整真实运行证据的实现。其启动与绑定测试全部通过；运行时 `0178367` 与独立插件均已安装并通过已提交源码字节一致性校验。契约拆分未改变其任何行为：构造函数接收相同的关键字参数，启动参数按相同顺序拼装，回执也保留了其一贯写入的 schema。

`managed-sglang` **尚未在本集群上实际启动过**。但它是一个完整真实的实现，而非空壳占位符：它所依赖的每一个命令行标志与响应字段，均直接核对自本项目锁定的 SGLang 0.5.6 版本源码——包括 `sglang.launch_server` 模块、五个 CLI 标志、携带 `max_model_len` 的 `/v1/models` 模型卡、`/tokenize` 的 `{model, prompt}` 请求与 `{tokens, count, max_model_len}` 响应，以及受 `allow_auto_truncate` 控制并由 OpenAI 服务基类转换为 HTTP 400 的 `ValueError`。SGLang 0.5.6 本身已在本集群产出过真实结果（单张 H200 上运行 14B Qwen3 检查点达到 453.9 output tokens/s，且本项目的 SGLang 批量推理适配器已通过真实平台路径完成端到端运行），但那两次运行使用的都是进程内 `Engine`，而非此处的 HTTP 服务端入口。

在它与真实运行之间横亘着两道门禁：第一，目前还没有包含 SGLang 的摘要锁定镜像（digest-pinned image），因此没有任何配置能为 `image` 填写真实有效的摘要值；第二，其 HTTP 服务端、就绪模型列表以及超长上下文拒绝行为尚未在本集群实测观测。参见 `docs/LIBRARY_SUPPORT.md` 与 `docs/development_records/2026-11-04-model-service-contract.md`。

这两道门禁均于 2026-11-04 重新实测核查，而非直接沿用旧结论。第一道门禁依然存在：`examples/framework_images/` 下有六个带摘要的 `prebuilt` 镜像描述符——browsergym、deepspeed、ollama、tgi、three_frameworks 与 vllm；`examples/framework_images/resolve_sglang.json` 只是一个产出锁文件与 wheelhouse 的解析描述符（resolve descriptor），并非已推送镜像；而 `docs/evidence/2026-10-31-framework-images-pushed.json` 中的三个 `infer` 镜像分别是 llama_cpp、mlx_lm 与 ollama。它们均不包含 SGLang，因此 `image` 目前仍无诚实可用的摘要值，`managed-sglang` 无法启动。跨过这道门禁需要构建并推送镜像，而非修改此处代码。

本次重新核实的是该注册项自身赖以成立的全部事实，且直接读取自 `adapter-venvs/sglang` 中锁定的 0.5.6 实体环境，而非转引历史文档记录：`launch_server.py` 确实存在；实现所指名的全部八个标志（`--model-path`、`--context-length`、`--served-model-name`、`--port`、`--host`、`--allow-auto-truncate`、`--api-key`、`--tokenizer-path`）均逐一出现在 `srt/server_args.py` 中；`allow_auto_truncate` 依然是 `bool = False`；`TokenizeRequest` 依然只携带 `prompt: Union[str, List[str]]` 而无 `messages` 字段；超长上下文分支在 `srt/managers/tokenizer_manager.py` 中依然受 `allow_auto_truncate` 门控，且 `srt/entrypoints/openai/serving_base.py` 依然返回 `status_code=400`。`managed-sglang` 可成功解析到 `multivac_rsi.driver_services.sglang:ManagedSglangService`、成功构造实例并生成其 argv——以上均为实测执行，而非仅靠阅读代码。

在重读 `srt/entrypoints/http_server.py` 时还发现了一处早期记录未曾提及的细节：`/v1/models` 有可能输出 `max_model_len=None` 的模型卡。但这种情况仅发生在已加载的 LoRA 适配器上——此类卡片的 `id` 字段填写的是适配器自身的名称，而 `endpoint_serves` 会严格按 `id == driver.model` 进行匹配，因此就绪检查实际读取的是携带 `model_config.context_len` 的基础模型卡片。这里不存在缺陷，但保证其安全的真正原因是 `id` 精确匹配，而非假设每张卡片的该字段都有值。

尝试以低成本顺手跨过第二道门禁的努力再次失败，且失败原因与上次不同。在控制节点上使用该虚拟环境自带的解释器（`adapter-venvs/sglang/bin/python`）导入 SGLang 会报错 `No module named 'sglang'`，尽管 `lib/python3.12/site-packages/sglang` 及其 `0.5.6.dist-info` 都完好在位：该解释器在当前宿主机上找不到它自己的 `site-packages`。而早期记录中的失败则是从另一个入口触发的 `ModuleNotFoundError: No module named 'pybase64'`。无论哪种情况，都无法把生成的 argv 直接交给 SGLang 自身的 `prepare_server_args` 去实际解析，因此这些命令行标志目前依然是通过核对锁定版本源码来验证的，而非通过其解析器实跑验证。

`examples/config_fragments/driver_service_managed_sglang.json` 是随附的选用该服务的配置片段。其中的配置项均为真实有效参数：上下文长度、生成额度、资源声明以及两个 SGLang 服务端标志全部对应锁定版本的真实标志。其 `image` 字段显式填为 `REPLACE_WITH_SGLANG_IMAGE_DIGEST` 占位符，因为上文第一道门禁意味着目前没有任何真实摘要可以填入。操作员可根据已提交的 SGLang 锁文件构建出镜像后，再将真实摘要填入该处。

在有新的真实 Agent 完整周期（episode）补齐训练、全量评测、续跑与最终候选选定证据之前，该接口仍处于验证阶段。仅凭服务启动或脚本化诊断不足以宣布复现闭环。
