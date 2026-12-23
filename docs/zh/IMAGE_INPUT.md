# 驱动模型的图像输入

Agent 工作区中的图像如何送达模型，以及如何计量计费。图像观测本身（数据源、通道、角色、可见性、封存机制与能力预检）归属[观测模块](OBSERVATION.md)（`src/multivac_rsi/observation/`）；本文讲述图像暂存就绪之后的后半程链路。

## 分层架构

| 层级 | 组件职责 | 所在位置 |
|---|---|---|
| platform | 驱动声明 `image_input: true`（关于所配置模型的客观事实） | `agent.driver`、`AgentDriverSpec.image_input`；以 `RSI_AGENT_IMAGE_INPUT=1` 导出给各 Harness |
| platform | 请求边界（request bound）在全部三种协议上放行内联图像，并按声明的单图开销计费 | `declared-api-limits` 的 `image_tokens_per_image` 选项 |
| plugin | 每个具备图像工具的引擎适配器均依据该声明（绝不依据模型名称）开启图像工具 | 适配器类上的 `image_file_tool`、`image_input_enabled()` |
| config | 预设片段同时配置上述两端 | `examples/config_fragments/agent_image_input_claude.json` |

若驱动声明了 `image_input`，而请求边界未声明 `image_tokens_per_image`，则在创建该边界时直接拒绝。

## 请求边界放行规则

仅放行内联 base64 编码的 PNG、JPEG 或 WebP 图像，单张图像解码后不超过 10 MiB，且图像自身的文件签名（魔数）必须与其声明的媒体类型一致。远程 URL 与提供商文件 ID 一律拒绝：否则提供商将自行拉取未经请求边界审查的内容。拒绝信息仅指明未通过的校验项，若媒体类型不在上述三种之内，还会列出请求所声称的类型（`media type image/gif is not png, jpeg or webp`）——绝不包含图像的任何内容。

WebP 自 2026-11-30 起纳入放行范围。DSH 的 `read_image` 会将读取到的所有图像重新编码为 WebP 发送（即使输入原本是 PNG），导致 pKa 冒烟测试 `pkasmoke07-20261129b` 在仅允许 PNG/JPEG 的规则下折损了全部 16 个评测会话，而 #8 所使用的托管 Driver 审查边界（`vllm-reviewed-context`）一直放行 WebP。单张图像的计费开销与格式无关，因此计量逻辑保持不变。

动态 WebP（带有动画标志位的 `VP8X`）会在同一签名校验下被拒绝：单张图像的计费上限仅覆盖单帧。

| 协议 | 放行结构 | 允许出现的位置 |
|---|---|---|
| chat completions | `{"type":"image_url","image_url":{"url":"data:image/png;base64,...","detail"?}}` | 任意消息（含 `tool` 消息） |
| Messages | `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."},"cache_control"?}` | `tool_result.content`；绝不允许出现在 `system` 中 |
| Responses | `{"type":"input_image","image_url":"data:image/png;base64,...","detail"?}` | `message.content`、`function_call_output.output`、`custom_tool_call_output.output` |

## 单图计费开销

    charged = len(request bytes) - sum(base64 characters of each image)
              + images_in_this_request * image_tokens_per_image
              + template_tokens + message_tokens * messages + output allowance

该计数按单次请求独立计算：仍留在对话历史中的图像会在每次携带它的请求中重新发送并再次计费。减去图像 base64 字符长度只会少减而不会多减（例如 `\/` 这类 JSON 转义会使载荷字节数长于原始字符串），因此剩余字节数依然是文本 token 数的严格上界。

若未配置 `image_tokens_per_image`，chat 协议下的图像沿用旧计费方式（按编码后的字节数计费：这是一个合法但宽松的上界，一张 180 KB 的图谱约计为 240k tokens），而 Messages 与 Responses 协议下的图像则被直接拒绝，从而保证现有配置的行为与此前完全一致。

### 为何声明的上限构成严格上界

模型提供商在对图像进行分词（tokenizing）前，会先将图像缩放到其最大输入分辨率以内，且计费绝不会超过该最大分辨率下公式给出的数值。因此，在最大分辨率处求值的公式可为任意尺寸的图像提供上界。由于不同模型的最大分辨率各不相同，该上限按驱动逐一声明。

| 模型家族 | 官方文档公式 | 最大规格 | 建议声明上限 |
|---|---|---|---|
| Claude 高分辨率档（Opus 4.7 及后续版本、Opus 5 / 5.5、Sonnet 5 / 5.5、Fable 5.x） | 缩放后 tokens ~ width x height / 750 | 长边 2576 px，~3.75 MP，每张图最多 4784 tokens | **5120**（3.75 MP / 750 = 5000，另留安全裕量） |
| Claude 早期模型（Opus 4.6、Sonnet 4.6 及更早版本） | 同上 | 长边 1568 px，~1.15 MP，~1600 tokens | 1600 或更高 |

2026-11-14 经由请求边界实测（站点网关 `{site:llm_gateway}`，一张真实 pKa 图谱，Messages 协议）：

| 图像 | 模型 | 提供商 `input_tokens`（图像 + ~30 文本） | 旧字节计费 | 新计费 |
|---|---|---|---|---|
| 3570x2370 PNG, 224 KB 请求 | claude-opus-5-5-official | 4803 | ~224 k | 6691（含 1024 模板、200 输出预留） |
| 1200x797 PNG, 75 KB 请求 | claude-haiku-5-5-official | 1291 | ~75 k | 6692 |

对于其他视觉模型家族（GPT、Gemini、Qwen-VL 等），应查阅提供商针对该模型在官方文档中给出的单图最大 token 数，并在其专属配置片段中声明，切勿直接复用 Claude 的数值。未在文档中明确单图最大值的模型不应声明 `image_input`。

## 引擎适配

| 引擎 | 图像工具 | 开启条件 | 协议 | 图像送达模型的方式 |
|---|---|---|---|---|
| claude-code | `Read` | 始终存在；请求边界放行 Messages 图像后即可送达模型 | Messages | `tool_result` 内的 `image` 块 |
| codex | `view_image` | 将 `view_image` 从 `[features]` 禁用列表中移除 | Responses | `function_call_output.output` 内的 `input_image` |
| opencode | `read` | 提供商模型配置 `modalities.input: ["text","image"]` | chat completions | 紧随其后的 `user` 消息中的 `image_url` 分片 |
| pi | `read` | `models.json` 中模型配置 `input: ["text","image"]`，且在 Pi 的 `settings.json` 中设置 `images.autoResize: false`（见下文） | chat completions | 紧随其后的 `user` 消息中的 `image_url` 分片 |
| dsh | `read_image` | 兼容提供商补丁为模型声明 `input: ["text","image"]`；凡声明了图像输入的驱动一律应用该补丁。设置 `RSI_DSH_FILE_TOOLS=shell` 时会被移除；在租约边界下仅 `shell_with_read` 可正常送达（见下文） | chat completions | 紧随其后的 `user` 消息中的 `image_url` 分片 |

2026-11-15 对所有引擎进行了端到端验证：使用挂载该请求边界（`image_tokens_per_image` 为 5120）的 Host 预算代理、一个在唯一声明通道中存放两张各带随机验证码的 640x200 PNG 图像的暂存区，以及点名调用对应引擎图像工具并要求读出两个验证码的提示词。代理观测到了上述图像块，请求边界放行了所有请求，模型准确读出了两个验证码：

| 引擎 | 模型 | 代理观测到的图像块数 | 是否读出验证码 |
|---|---|---|---|
| claude-code | claude-haiku-5-5-official | 单次请求内 2 个 | yes |
| codex | gpt-6.1-sol | 1，随后 2（历史） | yes |
| opencode | gpt-6.1-sol | 1，随后 2 | yes |
| pi | gpt-6.1-sol, gpt-5.4-mini-azure | 1，随后 2 | yes |
| dsh | gpt-6.1-sol | 1，随后 2 | yes |

此次验证沉淀出两项引擎专属修复：

- **pi** 使用 Photon（`@silvia-odwyer/photon-node`，一种在运行时从打包产物外部加载的 WASM 模块）对读取的每张图像进行缩放。仓库内置（vendored）的 Pi 0.85.1（在 runner 镜像中同样如此）仅携带 `@earendil-works` 模块，导致缩放返回空结果，`read` 会将每张图像替换为 `"Image omitted: could not be resized below the inline image size limit"`。适配器针对声明了图像输入的驱动关闭了 `images.autoResize`，使 Pi 原样发送图像文件；超过 10 MiB 的图像仍由请求边界拦截拒绝。若将来把 Photon 一并内置到镜像中，即可恢复 Pi 自身的降采样缩放。
- **dsh** 提供 `read_image` 工具（DSH SDK 0.1.5rc1）；除非提供商的模型元数据明确声明支持图像输入，否则它会以 `"model does not declare image input"` 拒绝执行，而这一声明只能通过兼容提供商补丁注入。

### 租约边界下的 DSH

rjob 租约边界（`multivac_rsi.compute.process_boundary`）运行在 Landlock ABI 1 之上，该内核接口会拒绝一切跨目录的硬链接或重命名操作（`EXDEV`）。而 DSH 0.1.5rc1 恰恰采用这种方式落盘发布：`write`/`edit` 从同级临时目录重命名写入，`read_image` 则先将图像暂存至 `DSH_HOME/attachments/v1/tmp/`，再硬链接到 `attachments/v1/objects/<aa>/<sha256>`。环境变量 `RSI_DSH_FILE_TOOLS` 用于选择文件工具组合模式：

| `RSI_DSH_FILE_TOOLS` | 模型获得的工具 | 在 ABI 1 边界内 | 无边界限制时 |
|---|---|---|---|
| `native`（默认） | read, read_image, write, edit | `read_image`：`"Unable to persist attachment"`；`write`：`EXDEV`。**图像无法送达模型** | 全部正常工作 |
| `shell` | 上述四个工具均无（禁用 `tool-fs`） | 可正常工作；因无图像工具，预检会拒绝为该角色绑定任何图像通道 | 同左 |
| `shell_with_read` | read, read_image；write/edit 从所有智能体的工具列表中移除并在调用时拒绝 | `read_image` 正常工作：`image_url` 分片成功送达模型；文件写入通过 bash 完成 | 同左 |

`shell_with_read` 保留了 `tool-fs`，并由一个轻量平台插件（`runner/dsh_file_tools.mjs`，以带校验和的运行时补丁形式加载）利用 DSH 自身的 `tools.restrict` 按智能体限制 `write`/`edit`，为其加上拒绝守卫（deny guard），同时将附件存储中的每个 `objects/<aa>` 分片替换为指向 `../tmp` 的符号链接，使附件存储的硬链接操作始终留在同一目录内。该插件不改变任何权限，也不改变任何工具的行为，但它依赖于已完成验证的 DSH 运行时（0.1.5rc1）的存储目录布局。在改动附件存储之前，它会先校验已安装的 `deepseek-harness-runtime-bin` 版本、确认存储确实将图像置于 `<root>/objects/<aa>/<sha256>`，并确认没有任何 `objects/<aa>` 已作为存有对象的实体目录或指向别处的链接存在（此前 `native` 发布失败遗留的空目录会被安全替换）。若任一校验未通过，插件不做任何改动，直接拒绝 `read_image` 并返回具体失败的校验项及排查脚本 `scripts/probe_dsh_read_image_boundary.py`；无论校验结果如何，写入工具始终保持受限状态。升级 DSH 时必须重新运行该探测脚本，并更新模块中的 `VERIFIED_RUNTIME`。

2026-11-17 在单个 rjob CPU 租约内实测（内核 5.15、Landlock ABI 1、`no-new-privs`），使用 agent-runner 镜像内的 DSH 与脚本化本地回环桩模型：

| 模式 | 请求中的工具数 | `read_image` 结果 | 下一次请求中的图像分片 | `write` |
|---|---|---|---|---|
| native | 23（含 read/read_image/write/edit） | `"Unable to persist attachment"` | no | EXDEV |
| shell | 19（不含上述四个工具） | unknown tool | no | unknown tool |
| shell_with_read | 21（含 read 与 read_image，无 write/edit） | image envelope | `user` 消息中携带 `data:image/png;base64,...` | denied: use bash |

同一租约环境还直接验证了底层内核行为：同目录内的硬链接成功，跨目录的硬链接以 `EXDEV` 失败，而经由符号链接目录指向同一底层目录的硬链接成功。

**与常驻工具策略的协同。** 配置态 Agent 同时启用了 `RSI_DSH_ESCALATION_FIELDS=disabled`，其对应策略（`runner/dsh_tool_capabilities.mjs`）会在智能体自身作用域内重新注册所有带有提权字段的工具（`bash`、`write`、`edit`）。在 DSH 中，作用域级注册会穿透任何 `tools.restrict` 掩码保持可见，因此在 `aisle-pka-smoke-20261117c` 运行中，Agent 仍收到了包含 `write` 与 `edit` 在内的 23 个工具，仅靠拒绝守卫拦截了其发起的一次 `write` 调用。如今常驻补丁会感知文件工具模式所扣留的工具列表（`shell_with_read` 下为 `withheld: ["edit", "write"]`）且绝不重新注册它们，无论两个插件按何种顺序加载均成立；若实施限制后仍有写入工具可见，文件工具策略还会发出告警。在租约外使用 DSH 0.1.5rc1 与模拟 Agent 探测（`--escalation-fields disabled`）实测：修复前可见 23 个工具，修复后为 21 个，每轮 `read_image` 与 `bash` 均正常工作。

**附件存储主目录。** DSH 首次存入图像时会将附件存储主目录权限设为 `0700`，而默认情况下该主目录就是 `DSH_HOME`（即 Harness 配置目录 profile）。在租约环境中，该配置目录由宿主机创建、归属宿主机 uid，而进程边界以不带任何 capability 的 root 身份运行 Agent。首次真实运行（`aisle-pka-smoke-20261117b`）正是因此丢失了会话：第一次 `read_image` 将配置目录权限改成了 `0700`，导致随后的会话追加写入因 `EACCES` 失败，原生轨迹也无法导出。为此，`shell_with_read` 将 `attachment-local` 指向由会话自身进程创建的 `<profile>/multivac-rsi-attachments`；且当存储主目录归属其他 uid 时，策略模块会直接拒绝 `read_image`（不做任何修改）。`native` 模式仍将存储放在配置目录内，因此在进程边界下以 `native` 模式接收图像的会话仍会以同样方式损坏配置目录权限。

2026-11-17 在单个 rjob CPU 租约内实测（内核 5.15、Landlock ABI 1、`no-new-privs`、无有效 capability、uid 0），作用于宿主机创建的配置目录（宿主机 uid，权限 `0777`）：运行一个包含三轮对话的 `shell_with_read` 会话，每轮先对 PNG 调用 `read_image` 再调用 `bash`，随后执行平台原生轨迹导出（`probe_dsh_read_image_boundary.py --agent-like --before <ref>`）：

| 存储主目录 | 第 1 轮 | 第 2–3 轮 | 运行后配置目录权限 | 原生轨迹导出 |
|---|---|---|---|---|
| 配置目录本身（修复前） | 打开 `session.v3.jsonl.zstd` 时报 `EACCES` | 失败（配置目录不可读） | 0700 | PermissionError |
| `<profile>/multivac-rsi-attachments` | 正常，已发送图像分片 | 正常；分别携带 5 个和 8 个图像分片（含历史） | 0777，保持不变 | 正常，导出 2 个文件 |

### chat-completions 引擎在站点网关上可用的模型

在 `{site:llm_gateway}` 上，带 `-official` 与 `-awsb` 后缀的 Claude 通道会拒绝任何包含 `system` 消息的 chat-completions 请求（即使是不含图像、不含工具的单行纯文本请求也会返回 `400 invalid_request_format`），这属于网关侧限制而非适配器的消息结构问题。不带后缀的 Claude 通道（`claude-sonnet-5-5`、`claude-opus-4-6`、`claude-haiku-4-5`）虽然接受 `system` 消息，却拒绝 `tool` 角色（`"Message role 'tool' is not supported by this model"`），因此任何需要调用工具的引擎也无法在其上运行。故而在该网关上，pi、opencode 与 dsh 必须选用非 Claude 系列的视觉模型；claude-code 使用 Messages 协议，不受此影响。

这是特定网关的客观属性，因此平台内核并不硬编码该规则：站点只需在站点配置（site profile）中将其一次性声明为 `driver_models`（参见[观测模块：能力预检](OBSERVATION.md)），此后若在不受支持的模型上启动 pi、opencode 或 dsh，便会在 `--check-only` 阶段被直接拒绝，而不会等到首条请求发出时才报错失败。

Azure 托管的对话模型（`*-azure`）在开启每个流式响应时，都会先发送一个 `id` 为 `""` 的内容过滤分块（content-filter chunk）；如今流式计量逻辑会精准跳过这一分块（无 choices、无 usage、存在 `prompt_filter_results`），而不再拒绝整个响应。

### 提供商实报图像开销实测（2026-11-15）

携带单张图像时的输入 token 数减去同一请求不带图像时的输入 token 数：

| 模型 | 协议 | 640x200 PNG | 3570x2370 PNG |
|---|---|---|---|
| claude-haiku-5-5-official | Messages | 187 | 4763 |
| gpt-6.1-sol | chat completions 与 Responses | 850 | 850 |
| gpt-5.4-mini-azure | chat completions | 216 | 1085 |

5120 的上限可覆盖此处的全部实测值。对于 GPT 系列模型，该数值仅为实测值而非官方文档承诺的上限，因此平台未随附 GPT 图像预设：凡为 GPT 模型声明 `image_input` 的运行配置均需自行声明其计费上限。

Harness 适配器的 `start()` 会从自身进程环境中清除集群出站代理变量。在 worker 容器内这符合预期；但在本地测试中若将 Host 代理与适配器跑在同一进程内，则必须在启动后恢复该环境变量，否则代理的上游连接会超时。
