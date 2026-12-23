# 观测（Observation）

观测（Observation）是一个独立模块，与任务（task）、循环（loop）、驱动（driver）、算力（compute）和评测（evaluation）并列。它只回答一个问题：**谁在何时、以何种形式看到什么**。在它独立成模块之前，这个问题的答案分散在各处：任务包的暂存区（stage）存放 Agent 可读取的文件；适配器插件决定 OSWorld 中的被测模型每步获得一张截图；评测反馈则自行挑选要暴露的字段。

代码位置：`src/multivac_rsi/observation/`。旧名称 `multivac_rsi.observations` 对其做了重导出，因此既有导入语句可继续正常工作。工作区中的图像如何送达驱动模型以及如何计量，详见[图像输入](IMAGE_INPUT.md)。

## 核心对象

| 对象 | 含义 | 声明方 | 代码位置 |
|---|---|---|---|
| **Source**（观测源） | 原始可观测项：暂存区文件、环境的每步截图或无障碍树（accessibility tree）。具有模态（modality）、来源（origin）以及可见性上限（`visible_to`：允许读取该源的角色集合）。 | 任务包、基准测试适配器 | `observation/sources.py` |
| **Channel**（通道） | 单个角色实际感知到的内容：一个或多个观测源、变换（transform）、交付方式（delivery）以及预算（图像数量、单张图像字节数与总字节数、像素数、历史窗口长度）。 | 任务包默认声明；运行配置可进一步收窄 | `observation/channels.py` |
| **Transform**（变换） | 将通道的观测源转换为角色实际接收内容的程序。任务包声明的通道运行 `identity`；派生通道运行 `agent_script`。 | 已注册插件（`multivac_rsi.observation_transforms`），或派生通道对应的 Agent | `observation/transforms.py` |
| **Delivery**（交付方式） | 通道送达其角色的方式：`workspace_file`（由平台暂存至工作区）、`step_request`（由基准测试适配器注入每次模型请求）、`session_inline`（由平台在首轮对话中向被测会话随附提供其所属实例的文件）。`tool_result` 为保留项。 | 平台 | `observation/delivery.py` |
| **Capability matrix**（能力矩阵） | 引擎 × 模型 × 模态，外加模型或网关拒绝的请求特性。启动预检（launch preflight）基于此矩阵构建。 | 引擎类、驱动预设（driver presets）、站点配置（site profile） | `observation/capabilities.py` |
| Sealing（封存） | 任何角色均不得持有的材料，按内容识别。 | 运行配置（`agent.observations.sealed`） | `observation/sealing.py` |
| Plan（观测计划） | 运行配置的 `observation:` 小节对照任务包解析后的结果，附带摘要（digest）。 | 平台 | `observation/plan.py` |
| Derived channel（派生通道） | Agent 在运行时定义的通道：基于其已可见观测源运行的脚本，在离线租约中执行，并随观测计划一同进行版本管理。 | 本次运行的 Agent，或其上层（layer above） | `observation/derived.py` |

## 两种角色

两种角色遵循不同的规则：

- **`outer_agent`**：执行 RSI 的外层 Agent。它能够看到任务材料，并在后续看到自身候选方案的诊断信息。交付方式为 `workspace_file`。其引擎为 `agent.harness`，模型为 `agent.driver`。
- **`inner_model`**：基准测试循环内部的被测模型或策略，例如 OSWorld 中接收每步截图的模型。它所看到的内容属于被评测候选方案的一部分。基准测试固定其观测源（上游观测类型）。交付方式为 `step_request`，由基准测试的适配器插件执行。被测模型也可以是一个**被测会话（evaluated session）**：由平台自身的 worker 在全新会话中运行候选 harness 来求解单个任务实例。其图像是该实例自身的文件（观测源 `origin` 为 `instance_files`），以 `session_inline` 方式交付。

## 可见性与封存

| 规则 | 保障机制 |
|---|---|
| 角色只能读取其可见集 | 任务包在每个观测源上的 `visible_to` 设定了可见性上限。运行配置只能收窄角色的可见集，绝不能将其扩大到上限之外。角色各通道所读取的每一个观测源都必须在其可见集内。 |
| 超出 Agent 可见集的文件会被拒绝 | 对暂存区建立索引时，若暂存文件匹配了某个已声明、但不在 `outer_agent` 可见集内的工作区观测源，该文件会被拒绝。 |
| 留出集（held-out）材料永不可见 | 封存按内容判定。任何与封存文件字节完全相同的暂存文件，无论文件名如何，都会被拒绝。没有任何可见性设置可以放宽这一约束。 |
| Agent 无法篡改上述任何规则 | 可见集来自任务包与运行配置，Agent 写入的任何内容都不会被当作这两者读取。派生通道只能增加 Agent 的感知形式，而不能扩大其可读取范围：派生通道的输入必须已经位于其可见集内。 |

## 任务包如何声明

`manifest.json` 指定 `"observations": "observations.json"`，其 schema 为 `multivac_rsi.observations.v1`。在引入角色与观测源概念之前编写的声明依然保持原有语义：每个通道都是 `outer_agent` 通道，且其 `paths` 会在该通道自身的 id 下声明一个同名观测源。

外层 Agent 通道示例（摘自 pKa 任务包）：

```json
{"id": "dev_spectra", "modality": "image", "delivery": "workspace_file",
 "media_types": ["image/png"], "paths": ["dev/instances/*/spectra/*.png"],
 "max_images": 18, "max_bytes_per_image": 524288, "max_total_bytes": 4194304, "max_pixels": 9000000,
 "required": true}
```

带上游观测源的内层模型通道示例（摘自 OSWorld 任务包）：

```json
{"sources": [
   {"id": "screenshot", "modality": "image", "origin": "environment_step", "visible_to": ["inner_model"]},
   {"id": "a11y_tree", "modality": "text", "origin": "environment_step", "visible_to": ["inner_model"]}],
 "channels": [
   {"id": "screen", "role": "inner_model", "modality": "image", "delivery": "step_request",
    "sources": ["screenshot"], "media_types": ["image/png"], "max_images": 1,
    "max_bytes_per_image": 10485760, "history": {"keep_last": 1, "max_keep_last": 1}}]}
```

通道字段说明：

- `role` 默认为 `outer_agent`；`transform` 默认为 `identity`。
- `history.keep_last` 是按步推进通道的历史保留窗口；`max_keep_last` 是运行配置可选择的最大窗口值。
- `required` 默认为 `true`。必选通道不可被运行配置丢弃，且预检会拒绝无法接收该通道的角色配置。

观测源字段说明：

- `modality` 取值为 `text`、`image`、`audio`、`video` 之一。当前版本仅交付图像（`image`）通道。
- `origin` 取值为 `workspace_files`、`environment_step` 或 `instance_files`。`instance_files` 观测源在 `paths` 中声明相对于实例目录的 glob 模式，且仅对 `inner_model` 可见。`evaluation_feedback`、`rollout_recording` 和 `transform_output` 为保留值，使用即被拒绝。变换的输出属于派生通道（由 Agent 在运行时定义，见下文），而非任务包声明的观测源。

被测会话通道示例（摘自 pKa 任务包）：每个求解单个实例的 harness 评测会话都会获得该实例的 9 张谱图。

```json
{"sources": [
   {"id": "instance_spectra", "modality": "image", "origin": "instance_files",
    "paths": ["spectra/*.png"], "visible_to": ["inner_model"]}],
 "channels": [
   {"id": "session_spectra", "role": "inner_model", "modality": "image", "delivery": "session_inline",
    "sources": ["instance_spectra"], "media_types": ["image/png"], "max_images": 9,
    "max_bytes_per_image": 524288, "max_pixels": 9000000, "required": false}]}
```

`session_inline` 是静态的（无 `history`）。在 Host 侧，`session_files` 会在任何文件离开 Host 之前，按通道预算核查单个实例的匹配文件。worker（`multivac_rsi_evals_harness_support/dsh_harness_worker.py`）在会话启动前将这些文件放入该会话专属的工作目录，Host 则在开场提示词中列出它们。会话所用的引擎通过自身的图像工具向模型展示每个文件——与引擎读取其他任何图像一样，该工具会将其作为内联图像片段发送（详见[图像输入](IMAGE_INPUT.md)）。实例目录中的其他内容一概不会被放入：提示词携带哪些文本文件由插件自身的提示词白名单决定。

每个被测会话的执行轨迹都会随评测一并保留（`multivac_rsi_evals_harness_support/harness_session_evidence.py`，同时涵盖 `checked_plan_harness` 与 `rsibench_gpqa_harness`）。worker 会列出该会话的原生轨迹文件（`qNNNN/harness/dsh/profile/sessions/<cwd>/<session>/session.v3.jsonl.zstd`——DSH 会在会话自身目录的上一级为会话的 `cwd` 命名一个目录），并汇总其中记录的模型用量（`input_tokens`、`output_tokens`、`cache_read_tokens`、`total_tokens`、`model_calls`）。在评测租约释放前，Host 按实例顺序将轨迹复制到 `heval/evaluation_runs/<attempt>/sessions/<instance>/<session>/`，直至达到单次评测的容量上限，并写入 `sessions/retention.json`（记录已保留、因触及上限跳过及失败的条目）。该上限由任务评测选项 `session_trace_max_bytes` 控制（每次评测默认为 256 MiB，设为 `0` 则完全不保留）；它不计入评测器指纹。评测回执的 `metadata.session_tokens` 包含每个会话的用量小计与总和。以上信息均是从租约内写入的轨迹中读取的诊断数据；运行的实际计费仍由 Host 的计量型 Driver 代理负责。

## 运行配置如何覆盖

运行配置支持顶层 `observation` 小节。其中所有字段均为可选；若省略该小节，则完全由任务包决定：

```json
"observation": {
  "roles": {
    "outer_agent": {"channels": {"dev_spectra": {}}, "visible": ["dev_spectra"]},
    "inner_model": {"channels": {"screen": {"keep_last": 1}}}
  },
  "driver_models": {
    "claude-*-official": {"rejects": ["chat_completions.system_message"],
                          "note": "this gateway refuses a system message on chat completions"}
  }
}
```

配置键说明：

- **`roles.<role>.channels`**：通道 id 列表，或从通道 id 到 `{keep_last}` 的映射。未列入其中的通道将被丢弃；若丢弃了任务包标记为必选（`required`）的通道，配置会被拒绝。`keep_last` 可在 `1` 至任务包 `max_keep_last` 之间选取。
- **`roles.<role>.declines`**：该角色主动放弃接收的通道 id 列表。对于外层 Agent，这是丢弃任务包必选通道的唯一方式，且运行配置必须显式点名：解析后的观测计划会记录该角色的 `declines`，因此计划摘要和 `control/observation.json` 都会承载这一决策。**`inner_model` 的必选通道不可放弃（decline）**——该通道直接向评测打分对象输送输入，若某次运行将其丢弃，就等于顶着同一个任务名对另一个不同任务计分，因此会被拒绝。被放弃的通道 id 必须已声明且归属于该角色，同时将其写入 `channels` 也会被拒绝。之所以设计该机制，是因为同一个任务包可能服务于需求截然不同的两类运行——例如 pKa 任务包的 `dev_spectra` 对于求解器程序运行是必需的（其 Agent 需要编写读取谱图的代码），而对于 harness 自我改进运行则会被主动放弃（其 Agent 改进的是指令而非亲自读图，且运行时移除了图像工具）。

  主动放弃通道除了影响该通道本身外，还会带来两个运行配置应当预期的连锁效应：

  - 被放弃通道的**观测源会从该角色的可见集中移除**（除非该角色保留的其他通道也读取同一观测源）。放弃某个通道后仍在 `visible` 中点名其观测源，不会让该观测源重新回到可见集。
  - 对于外层 Agent，一旦该角色放弃了通道且自身不再保有任何图像通道，`checked-plan-harness` 将**不再向暂存区投放任何会话图像**。被测会话依然会收到各自的图像，且该通道仍会向 Agent 声明以便其知晓被测会话能看到什么；唯一的区别是不会再有任何 PNG 写入 Agent 自身的暂存区供其解码。
- **`roles.<role>.visible`**：该角色可见的观测源 id 列表。
- **`driver_models`**：详见下文“能力预检”。

在配置加载或执行 `--check` 时，以下任一情形都会被拒绝，并指明违规键的路径：

- 未知的角色或未知字段；
- 任务包未声明的通道，或归属于其他角色的通道；
- 丢弃必选通道；
- `keep_last` 超出任务包设定的上限；
- 可见观测源超出任务包声明的 `visible_to` 范围；
- 通道读取了其所属角色可见集之外的观测源。

任务设置中旧有的 `agent.observations.history` 仍然可用，并遵循相同的覆盖规则（`apply_run_overrides` / `choose_keep_last`）。同时在旧位置*和* `observation.roles` 中为同一通道设置历史窗口会被拒绝。`agent.observations.sealed` 保持在原位置不变，因为它引用的是由任务设置负责解析的 `source:`/`package:` 引用。

## 能力预检

`RunConfig.check()` 会在 `--check`、`--check-plugins`、`launch_example --check-only` 以及每次运行启动时执行。它会解析观测计划，并对照实际接收该计划的引擎和模型逐一核查每个角色。

| 声明侧 | 声明内容 | 位置 |
|---|---|---|
| 引擎 | `observation_modalities`：`text`，当引擎类声明了 `image_file_tool` 时还包含 `image` | 引擎类；可通过 `python -m multivac_rsi.harness_engine` 在 `observation` 下查看 |
| 当前配置下的引擎 | `image_tool_removed_by(env)`：角色自身环境中移除图像工具的选项（若未移除则为空） | 引擎类；对外层 Agent 读取 `agent.env`，对被测会话读取其插件声明的会话环境 |
| 引擎 | `driver_request_features`：其请求所携带的特性（`system_message`、`tool_role`） | 五个内置引擎均位于 `CliHarnessGlue` |
| 模型 | `image_input` | `agent.driver.image_input`（驱动预设，见[图像输入](IMAGE_INPUT.md)） |
| 当前网关上的模型 | `rejects`：`<protocol>.<feature>`，其中协议为 `chat_completions`、`messages` 或 `responses` 之一，特性为 `system_message`、`tool_role` 或 `image_input` 之一 | **站点配置（site profile）** 中的 `driver_models`（`launch_example` 会将其复制到运行的 `observation.driver_models`），或直接写在运行配置自身中（运行配置自身的 glob 优先） |

出现以下情况时启动会被拒绝：

- **必选通道所需的模态缺失。** 某个角色的必选通道需要某种模态，但其引擎和模型并未同时支持该模态。
- **请求特性被拒绝。** 引擎发送了某项请求特性，而 `driver_models` 声明该模型在当前驱动协议下拒绝此特性。
- **角色的配置移除了图像工具。** 某个图像通道（无论必选还是可选）送达的引擎被其自身选项移除了图像工具——例如设置了 `RSI_DSH_FILE_TOOLS=shell` 的 DSH。这属于运行配置内部的自相矛盾，而非任务包允许省略的可选缺口。此时检查报告会显示 `accepts: ["text"]` 与 `image_tool_removed_by`，绝不会虚报当前配置下的引擎无法完成的图像交付。

对于引擎与模型组合无法接收的其他可选通道，预检仅在报告中列出而不会拒绝启动。

预检拒绝消息是控制器唯一会直接打印而非隐匿的消息。它完全由标识符名称与固定文本拼接而成，并在检查输出的 JSON（进而也在 `check_tail`）中作为 `refusal` 字段出现：

```
observation preflight: role outer_agent cannot receive required channel dev_spectra (image): engine dsh
accepts text, image; model deepseek-v4.1-flash over chat_completions accepts text (its driver does not
declare image_input: agent.driver.image_input). Run it with an engine and model that both accept image --
for an image, a vision model whose driver declares image_input, with the bound's image_tokens_per_image.
```

[图像输入](IMAGE_INPUT.md)中描述的网关限制属于站点事实，因此应写入站点配置：

```json
"driver_models": {
  "claude-*-official": {"rejects": ["chat_completions.system_message"]},
  "claude-*-awsb": {"rejects": ["chat_completions.system_message"]}
}
```

配置后，在此类模型上使用 pi、opencode 和 dsh 会在检查阶段被直接拒绝：

```
observation preflight: role outer_agent cannot reach its model: engine pi sends system message over
chat_completions, and model claude-opus-5-5-official rejects chat_completions.system_message
(observation.driver_models). ...
```

走 Messages 协议的 claude-code 则不受影响。

移除了文件工具的 DSH 同样会被拒绝，并在消息中直接指出触发该行为的选项：

```
observation preflight: role outer_agent cannot receive channel dev_spectra (image): engine dsh as configured
has no image tool: RSI_DSH_FILE_TOOLS=shell removes DSH's file tools, read_image among them;
RSI_DSH_FILE_TOOLS=shell_with_read keeps read and read_image and leaves writes to the shell. ...
```

在租约边界（Landlock ABI 1）下，凡是需要查看图像的 DSH 角色都应使用 `RSI_DSH_FILE_TOOLS=shell_with_read`；详见[图像输入：租约边界下的 DSH](IMAGE_INPUT.md)。倘若某次运行绕过预检到达了 DSH 被测会话 worker，当会话文件包含图像而其自身环境移除了图像工具时，worker 也会拒绝启动该会话。

`inner_model` 角色由实际调用被测模型的一方绑定：

- 基准测试适配器插件（`step_request`）没有用于声明该绑定的钩子，因此其通道会被记录为 `{"checked": false}`，而不执行预检。
- 自行运行被测会话的评测插件会显式声明绑定：其类提供 `evaluated_session(options, agent_spec) -> (engine, driver[, transport[, environment]])`，无需实例化插件即可读取（`RunConfig.evaluated_session_binding`）。其中的 `environment` 即配置被测会话引擎的环境变量（如 `checked-plan-harness` 中的 `session.environment`）。随后，无论任务包将该通道标记为必选还是可选，预检都会把计划中的每一个 `session_inline` 通道**视作必选**，对照该引擎和驱动进行检查：可选通道意味着运行配置可以将其显式丢弃，而不是允许会话在悄无声息中看不到图像。
- 若存在必选的 `session_inline` 通道但未声明被测会话绑定，预检会予以拒绝。若为可选通道，则记录为未检查；不评测会话的运行可通过 `observation.roles.inner_model.channels: []` 将其丢弃。

## 派生通道

Agent 可以自行定义专属通道；上层也可以为严格更低层的 Agent 定义通道。派生通道是一段简短脚本，它读取接收方 Agent 原本就已经可见的观测源，并写出文本或图像文件供该 Agent 查阅，例如从谱图中提取的峰值表格，或经过裁剪、标注的图像。代码位置：`observation/derived.py`。

### 定义

派生通道定义（`multivac_rsi.observation_channel.v1`）是纯数据对象：

```json
{"schema_version": "multivac_rsi.observation_channel.v1",
 "id": "peak_table", "modality": "text", "description": "what the files are",
 "inputs": ["dev_spectra"],
 "transform": {"files": {"main.py": "..."}, "entry": "main.py", "argv": [],
               "cpu": 1, "mem_gb": 2, "timeout_s": 300},
 "budget": {"max_files": 16, "max_bytes_per_file": 65536, "max_total_bytes": 900000,
            "model_calls": 0, "max_output_tokens": 2048},
 "layer": 0, "note": "why"}
```

字段规则：

- `id` 为新的小写标识符，不得与任务包已有的通道或观测源重名。
- `modality` 为 `text` 或 `image`。
- `inputs` 列出输入观测源 id，最多 8 个。
- `layer` 为可选项，指明由哪一层的 Agent 接收该通道。
- `transform` 不提供网络、容器镜像、挂载或 GPU 字段；任何指定这些字段的定义都会被拒绝。
- `role: inner_model` 会被拒绝；被测模型所感知的内容不能在此处修改。

### 唯一提交路径

派生通道定义始终以循环补丁（`multivac_rsi.loop_patch.v1`）的形式传递，其中的操作全部为 `{"op": "define_channel", "channel": {...}}`。其 `base_version` 是接收方运行的**观测计划摘要（observation-plan digest）**，而非循环结构的版本号。

发送方式共有两种：

| 发送方 | 命令 | 统一门控操作 |
|---|---|---|
| 本次运行自身的 Agent | `multivac-rsi observation define --channel <file.json> -m "<why>"`，或使用 `--patch <file.json>` 提交完整补丁。`--base-version` 默认为当前计划摘要。 | `observation.patch` |
| 上一层（layer above） | `multivac-rsi layer commit-patch -m "<why>" --patch <file.json>`。与任何提交一样，该命令会结束当前层的激活周期。 | `layer.commit_patch`（下层运行将其作为 `layer_apply_patch` 接收） |

两条路径最终都汇入唯一的定义校验入口 `DerivedChannels.install`。

单个补丁要么只携带 `define_channel` 操作，要么只携带循环操作，绝不能混用。`apply_patch` 会拒绝 `define_channel`，因为循环结构本身没有观测计划。

`multivac-rsi observation status`（门控操作 `observation.status`）展示以下内容：

- 当前观测计划的版本号与摘要；
- 可见观测源列表；
- 每个派生通道及其状态（`pending`、`delivered`、`refused`、`failed`、`superseded`）；
- 定义模板、脚本协议以及各项限额。

从上层调用 `multivac-rsi layer status` 时，其中的 `observation` 视图同样包含上述全部信息。

### 校验项

| 校验内容 | 拒绝码 |
|---|---|
| 补丁结构合法性，且 `base_version` 等于当前观测计划摘要 | `invalid`、`conflict` |
| 每个输入均位于接收方 `outer_agent` 的可见集内，且均为 `workspace_files` 观测源。拒绝原因会列出所请求的输入与当前可见集。 | `not_visible` |
| 上层提交的补丁只能指向严格更低的层（作者为 `L<k>`，目标必须 `< k`）；运行自身的 Agent 只能为自己定义通道。 | `not_allowed` |
| 该脚本作为类型为 `script` 的 `multivac_rsi.opdef.v1` 定义，必须通过封闭键集合校验、CPU ≤ 4、`mem_gb`、`timeout_s` 以及评测侧路径扫描（`opdef-path-scan`）。 | `invalid`、`review` |

每次拒绝都会以 `observation_channel_refused` 事件记入日志（journal），并附带拒绝码与原因。只要有一个操作被拒，整个补丁即被拒绝，系统状态不会发生任何改变。

### 版本管理

新增或修改后的定义会生成一个新的观测计划版本，记录在 `control/observation/versions.jsonl` 与 `vNNNN.json` 中。每个版本均记录其父版本、摘要、作者、轮次（round）以及通道引用。`v0000` 是运行配置初始生成的观测计划。重复提交完全相同的定义不会产生新版本。

每当记录一个新版本时：

- 观测计划会新增该通道，其变换记录为 `{"plugin": "agent_script", "definition": "<id>@sha256:…", "script": "observe.<id>@sha256:…", "inputs": [...]}`，因此计划摘要随之改变；
- `control/observation.json` 会被重写，更新为新的 `digest` 与 `version`，并保留 `launch_digest` 及 `derived` 通道 id 列表；
- 脚本以内容寻址方式存入 `loop/opdefs`；
- 日志中依次写入 `loop_op_reviewed`（类型为 `observation_transform`）、`observation_channel_defined` 与 `observation_plan_versioned`。

### 运行变换

变换在 `env` 脚本租约（`multivac_rsi.script_lease`）中执行，受以下限制约束：

- 无 GPU；
- 使用定义声明的 CPU（≤ 4，且 ≤ 运行的 `max_cpu_per_lease`）与内存；
- 遵循运行的 `env` 网络策略，且该策略必须为 `none`。否则该通道会以拒绝码 `network` 被直接拒绝，不会申请任何租约。

租约内仅提供两样内容：`/job/code` 存放通道定义中的代码文件；`/job/part/<source>/<path>` 存放输入观测源暂存文件的副本。任何含有封存字节的暂存文件在复制前就会被拒绝。

入口脚本按 `python3 main.py --inputs IN.json --part /job/part --out OUT.json` 方式启动。其中 `IN.json` 包含：

- `inputs`：`[{source, path, sha256}]`；
- `responses`；
- `model_calls_left`。

`OUT.json` 为以下两种格式之一：

- 文本通道：`{"items": [{"name": "x.txt", "text": "..."}]}`；
- 图像通道：`{"items": [{"name": "x.png", "base64": "..."}]}`。

**模型调用。** 当预算声明了 `model_calls > 0` 时，单次执行阶段可以改为输出 `{"model_requests": [{"messages": [...], "system": "...", "max_tokens": N}]}`。Host 会通过本次运行自身的计量型驱动客户端（`configured_model_client`：先经过驱动边界检查，再计入运行的 token 预算）逐一发送这些请求，随后将回复填入 `responses` 并再次运行该脚本。租约容器本身始终没有任何网络路由。

超出声明调用次数或超过 `max_output_tokens` 的请求，会在调用驱动前以拒绝码 `budget` 予以拒绝。调用次数与 token 用量会记录为该通道的 `budget_charge`；脚本租约本身则按常规租约计费。

### 输出、封存与交付

变换产出的条目会先写入 `control/observation/derived/<version>/<id>/stage/observations/<id>/`，然后通过 `index_observations(sealed=, hidden=)` 对照本次运行的封存摘要和隐藏观测源的 glob 模式建立索引：

- 图像会进行内容嗅探，文件扩展名必须与真实媒体类型一致；
- 文本文件必须为有效 UTF-8 编码，且扩展名为 `.txt`、`.md`、`.csv`、`.tsv` 或 `.json`；
- 只要任一文件含有封存字节，整批输出即被拒绝，返回拒绝码 `sealed` 并记录日志 `observation_output_refused`，不会交付任何文件。

通过检查的产物会被复制到接收方 Agent 的工作区（提交工作区挂载点）下的 `observations/<id>/` 目录，并登记到该工作区的 `observations/index.json` 中。每个通道的索引条目均携带 `provenance`（溯源信息）：

- `transform`；
- `definition_sha256`；
- `input_sha256`（覆盖每个输入的 `source`、`path` 与 `sha256`）；
- `version`；
- `author`。

`control/observation/derived/<version>/<id>/provenance.json` 还会额外记录输入明细、租约 id、输出明细以及预算扣费记录。日志中记录 `observation_channel_delivered`。若某个变换在运行期间其定义被新版本替换，则该次运行会被标记为 `superseded`，改由更新的版本完成交付。

一旦变换运行完毕，该通道就会在接收方 Agent 的下一轮次出现在其观测索引中。凡是观测已声明通道的 Agent，其开场简报（opening brief）中都会有一段说明该能力存在：仅告知如何定义派生通道，而不指定应当编写什么通道。在多层架构中，上层的激活简报（activation brief）也会包含针对下一层的同样说明。

装配方式：完成任务设置配置后，系统在绑定工作区之后绑定派生观测功能（`bind_derived_observation`），注册统一门控的 `observation.*` 操作，并在多层栈中将其挂载到运行的 `LayerLink` 上。

## 记录与落盘

| 记录位置 | 内容 | 生成时机 |
|---|---|---|
| `control/observation.json` | 解析后的观测计划、其 `digest` 以及预检核查结果 | 任务包声明了观测的每一次运行 |
| 日志 `observation_resolved` | 摘要，以及每个角色的通道与可见集 | 同上 |
| `--check` 输出中的 `observation_digest` | 观测计划摘要 | 同上 |
| 评测回执旁的 `observation.json`（位于 `heval/evaluation_runs/<attempt>/` 及各最终标签的回执目录），外加 `submit` / `final_evaluation_completed` 日志行上的 `observation_digest` | 计划摘要与各通道信息 | 当 `inner_model` 通道向计分对象输送输入时（含 `session_inline`） |
| `control/result.json` 中的 `observation`，以及其所报告的每份回执上的 `observation_digest` | 观测计划摘要 | 与其读取的底层记录一致 |
| `control/observation/`（`versions.jsonl`、`vNNNN.json`、`states.json`、`derived/<version>/<id>/provenance.json`、`index.json`），以及日志 `observation_channel_defined` / `observation_plan_versioned` / `observation_channel_delivered` / `observation_channel_refused` / `observation_output_refused` | 派生通道及其版本、溯源信息与拒绝记录 | 定义了派生通道时 |

观测计划摘要（digest）覆盖决定角色感知内容的一切要素：

- 各通道及其观测源、变换、交付方式与预算；
- 各角色的可见集；
- 所有观测源定义；
- 封存引用。

摘要不包含接收方的执行载体信息（引擎、模型、`driver_models`）。感知内容不同的两次运行绝不会共享同一摘要；感知内容完全相同的两次运行则必定拥有相同的摘要。

评测分数仅在同一摘要下才具备可比性。当前版本已完整记录该摘要，暂未按摘要对分数做自动分桶。
