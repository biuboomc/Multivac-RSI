# 运行级访问策略（Agent 的自由度）

任务包给出默认值；每次运行用运行配置决定 Agent 这一次能做什么。不改代码，也不改任务包。

## 开关在哪里

| 自由度 | 运行配置位置 | 说明 |
|---|---|---|
| 角色权限 | `task_setup.options.overrides.roles.<role>` | 只写要改的字段：`max_gpu`、`allow_session`、`direct_ssh`、`network`、挂载、`command_denylist` 等。字段名与任务包 `roles` 相同 |
| Agent 可申请的角色 | `overrides.agent_requestable` | 角色名列表 |
| 只能经服务使用的角色 | `overrides.service_only_roles` | 列表。列入的角色，Agent 只能经训练/推理服务使用；不在列表里的可直接申请租约 |
| 各角色镜像 | `overrides.lease_images.<role>` | 镜像引用，或 `framework:<role>/<adapter>`：取本次运行 `framework_images` 回执中对应条目的镜像（经过版本探测的框架镜像） |
| 推理服务 | 顶层 `inference` | 见 [CONFIGURED_INFERENCE_ADAPTERS.md](CONFIGURED_INFERENCE_ADAPTERS.md)。不配置则没有 `multivac-rsi infer` |
| Agent 看到的评测指标 | `overrides.evaluation.metrics` | 按 `id` 合并到评测目标：已有指标更新字段，新指标追加；`public: true` 的指标进入 `last-result` 与 `task-view`。指标必须是评测器回执里有的 |
| 反馈粒度 | `overrides.evaluation.feedback` | `aggregate` 或 `none` |
| 预算、停止条件 | `overrides.budget`、`overrides.stop` | 原有。`overrides.budget` 是替换语义，所以在此之前一次运行可以给自己**抬高**任务包设的上限——受限的一方抬自己的天花板。现在由**任务包声明**哪些字段是硬天花板：`task_spec.json` 的 `extra.budget_ceilings` 列出字段名，列进去的只能收紧、不能抬高（被拒时报出字段、任务包的值、本次要的值）；没列的照旧替换。不声明就是一个天花板都没有，这正是预算只是模板的任务包要的——`rsi_layer` 的预算是给通用层包用的模板而不是为某个任务定的上限，若由框架一律当天花板，21 份建立在它上面的运行配置会全被拒。**设天花板的权力属于不能抬它的那一方**，所以这是任务包作者的声明，不是框架的假设。`None` 在 `llm_tokens`/`max_cpu_per_lease` 上是最松（不设上限），在 `max_concurrent_eval_gpus` 上是最紧（评测不另给 GPU 名额，计进 `max_concurrent_gpus`），两个方向都按这个判 |
| 租约停在 PROVISIONING 的上限 | `task_setup.options.overrides.provisioning_timeout_s` | 秒，`0` 关掉这个判定。它结束的是一个**永远不会变得可用**的租约：这里健康的 provisioning 是 52–198 秒，而出问题的那几个臂在这个条件上停了 50072 秒。网关原本只从任务包的 `extra` 读它，所以在此之前只能改任务包——那是把一个属于单次运行的数字写在所有运行共用的地方 |
| 平台自己不执行的那个位置 | `task_setup.options.overrides.outside_step.deadline_s`、`.unreturned`、`.re_asks` | `deadline_s` 是这一圈等多久（默认一天）。`unreturned` 是**没人回答时怎么办**，这件事在此之前没有任何策略可言：`re_ask`（重新张贴，再等 `re_asks` 个截止期）、`carry_forward`（这一圈不带测量结果地结束，继续往下走）、`stop`（结束整个运行；在把结果写到桌面上之后抛 `OutsideStepStopped`）。默认 `carry_forward`，因为这正是平台原来的行为，换一个默认等于替所有已写好的运行做决定。单个 operation 自己的 `options` 仍然比本次运行优先。见 [DSH_INSTRUCTION_PATH.md](DSH_INSTRUCTION_PATH.md) |
| 没有选择时怎么收尾 | `task_setup.options.overrides.unselected_fallback` | `none`（默认，即平台原来的行为）或 `best_scored`。运行以**有分数、没有选择**结束时，`best_scored` 把已测得最好的那次尝试指定为最终候选，固定的最终协议照常在它上面跑。它兜底的是**选择**，不是**计分**：最终协议仍然执行，所以这样的运行报的是一个在「一次完成的运行据以计分的那个划分」上测得的数字，**绝不会**是挑中它的那个 gate 分数（epfl-lut6-synthesis 上同一个冻结基线求解器在 validation 是 1.5773059818086757、在 test 是 1.9255725086499347）。没有声明最终协议的任务因此完全不兜底——在那里指定一个候选只会多出一句选择的宣称而没有任何测量。指定这件事记成 Host 做的（`candidate_selection.json`、终结报告和轨迹日志里的 `selected_by: host_fallback`），会话自己的 `ok` 不变。27 次有分数没选择的运行里，24 次是工作已经测完之后倒在基础设施上，3 次真的丢了研究工作 |
| 会话时钟到点时怎么收尾 | `task_setup.options.overrides.handover_triggers` | 触发列表，认 `session_time`、`infrastructure_failure`、`operator_finish`、`plateau`；默认四项全开，`[]` 关掉。`plateau` 是空转上限用尽，只在该上限声明 `iteration_stop.idle.on_exhausted: end` 时发生；默认 `escalate` 不以空转结束运行，每次空转报告唤醒上层，上层必须下发改动或 `layer continue -m` 消息，不答则逐层上交，到顶由平台发消息（`multivac_rsi.idle_boundary`）：交出 gate 已测得最好的尝试，测完后运行 `ok: true`、`stop: plateau_handover`。`infrastructure_failure` 也接住会话停止原因 `reference_failed_repeatedly`：同一个参照评测连续 5 次以同一类确定性失败结束（按失败的 kind、retryable、code 归类，不看错误文本；例如评测在准入时、取任何租约之前就被拒的 `driver_admission_refused`，`eval_broker.REFERENCE_FAILURE_CAP`），broker 不再接受 `retry_failed`。每次失败后同一类的重试要隔开 1、2、4、8 分钟，之后封顶 15 分钟（`eval_broker.REFERENCE_RETRY_SPACING_S`），提前的重试被拒并告知何时可再试，不计数；可重试的失败只退避、从不按次数结束会话，由会话自己的时钟兜底；任何一次成功清零，会话在这一轮结束，交出 gate 已测得最好的尝试；和控制器中止时一样，运行仍是 `ok: false`。下面以 `session_time` 为例。Agent 会话撞上自己的墙钟（`agent.timeout_s` 减去已用时间，通常是某一轮被杀在半途，runner 报 `stop: selection_missing`、`session_stop: session_time`）而没有选择时，Host 把 gate 划分上已测得最好的那次尝试指定为最终候选，固定的最终协议照常在它上面跑——和 `unselected_fallback: best_scored` 是同一条指定路径。默认打开，理由和循环截止交接一样：是平台结束了研究，不是 Agent 选择不选；交出已测得的东西是如实报告，不是替 Agent 做研究决定。`unselected_fallback` 仍然只管 Agent **自己**停下而没选的情形，默认仍是 `none`。测完后运行 `ok: true`、`stop: session_handover`（不是 Agent 的 `selected`），`agent_stop` 保留会话自己的停止原因，终结报告带 `selected_by: host_fallback` 和 `fallback.trigger: session_time`。一个有分数的尝试也没有时运行仍然 `task_finalization_failed`，终结报告带 `trigger: session_time`。两种情况下 `control/monitor_result.json` 的 `agent_session` 都记下 `agent_stop`、`session_stop`、`turns`、`completed_attempts`，被超时杀掉的那一轮记 `turn_error: timeout` 和 `turn_timeout_s`（不复制原始错误文本）。v02cpu-flashrsi-20261114b 就是这样结束的：7 次计费并计分的尝试（validation 最好 1.4319610123507471），原来什么也没报 |
| 分层的介入节奏、最少轮数 | `layer` 插件的 `layers[].activation`、`base_patch` 中的 `overrides.stop` | 见 [MULTILAYER_RSI.md](MULTILAYER_RSI.md) |

## 规则

- 覆盖后的值和任务包里的值走同样的检查，并冻结进运行权威（`control/run_config.json`、`task_spec.json`）。
  例如 `direct_ssh: true` 仍要求 `allow_session: true`；`service_only_roles` 必须是有对应服务的可申请角色。
- `extra.budget_ceilings` 里的名字必须是 `BudgetSpec` 的字段，否则任务包加载即拒；目前 27 个任务包一个都没有声明，所以没有任何已跟踪配置的行为改变。
- 插件对任务定义的要求照常生效，冲突时拒绝启动而不是静默忽略。例如 GPQA 评测插件默认
  `candidate_source: training_service`，只接受训练服务产出的模型；这时把 `train` 移出
  `service_only_roles` 会被拒绝。要允许 Agent 自己训练，需同时设 `candidate_source: agent`。
- 有任何访问覆盖时，Agent 的 `.rsi/inventory.json` 带 `compute_access`：每个可申请角色的
  路线（direct/service）、GPU 上限、是否可开会话、是否可直接 ssh、镜像。
- 直接 ssh 还需要后端支持（rjob 需站点 `rjob_direct_ssh_port`），以及 Agent 工作镜像里有
  ssh 客户端，见 [DIRECT_SSH.md](DIRECT_SSH.md)。
- 直接申请的 `infer`/`train` 单元会挂载 Agent 工作区（`/workspace/mount_space`），能直接读到
  `self/base` 和数据目录。所有用量计入运行的 GPU/租约预算。

## GPQA 预设

`examples/config_fragments/` 下是三个可直接合并的补丁（JSON Merge Patch）：

| 预设 | 训练 | 推理 | 无效答案率 | 任务定义 |
|---|---|---|---|---|
| `gpqa_access_original` | 只走服务（固定配方） | 无 | 不可见 | 原定义：只靠数据 |
| `gpqa_access_infer_setup` | 只走服务（固定配方） | 推理服务 + 可直接申请 1 卡 vLLM 单元并 ssh | 可见 | 仍是只靠数据，多了用模型测数据的工具 |
| `gpqa_access_open_setup` | 也可直接申请 1 卡 LlamaFactory 单元并 ssh、自己训练；评测接受 Agent 自产的完整 checkpoint | 同上 | 可见 | 新设定：可以改训练方法 |

使用方式：

```bash
# 单层运行：启动时按顺序合并片段
python scripts/launch_example.py layered_gpqa_base <run_id> \
  --patch framework_images_vllm_minicpm --patch inference_vllm_minicpm --patch gpqa_access_infer_setup
```

分层运行在 `layer` 插件的 `base_patch` 里写片段路径（`{config_dir}/../config_fragments/<名>.json`），
`layered_gpqa.json` 默认用那三个片段（镜像回执、推理、任务设置）、L0 20 轮。

推理预设使用 `framework_images` 回执中探测过的 vLLM 镜像（`0.16.0rc2.dev502`），
`chat.template_kwargs.enable_thinking=false`、贪心、最多 2048 token，与 GPQA 隐藏评测的采样一致；
`failure_feedback: stderr_tail` 让 Agent 看到推理失败的 stderr 尾部。

## 联网

Agent 和评测沙箱的联网是两个独立配置。

**Agent 出网**：片段 `agent_web_access` 让 Agent 工作单元经站点的 `egress_proxy` 上网（PJLab 站点是控制节点上的
mihomo）。`NO_PROXY` 含控制节点，driver 代理和 agent gate 的流量不经过它。站点没有 `egress_proxy` 时启动报错。
片段里的 `REPLACE_WITH_*` 占位符只由 `launch_example.py --patch` 绑定，分层运行的 `base_patch` 不绑定，不要在那里用它。

```bash
python scripts/launch_example.py rsibench_aime26_configured <run_id> \
    --patch agent_claude_code --patch agent_web_access
```

Claude Code 的 `settings.json` 来自环境变量 `RSI_HARNESS_SETTINGS`（JSON 对象）。`agent_claude_code` 片段用它跳过
WebFetch 的域名预检，并禁用 WebSearch（Anthropic 服务端工具，经其他模型的 Messages 接口不可用）。

**评测沙箱（Harbor + Brainbox）**：环境 kwargs 的 `network` 取 `task`（默认，按任务的 Harbor 网络策略）或 `none`
（所有任务断网）。Brainbox 不按模板限制出网，所以断网在沙箱内实现：每个沙箱一个只有 loopback 的网络命名空间，
所有命令进入它并去掉 CAP_SYS_ADMIN，无法离开。Brainbox 不给 CAP_NET_ADMIN、不允许 user namespace，loopback
起不来：连 127.0.0.1 的 TCP/UDP 也不可用；抽象 Unix socket 在同一沙箱的命令间共享。沙箱启动时从内部检查一次，
在环境记录（`record_path`）里写 `network` 事件。任务要求白名单、或要在阶段间切换网络策略时，Harbor 拒绝该任务。
`rsibench_aime26_configured` 用 `none`。

## Agent 驱动模型

`agent.driver` 决定 Agent 用哪个模型：`base_url`、`model`、`api_key_env`（控制节点上持有密钥的环境变量名）。
密钥只在站点 `credential_files` 指向的文件里，启动器读入控制器环境；Agent 工作单元只拿到 driver 代理的令牌。
片段 `agent_driver_claude_opus` 把驱动换成 New API 渠道上的 `claude-opus-5-5`（Messages 协议，与 `agent_claude_code` 一起用），
密钥变量 `RSI_DRIVER_KEY`，站点配置把它映射到 `~/.config/multivac-rsi/claude_driver_key`。
gpt 模型（`agent_driver_gpt6_sol` 和 `agent_driver_gpt6_sol_model_only` 里的 `gpt-6.1-sol`）用密钥变量 `RSI_DRIVER_KEY`，站点配置把它映射到 `~/.config/multivac-rsi/gpt_driver_key`。

### 任务自己的服务凭据（一处例外，记在这里）

规矩是「运行只认 `RSI_DRIVER_KEY`，站点配置负责映射」。模型凭据到今天为止全部如此。
例外只有一类：任务包自己要调的**非模型**服务。mu-Bench 的语音评测要一个 TTS 和一个 ASR 端点，
它们不是 Agent 的驱动模型、不走 driver 代理、也不在计费账本里，所以塞进 `RSI_DRIVER_KEY`
只会让一个变量同时映射到三个不同的文件、而且谁都看不出哪个运行用了哪一个。
它们各自有名字：`RSI_MUBENCH_TTS_TOKEN`、`RSI_MUBENCH_ASR_TOKEN`，仍然由站点 `credential_files`
映射到控制节点上的文件，仍然只进控制器环境。

边界三条，和模型凭据一样：不进序列化的 target（`scripts/site_leak_check.py` 看着）；
不进租约的命令行——交付靠计算后端的私有环境，后端不声明 `env_out_of_band` 就拒绝起跑
（共享模块 `leased_command.py` 和 mu-Bench 自己的预检各有一处）；候选 harness 的侧进程
拿不到它们——侧进程的环境是四个名字，评测写凭据的那棵目录树整个被挡在它的挂载命名空间之外。

新任务包要再开一个这样的变量，按这一条写：变量名带包名、只给非模型服务、三条边界都成立，
并在这里加一行。

```bash
python scripts/launch_example.py rsibench_aime26_configured <run_id> \
    --patch agent_claude_code --patch agent_web_access --patch agent_driver_claude_opus
```

## 验证

`gpqa_access_smoke_setup` 片段把任务换成一份逐步的访问验证协议（推理服务、直连 infer 单元 ssh +
vLLM 生成、直连 train 单元、Agent 自产 checkpoint 提交评测、反馈指标）：

```bash
python scripts/launch_example.py layered_gpqa_base <run_id> \
    --patch framework_images_vllm_minicpm --patch inference_vllm_minicpm \
    --patch gpqa_access_open_setup --patch agent_without_harness_profile --patch gpqa_access_smoke_setup
```
