# Inspect AI 原生评测接入

`inspect_tool_math.py` 是 Host 固定的原生 Inspect task，候选是 Agent 写的
策略提示词文件。task 读取该文件，将其作为被评测 Agent 的 system message，
调用目标模型、执行 add 工具并由 Inspect 的 match scorer 评分。
这是一个自定义工具任务示例，不是五项论文任务之一，也不冒充官方 benchmark。

平台 target 使用 `adapter: inspect_ai`、`modality: agent`、
`candidate_kind: code`、`suite: tool_math`、`split: test`，主指标为
`match.accuracy`。Host 的 evaluator_runtime 至少包含：

```json
{
  "task": "/host/trusted/inspect_tool_math.py@tool_math",
  "version": "0.3.278",
  "python": "/host/evaluator-env/bin/python",
  "model": "openai/your-target-model",
  "base_url": "https://your-model-server/v1",
  "api_key_env": "EVALUATED_AGENT_KEY",
  "generation": {"max_tokens": 4096, "timeout": 7200},
  "timeout_s": 7200,
  "fingerprint": "inspect-ai@sha256:<computed protocol digest>"
}
```

凭据只在进程环境中提供。目标模型与研究 Agent driver 分别配置，可使用
不同服务商或本地 serve。研究 Agent 改候选策略，Host 执行固定的评测任务。
使用 `protocol_fingerprint(target)` 在启动前计算协议摘要，绑定 task 源码、
桥接源码、库版本、模型及解码配置、suite/split 和 protected_assets 的内容。
私有数据文件应在 `protected_assets` 显式声明，不能只给路径而不绑定内容。
task_args 不允许覆盖 candidate；Broker 提供冻结候选摘要。
真实 OpenAI-compatible provider 需要另外安装 `openai` SDK；本次固定为
`inspect-ai==0.3.278` 与 `openai==3.4.0`。该 Inspect 版本没有 `openai` extra，
不能用 `inspect-ai[openai]` 代替显式 SDK 依赖。基础安装加 mockllm 验证
不覆盖该 SDK。`dependencies` 可声明 provider SDK 的确切版本，
也会绑定到协议并在执行前核对；依赖 manifest 应列入 protected_assets。

评测返回库原生指标名（如 match.accuracy），保留 private_native_logs 原生日志；
同时核对实际执行的 task、split、candidate 参数、完整样本数和前后摘要。
第三方 task 必须接受 candidate 参数，并按其既定语义使用候选。
固定 scorer、gold、数据和 task 不提供给研究 Agent。

目前后端在 Host 指定的 Python 环境以子进程执行，不导入候选代码。
需要执行候选源码的任务必须另外实现 Compute/Environment 隔离后端。
当前 Threaded bridge 不声明正在运行的取消或跨进程重接能力。

验证命令：

```sh
uv run --with pytest --with inspect-ai==0.3.278 python -m pytest tests/test_inspect_ai_adapter.py
```

除明确标注的 mockllm 验证外，真实 Gemini API 工具 smoke 已完成：
1 个样本、1 次工具调用、match.accuracy=1.0、实际 221 tokens。
另外，`inspect-mapping-20261010-e08a340634` 完成真实研究 Agent 两轮：
分别写入不同策略、读取反馈、再修改、自行选第二个候选，最终报告 ok=true。
两轮 match.accuracy 都为 1.0，每轮有真实工具调用；原生写入/反馈/提交顺序
与冻结候选和回执已关联。这是小型库接入证明，不证明官方 benchmark、
通用研究改进效果或运行隔离已经验收。

`inspect_visual_shapes.py` 是 VLM 输入示例，读取受保护的 `visual_shapes.png`，
以原生 ContentImage 送给目标模型，由固定 match scorer 评分。
配置使用 `modality: vlm`、`suite: visual_shapes`，并将图像文件列入
`evaluator_runtime.protected_assets`；改变图像内容会改变协议摘要。
回执记录 `native_image_inputs`；声明 VLM 却没有原生图像输入时拒绝回执。
图像 fixtures 是合成形状，不是正式多模态 benchmark。真实 VLM smoke
`inspect-vlm-20261010-bf8e243d05` 已通过：原生图像输入 1 个、accuracy=1.0、
真实 Gemini API 用量 1218 tokens；冻结候选和协议摘要均匹配。

远端共享目录运行使用 `task_setup.plugin: workspace-evaluation`。
Compute 的 `host_mount_path` / `agent_mount_path` 提供相同目录的两侧映射；
Agent 读取 `.rsi/submission_workspace.json`，在其 `workspace` 下写候选，
提交相对路径。无需把宿主机路径或调度器信息交给 Agent。
