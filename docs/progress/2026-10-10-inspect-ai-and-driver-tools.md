# Inspect AI 与 Agent 工具协议

公共启动提交 a1d4509cb6571d49b18f120b75613a1fb4d527fd 仅补充 DSH 参数语义：
普通工具调用省略 sandbox_permissions/justification，使用既定权限；
不改变权限、不改研究内容，不重写后续 Agent 自己生成的 continuation。
27 项选定启动/会话/拒绝测试通过。

该提交已部署独立 archive/wheel，初始化模块与归档字节一致。
archive SHA256 fe94f23ee3db259683803dcee7cde41520b2f36478016e418aca75d1f3f6b302。
wheel SHA256 be7b4819cd94303451b7b2255ca191b5bf61b3bd5153ef867097ec95a7ac6118。
运行 ai4ai-20261010-09bc8ce9e5 最终仍失败：continuation_missing、零候选，
保留 496 native records，archive SHA256
26875c74c93c02ad0d4688830bba83e100d3c1dcbb83d7a90b0fc4ba25fb2dab。
原始 user/message 确认说明已注入；Luna 仍重复提交同等模式的升级参数，
连 Agent 自己准备的 continuation 文件也因该参数被 SDK 拒绝。
因此说明变更与单测通过没有修复该模型的真实工具使用行为。

随后复用 AAR 实跑已验证的 Gemini 3.8 Flash driver 配置，65536 tokens、
chat_completions/max_tokens、7200 秒，独立运行 ai4ai-20261010-bbe3951fcf。
当前 authority frozen、Agent ready，Agent 已成功调用 eval.task_view；
仍没有完成候选，不能宣称 AI4AI Formal 完成。研究对象仍是 MiniCPM。

Inspect AI 0.3.278 原生桥接新增 trusted task / model / generation / protected
assets 配置；候选和协议前后摘要、实际 suite/split/task args 及完整样本数校验。
内核不含 tool_math 特殊逻辑；示例固定 task 在 examples/evaluators。
native tools/scoring 和真正子进程回执验证通过，但模型为明确标记的 mockllm。
真实模型、官方任务、Compute-backed 隔离与恢复仍待验收。

自定义 json_accuracy 插件反馈改为公共 Mapping policy 契约，允许指标列表
可过滤全部或部分反馈；原始答案表和逐题结果不出现在投影里。

远端 Inspect 原生依赖准备：首次 inspect-runtime-build-20261010-bb1600c51c
失败，默认 PJLab PyPI 镜像没有 0.3.278。新版改显式官方 PyPI，经
mihomo 代理并保留 wheel/摘要，在独立 v2 runtime 路径构建；尚待安装结果。
失败目录未清理，未静默换用旧版。
