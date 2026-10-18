# 下层 Agent harness 改进（多层 RSI）

本任务的候选是下层研究 Agent 的 harness（`AGENTS.md` 与 `skills/*.md`），
以及下层配置开放给上层的少量设置（`settings.json`）。候选的分数来自
Host 用该 harness 启动的完整下层运行：每次评测启动若干个子运行，取其
固定指标的平均值。下层任务、评测和预算不由本层改变。

通过 `rsiplat child ...` 可以查看子运行：Monitor 轨迹、下层 Agent 的
推理与工具调用轨迹、下层工作区文件；探索子运行还可以 ssh 到其单元。
先请求参考 harness 的基线评测，再根据观察到的下层行为逐轮修改。
停止条件来自启动配置。
