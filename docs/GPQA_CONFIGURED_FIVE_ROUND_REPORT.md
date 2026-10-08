# GPQA 配置入口五轮验证

运行：`configured-run-20261008-220214`，Gemini 3.8 Flash 驱动 DSH Agent；目标为 MiniCPM5-2B。Agent 自行生成样本、申请训练资源、执行训练、提交候选、读取反馈并选择最终候选。Host 启动一次会话，响应平台请求与固定评测，不生成下一轮研究样本。

| 项目 | Full100 准确率 |
| --- | --- |
| 固定起始模型 | 0.37 |
| 轮 1 | 0.37 |
| 轮 2 | 0.27 |
| 轮 3 | 0.32 |
| 轮 4 | 0.33 |
| 轮 5 | 0.31 |

Agent 自行选择 `att-23946a5279`（轮 1），最终分数 0.37。没有超过基线。每轮为 16 条新合成样本、1 个 CUDA LoRA step，合并后完整权重评测 `seed23_random_100`；这是小规模平台闭环验证，不是原论文训练规模或效果复现。

逐个重新计算了五份**冻结评测候选**的权重目录摘要，均与 Broker 的提交摘要、对应 full100 评分回执的 model_fingerprint 一致。五次回执的 evaluator_fingerprint 也与基线一致。成功训练执行及 `--out` 对应候选；后续样本变化、权重变化、上一轮反馈到新样本/训练的时序、基线请求及最终选择均通过修正审计。实际 SDK 工具调用曾在线核对，能看到反馈后的样本编写与资源请求。

会话 exit 0、stop=attempts、completed_attempts=5。按此次唯一 RSI 挂载名查到的 17 个 worker 全部 Stopped，包括重试、训练、评测和 CPU Agent。没有为收尾额外提交或销毁任务。

原 `process-configured.json` 的 status 仍为 failed：原启动器的旧审计按申请序号对应研究轮次，遇到 Agent 自行重试时错位，只将 feedback_driven 判为 false。保留了原报告，没有热改运行或重跑；新的审计通过成功训练输出关联候选，并增加最终选择检查，所有检查通过。

证据：`docs/evidence/2026-10-09-gpqa-five-round-final.json`；远端 `gpqa_audit_v2_receipt.json`、`gpqa_owned_jobs_discovery.json`、`gpqa_frozen_candidates_receipt.json` 位于该运行的控制根目录。原 Gate、Monitor、ledger、样本、候选和评分回执保持留存。

仍有平台缺口：完整原生 DSH 会话文件没有自动导出，worker 停止后不能从控制端重读；在线观察不能替代完整原始轨迹归档。下一次真实运行前需补 SDK 轨迹的私有、脱敏、释放前留存，并验证当前公共版本。此运行保持最初的配置快照，后来的 relay、状态观测和参数校验修复属于独立验证。五轮训练/评分/最终选择已验证，不表示全部平台目标或最终公共版本回归已经完成。
