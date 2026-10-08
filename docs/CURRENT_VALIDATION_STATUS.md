# 当前统一平台验收进度

更新：2026-10-09。总体目标与验收范围仍以 `docs/superpowers/plans/2026-10-08-platform-work-goals-and-plan.md` 为准。历史任务 closure 不等于当前统一运行时已经完成全部复现。

| 任务 | 当前证据 | 当前统一入口剩余验收 |
| --- | --- | --- |
| RSIBench GPQA Diamond | 当前真实 Gemini Agent 已完成 4/5 轮 MiniCPM 权重 full100 评测；0.37、0.27、0.32、0.33，基线 0.37。第 5 轮由 Agent 创建数据、申请 TRAIN 并等待 READY | 第 5 轮真实训练/全量回执、Agent final selection、完整来源审计与资源收尾；实际会话仍使用最初配置快照 |
| AI4AI DPO / Formal | 新独立分支 `repro/ai4ai-dpo-configured` 已实现统一入口插件、异步源码评测和固定选后 Formal；Windows 62、Linux 87 项测试及安装入口 check、固定输入 preflight 成功 | 新 Gemini 多轮源码/proxy128 闭环、同预算 baseline 与 selected fresh retrain、Formal413/raw checkpoint 审计。历史 closure 仅作对照 |
| Gödel GPQA + DROP | 独立历史分支与任务包保留；本轮未开展该任务实跑 | 当前公共入口启动、代码候选与双指标评测、自主修改证据及固定评测权限验证 |
| PostTrainBench AIME2025 | 历史分支、任务包与旧回执保留；本轮未开展该任务实跑 | 当前入口的完整 final_model、自主训练/反馈迭代、官方 AIME 协议及来源审计 |
| Anthropic AAR sycophancy | 独立历史分支保留；本轮未开展该任务实跑 | 任务插件迁移、公开 hill-climb、私有 held-out、能力保持与 Agent 自主闭环 |

共有能力的新增验证：统一配置可启动 Compute worker；driver 与 target 独立；私有 worker Gate relay；原 handle 上的状态刷新和非终态观测错误；错字段在分配前拒绝；源码/权重冻结；异步评测生命周期；配置允许的数值反馈；Monitor 关联；可信插件固定 finalization 与失败清理分开。单个模拟测试、配置 check 或库接口存在均不能代替真实研究验收。

| 适配维度 | 平台共有职责 | 任务配置/插件职责 | 尚需公共改进或验证 |
| --- | --- | --- | --- |
| 启动 | 一个配置入口、明确插件选择、权威快照、Agent worker 生命周期 | 公共材料准备、固定引用、物理环境绑定 | 非共享挂载环境接入与外部用户首跑 |
| 研究循环 | Agent 请求、候选冻结、反馈和最终选择、停止规则 | 改数据/源码/权重、trainer 与方法 | 当前 DPO 准备只支持次数预算；时间/自主模式须补装配 |
| 评测 | 异步句柄、能力协商、数字回执、反馈 ACL | GPQA full100、IFEval proxy/Formal、DROP、AIME、AAR 私有协议 | running cancel/live resume、真实 VLM/Agent 库接入 |
| 固定收尾 | 可选 TaskSetup.finalize、保持 Agent 选择、失败报告和独立清理 | AI4AI matched baseline、fresh retrain、checkpoint 规则 | 同一预算账本覆盖所有 Host/层；baseline 生命周期统一 |
| Monitor | session/request/candidate/evaluation 关联及保留 | 任务专用审计、原始 checkpoint 证据 | 字段级安全重放、跨层关联和恢复审计 |
| 权限与恢复 | 基础身份和受控 Compute/评测接口 | 具体环境隔离能力 | 硬 TargetScope、累计预算恢复、多层 RSI 尚未关单 |

主线顺序保持：完成 GPQA 五轮验收 → AI4AI → Gödel → AIME → AAR。细化的权限、恢复、递归和外部可用性仍属于完整目标，未删除或视作完成。
