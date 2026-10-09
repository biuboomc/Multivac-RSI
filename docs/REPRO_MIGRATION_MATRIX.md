# 复现任务向统一入口迁移的代码核对

核对日期：2026-10-09。依据当前工作树、pyproject entry points、任务manifest/evaluation配置、scorer实现及历史分支树；不是新实跑报告。主线仍先完成AI4AI，再依次Gödel、AIME、AAR。

| 任务 | 当前实际入口/代码 | 当前统一迁移缺口 |
| --- | --- | --- |
| GPQA | 整合分支注册 `rsibench-gpqa` TaskSetup，存在 `examples/run_configs/rsibench_gpqa_worker.json` | 最终公共版本真实回归、原生留存历史缺口及旧Broker策略抽离 |
| AI4AI | 新TaskSetup/配置在 `repro/ai4ai-dpo-configured`；已安装快照d8bcdc0，v7当前正式基线评分进行中 | 真实长Formal方案/新协议验收后合并任务插件与注册；整合分支尚没有AI4AI entry point和worker配置，不能仅由报告文件宣称已整合 |
| Gödel | 整合分支保留任务包、GodelSourceScorer和历史完整适配测量 | TaskSetup/注册/统一worker配置、EvaluationBackend生命周期、源码candidate kind全链路、受控solver推理与私有题目边界；历史Host source-agent pilot不能代替新Agent worker |
| AIME | 整合分支保留task package、PostTrainAimeBackend、OfficialAimeRunner及ROLL/Inspect历史回执 | TaskSetup/注册/统一worker配置、final_model冻结与异步后端、Agent自主产数据/训练/选候选；官方runtime适配继续明确记录 |
| AAR | `repro/aar-sycophancy` 的旧tasks/sycophancy/task.json、scorer/job和scripts；该分支无rsiplat-run或TaskSetup entry points | 迁入TaskPackage/统一配置、公开hill-climb/私有held-out/能力保持目标、真实权重评测、Agent worker和轨迹/预算关联；保留旧分支与失败记录 |

Gödel需先对齐两个已有声明：`evaluation.json`的candidate_kind是 `source_solver`，而SOURCE_LOOP_PROTOCOL使用 `--kind code`；旧源码hook不能视为已完成新类型协议。GPQA32/166且test五次、DROP128/800且test一次的语义继续保留，公开反馈配置需明确。两个目标的组织和候选选择规则须在运行前声明，保留各自原始指标，不默认平均不同指标。

共同提取：统一启动/权威冻结、Agent-owned runtime、Artifact/Candidate、异步EvaluationBackend、受控ModelAccess、Monitor和预算/清理。任务插件承载：源码/数据/模型表面、具体库与grader、split/重复、正式收尾和输出契约。当前公共Broker仍有旧benchmark分支，见 `superpowers/plans/2026-10-09-broker-legacy-policy-extraction.md`；不能把注册名字或方法存在当作真实后端与通用性验收。

历史Gödel/AIME的“closed”已按当前验收范围明确为历史适配证据，原始数值和回执不改写。下一任务开始前，回到固定上游源码核对当前任务要求与适配，而不是从旧closure直接推导已完成。
