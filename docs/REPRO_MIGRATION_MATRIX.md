# 复现任务向统一入口迁移的代码核对

> 下文保留 2026-10-09 核对历史。当前状态以
> [当前验收索引](CURRENT_VALIDATION_STATUS.md)为准；
> [2026-10-10 公共运行矩阵](progress/2026-10-10-five-task-common-config-matrix.md)保留当日证据：AI4AI 与 AAR TaskSetup 已进入整合运行时，AI4AI 新分支为
> `repro/ai4ai-formal-shared`；真实任务验收仍未全部完成。

核对日期：2026-10-09。依据当前工作树、pyproject entry points、任务manifest/evaluation配置、scorer实现及历史分支树。用户已明确允许并行推进：AI4AI正式运行期间已实现Gödel入口并完成实际CPU基础设施检查，同时推进AIME评测接口。各任务研究验收仍独立完成，不以并行准备代替完成证据。

| 任务 | 当前实际入口/代码 | 当前统一迁移缺口 |
| --- | --- | --- |
| GPQA | 由通用 `configured` TaskSetup 与 `rsibench-gpqa-weights` 评测插件运行，入口 `examples/run_configs/rsibench_gpqa_configured.json`（专用 `rsibench-gpqa` TaskSetup 已于2026-10-16退役） | 最终公共版本真实回归、原生留存历史缺口及旧Broker策略抽离 |
| AI4AI | 新TaskSetup/配置在 `repro/ai4ai-dpo-configured`；已安装快照d8bcdc0。v7正式基线完成162/413；selected复训已结束，首checkpoint完整413评分passed为0.36803874092009686，第二项最后观察400/413，随后全部owned jobs已Stopped，最终归档审计进行中 | selected完整Formal归档/选择、真实长Formal方案/新协议验收后合并任务插件与注册；整合分支尚没有AI4AI entry point和worker配置，不能仅由报告文件宣称已整合 |
| Gödel | 整合分支保留历史任务包/测量；任务分支8cbe32e含TaskSetup、统一worker配置和source_solver异步后端。真实离线CPU/RPC诊断通过；新v2 Agent已自行请求named baseline，solver正在运行。旧v1因driver误用断网WORKER角色失败，native轨迹与Stopped资源证据保留；共享启动层已改为配置选择AGENT角色 | 插件尚未合入整合分支；实际Gemini推理、真实Agent baseline/修订/选择、完整私有测试与来源审计。新DROP grader/提示修正后不能复用旧分数作为matched baseline。凭据已通过实测关闭回显的stdin传给新进程环境，未写文件/命令参数；driver仍为Gemini，Luna为用户授权的兼容性替代 |
| AIME | 任务分支4290da4已注册posttrain-aime TaskSetup/worker配置并含公共driver角色修复，传递完整上游指令、Agent请求的named baseline、保护官方runner及完整30题回执检查；Windows60通过/1跳过，Linux对应suite全部通过，安装CLI和固定输入预检通过。官方30题接口诊断完成12/30=0.4，模型/Inspect原生回执审计通过，诊断worker已Stopped；新v3真实Agent配置运行已启动；Compute loopback能力已合入公共分支 | Agent自主请求baseline、产数据/训练/选候选及最终审计；诊断helper句柄序列化失败使process记录过期，改读原后端状态/调度器且没有重启。单独evaluator的自定义Compute factory和跨Host累计预算仍需共享层接入；任务插件尚未合入整合分支 |
| AAR | `repro/aar-sycophancy` 的旧tasks/sycophancy/task.json、scorer/job和scripts；该分支无multivac-rsi-run或TaskSetup entry points | 迁入TaskPackage/统一配置、公开hill-climb/私有held-out/能力保持目标、真实权重评测、Agent worker和轨迹/预算关联；保留旧分支与失败记录 |

Gödel新任务分支已将入口统一为`source_solver`；旧`--kind code`测试继续作为历史接口证据。GPQA32/166且test五次、DROP128/800且test一次的语义保留；一次新验证提交报告两项独立指标，GPQA为配置的primary，不默认平均。实际公开/私有边界和完整研究验收仍需真实模型运行，CPU合成RPC诊断不能代替它。

共同提取：统一启动/权威冻结、Agent-owned runtime、Artifact/Candidate、异步EvaluationBackend、受控ModelAccess、Monitor和预算/清理。任务插件承载：源码/数据/模型表面、具体库与grader、split/重复、正式收尾和输出契约。当前公共Broker仍有旧benchmark分支，见 `superpowers/plans/2026-10-09-broker-legacy-policy-extraction.md`；不能把注册名字或方法存在当作真实后端与通用性验收。

历史Gödel/AIME的“closed”已按当前验收范围明确为历史适配证据，原始数值和回执不改写。下一任务开始前，回到固定上游源码核对当前任务要求与适配，而不是从旧closure直接推导已完成。
