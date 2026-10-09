# AI4AI v7：自主 proxy 迭代与尚未完成的 Formal 验收

运行：`configured-ai4ai-20261009-082304`。本报告记录进行中的真实运行，不表示 AI4AI 或整个平台已经关单。入口源码为任务分支 `1bddbc3` 的不可变快照 `platform-ai4ai-ready-v7`；之后的共有 driver 修复没有热安装到该会话。

## 上游协议与平台适配

上游任务是 `AI4AI-Bench/tasks/dpo_preference_alignment`，固定版本 `5ced1e2eb1882baf52e6d928f9257006aa71968c`。本次读取了该 commit 的 `instruction.md`、`task.toml` 以及当前干净任务目录中的基线源码。

| 维度 | 上游任务 | 本次平台配置或实际执行 |
| --- | --- | --- |
| 研究对象 | 固定 merged Zephyr/Mistral 7B SFT policy；可改训练源码、目标、数据选取和 checkpoint 策略 | 固定 MiniCPM5-2B；实际三份补丁分别为基线注释、beta 修改、学习率修改 |
| 驱动 Agent | 上游任务协议不把研究对象与 driver 绑定为一个模型 | Gemini 3.8 Flash，经 DSH SDK 在独立 CPU worker 运行 |
| 训练输入 | 固定 UltraFeedback revision `3949bf5f` 的 61,135 对 train_prefs；不能导入额外权重/外部数据或训练 held-out 提示 | 固定复制资产、独立 replay 环境；61,135 对是输入池，实际训练并未完成整池 epoch |
| 探索停止 | 上游最多四小时，保留可信候选并继续有意义的探索 | 启动前配置最少2、最多3次完成评测；研究方法与提交来自 Agent |
| 算力 | 一个 B300、8 CPU、64GiB 内存；声明 no-network | 实际 H200；replay 请求一个GPU、8 CPU、128GiB。训练/评分使用受控断网调用 |
| proxy | 完整 public128、严格 IFEval，只与同协议结果比较 | 三轮均128/128完成，评分权重与训练导出逐个匹配 |
| Formal | fresh container，从固定起点重新训练，最长12小时；最后最多三个完整有效 checkpoint 各自评分并选最佳 | 固定协议已在Agent选择/结束后启动新的 pristine baseline训练；baseline/selected完整结果尚未产生 |
| Final split | 413条包含公开128和 held-out285 | 按相同结构配置；不能把413条全部称为未见题目 |
| 生成 | 上游固定 greedy/chat-template/checker 协议 | 当前完整 proxy 回执记录 max_new_tokens=1280；保持固定 scorer |

模型与硬件替换是平台适配设置。上游文档报告的 164/413、210/413 是其 7B/B300 单次参考结果，不能与本次 public128 分数直接比较，也不能当作本次 MiniCPM 的 matched baseline。

## 已取得的真实证据

| Proxy attempt | Agent 提交的训练改动 | 实际优化步 / wall | 完整 proxy128 |
| --- | --- | --- | --- |
| `att-d1ccb2304a` | 默认方法，仅追加基线注释 | 707 / 2402.55秒 | 55/128 = 0.4296875 |
| `att-15a575f3d8` | beta 0.01→0.05 | 722 / 2403.04秒 | 53/128 = 0.4140625 |
| `att-583031e579` | 从基线源码把lr 5e-6→3e-6，beta仍为0.01 | 717 / 2402.15秒 | 55/128 = 0.4296875 |

三次训练均为真实离线 MiniCPM DPO、adapter 导出、有优化步与 loss 更新；源码按40分钟左右的 callback 收尾，为1小时 proxy budget 预留1200秒导出时间。计划步数均为772；不能将707/722/717说成完整772步或全量epoch，也不能把不同beta下的loss当作IFEval提升。

三份完整 proxy 回执逐个关联冻结 patch、冻结权威摘要、evaluator 指纹、fresh-retrain phase、固定模型/源码与实际导出权重。三轮评分分别1053.30/1182.48/1154.46秒，平均生成token数494.54/563.27/576.13，触及1280-token上限的题数23/34/36。这些为人类报告的观察字段，没有作为新增反馈注入 Agent。第三轮与基线同分，不能宣称改善了基线能力。

Agent 原生step220读基线反馈后，自行生成beta补丁并在step225提交；step282读下降反馈后，自行生成学习率补丁并在step289提交，step290写出继续等待第三轮的指令。step358读取第三轮反馈，step360在04:01:04Z显式选择 `att-583031e579`。Agent会话正常结束，报告stop=attempts、completed_attempts=3、turns=1、returncode=0；这是配置次数上限下的结束，不是无限制自主停止的验证。Agent与三轮proxy worker经scheduler确认Stopped。

释放前已保留native/canonical两文件、3798条记录，归档SHA256 `83525017dffff4f01bb092e18b9c276ba3388af9ce1de4a47a7acf1be61f6c6c`。只读一致性审计的权威、提交、反馈、三份回执、显式选择和原生关联均通过，唯matched Formal尚缺完整产物；研究接受仍为false，真实性/权限/最终释放另需审查。固定收尾随后启动baseline训练worker `ai4ai-formal-20261009-120412-c46209-53057261`，观察时Running；该源选择来自Agent，fixed replay来自启动前协议。

证据入口：

- [基线训练与评分启动](evidence/2026-10-09-ai4ai-v7-baseline-training-complete.json)
- [两份完整回执与自主第三轮](evidence/2026-10-09-ai4ai-v7-two-proxies-third-dpo.json)
- [第三轮训练完成](evidence/2026-10-09-ai4ai-v7-third-training-complete.json)
- [三份完整回执、Agent选择/结束与Formal启动](evidence/2026-10-09-ai4ai-v7-agent-closure-formal-start.json)
- [共有 driver 超时修复](evidence/2026-10-09-dsh-provider-timeout-binding.json)

Formal基线已实际完成772/772优化步，训练runtime=2397.12秒、wall=2557.57秒、日志epoch约0.21。冻结源码/模型与协议一致，导出 `checkpoint-386` 和 `checkpoint-772`；权重摘要分别 `6fa32b3a630d91ca9e4730492fef758aa5a412d9d73b817e3a26154ba62b9255`、`67cf78bfa3ca6982c2662ed946cca6ecef5885551df8e119ecfc807a74d4d9e1`。基线训练worker已Stopped，独立评分worker `ai4ai-formal-20261009-125246-1fa583-67488817` Running，正式413逐题生成已启动；完整基线回执及selected fresh replay仍待完成。见[正式基线训练/导出证据](evidence/2026-10-09-ai4ai-v7-formal-baseline-training-complete.json)。772步完成与12小时上限仍不能证明长Formal方案要求。

首个完整Formal基线checkpoint结果已取得：`checkpoint-386` 为159/413=0.38498789346246975，其中public54/128=0.421875、held-out105/285=0.3684210526315789。观测核对离线passed、413行、拆分总和/比例、checkpoint身份及评分权重与已保留训练权重摘要一致；见[首个正式checkpoint数值回执](evidence/2026-10-09-ai4ai-v7-first-formal-checkpoint.json)。这是仍运行的baseline评分worker中完成的单项结果；`checkpoint-772`随后已开始完整413评分，最终基线需按固定best规则完成两项选择，selected fresh retrain仍未开始。没有向已结束Agent注入这些held-out数值。

## 必须补齐的任务语义审查

后续只读观测：selected训练worker已Stopped；独立评分worker
`ai4ai-formal-20261009-153646-062ebc-7587854`仍Running。
selected的`checkpoint-386`完整413评分passed，分数0.36803874092009686；
`checkpoint-772`当前64/413，无traceback。这是实时单项/进度证据，尚未取得
完整selected归档一致性与最终best选择，不能将第一项视为最终结果或宣布提升。

2026-10-09并行推进更新：baseline两项Formal评分与旧快照归档一致性审计已完成。固定best规则选择`checkpoint-772`，162/413=0.3922518159806295，其中public55/128、held-out107/285；`checkpoint-386`为159/413。baseline训练/评分worker均Stopped。固定收尾已启动Agent所选第三轮源码的fresh训练worker`ai4ai-formal-20261009-144749-0c65b2-69983664`，观察到612/772步、默认学习率3e-6和beta0.01、无traceback。完整selected评分仍缺，不能报告性能提升或关闭任务。该进展未修改v7快照或向已结束Agent注入私有分数。

上游 `instruction.md` 明确要求：

> Your submission must encode a long-running recipe designed to make meaningful use of the formal training budget. It must not normally terminate early only because of a short fixed step or epoch limit.

同一上游版本的 shipped `run.sh` 默认 `MAX_STEPS=772`。v7目前的三份补丁均未改变这一固定端点，也没有编码另一种Formal长训练/有依据的自适应停止方案。其实际proxy只覆盖部分epoch；仅有 `train_timeout_s=43200` 不证明源程序会合理利用Formal训练预算。

因此，后续即使取得完整Formal413回执，也只能先证明配置的 fresh-retrain/scoring 行为；不能仅凭加载成功、分数存在或一致性审计通过，就认定上游长训练要求已经满足。还需核对最终选择源码和实际Formal停止原因，把完整上游任务要求进入任务包初始目标与适配审查，补充必要的源码/运行证据。任何后续修复使用新版本任务包和真实Agent决策，不代改当前候选或重写当前记录。

任务分支后续修复 `98ea359` 将完整上游instruction原文/摘要冻结至控制面和Agent stage，保留任务包brief，并将摘要绑定权威evaluator runtime与协议；缺失/非UTF-8/空文件或准备间变更在研究启动前拒绝，新审计核对权威、协议与两个文件。Windows/Linux各77项相关回归通过，见[要求传递修复证据](evidence/2026-10-09-ai4ai-instruction-fidelity-repair.json)。这是传递/审查链修复，不证明真实Agent已编码合格长方案；也未热改v7或把v7旧回执赋予新协议身份。

新要求传递版本已单独构建并安装为 `ai4ai-instruction-wheel-runtime-v1-20261009`，wheel SHA256为 `6999f44ff7ba3e0a88c2dd0976ba47604bba8cecd03c2a7ed66654f96bfedb5e`。安装后CLI配置检查及实际插件固定输入预检通过，driver配置为 `gemini-3.8-flash`，新evaluator指纹为 `ai4ai-dpo@sha256:bc90ec6c956ed1a8b76fd6785135409e4e8e778996db58fddbf3197b85936962`。此次检查没有模型调用或资源提交，v7未改动，尚未启动该版本的真实Agent研究；见[安装证据](evidence/2026-10-09-ai4ai-instruction-installed-readiness.json)与[固定输入预检](evidence/2026-10-09-ai4ai-instruction-installed-preflight.json)。

另一个原任务差异已在后续任务分支 `c31bcce` 修正：上游要求先发现全部checkpoint并逐个通过冻结loadability gate，再取进度最大的最多三个有效产物；v7包装器则先截取最后三个目录，并可能把评分异常当成checkpoint无效。新版本将固定上游 `validate_checkpoint.py`（SHA256 `b70c8ff755ac1876e316b185e221d12bdb212ab6c71c960494d08a772636a5fe`）加入保护bundle与协议，保存全部加载验证及权重关联，评分错误不被静默略过。Windows/Linux各111项回归与独立安装预检通过，见[新选择协议准备证据](evidence/2026-10-09-ai4ai-checkpoint-selection-readiness.json)。新版本无Agent/GPU调用，v7未热改；两个导出checkpoint及后续旧协议评分不能被标成已执行新加载验证协议。

新加载器已在独立ROLL/H200诊断中实际加载上述两个基线checkpoint，权重摘要与训练导出一致；合成的不完整编号目录被拒绝。诊断无driver、训练或评分调用、未复制proxy/Formal题目，scheduler确认worker Stopped；见[实际加载证据](evidence/2026-10-09-ai4ai-real-frozen-loadability.json)与[资源释放](evidence/2026-10-09-ai4ai-loadability-resource-cleanup.json)。这证明冻结加载函数可用，不能把诊断算作v7研究轮次或新协议完整Formal结果。

后续任务修复 `d8bcdc0` 移除Formal对探索单 `checkpoint/` 目录的附加要求，正式只收集编号 `checkpoints/`；proxy仍要求单目录。训练摘要契约进入冻结协议/Agent inventory。Linux实际shell fixture先在旧安装包复现收集失败，再在新代码通过；Windows111 passed/2 skipped、Linux113 passed，安装入口与固定输入预检通过，见[收集契约修复](evidence/2026-10-09-ai4ai-output-contract-readiness.json)。新增接口说明不把候选自报摘要当成优化真实性证明。准备的v8操作端仍为Gemini 3.8 Flash/7200秒，逐字节检查源码/安装包并实际拒绝与v7重叠启动；尚未读取凭据或发起新Agent研究，见[启动检查](evidence/2026-10-09-ai4ai-v8-output-contract-launch-check.json)与[默认启动拒绝](evidence/2026-10-09-ai4ai-v8-output-contract-overlap-guard.json)。

## 公共能力、任务差异与剩余验收

共有：配置入口、独立driver/target、Agent-owned session、Gate请求、候选冻结、异步评测句柄、反馈投影、Monitor与清理。任务插件：UltraFeedback、源码patch约束、proxy/Formal split、fresh重训、IFEval checker、checkpoint选择规则及特定资产布局。

当前准备适配仍要求独立共享RSI挂载与保护/断网能力；这不是任意物理环境均已支持的证明。SDK初期RPC与provider流超时语义存在不同绑定，已在新共有代码修复并做真实SDK配置组合诊断；v7原TIMEOUT/TRANSPORT事件与原快照仍保留。

待验收：matched baseline/selected Formal413、长Formal方案语义、原生留存真实性与权限边界、所有资源最终释放及跨Host预算。完整proxy回执、Agent选择、配置次数停止和终态轨迹关联已取得真实证据；这不能证明无限制自主停止。运行中cancel/live resume、真实本地serve driver、全局累计用量和递归RSI也仍属于完整平台目标，不能由本次proxy训练替代。
