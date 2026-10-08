# 当前统一平台验收进度

更新：2026-10-09。总体目标与验收范围仍以 `docs/superpowers/plans/2026-10-08-platform-work-goals-and-plan.md` 为准。历史任务 closure 不等于当前统一运行时已经完成全部复现。

| 任务 | 当前证据 | 当前统一入口剩余验收 |
| --- | --- | --- |
| RSIBench GPQA Diamond | 五轮真实训练/full100 完成：0.37、0.27、0.32、0.33、0.31，基线 0.37。Agent 选择轮 1；冻结权重摘要与回执逐个匹配；17 个 worker 全部 Stopped。修正重试关联后审计通过，原记录保留 | 完整原生轨迹释放前自动归档；最终公共版本回归。此实跑仍使用最初的配置快照，不能据此称所有后续改进已实跑 |
| AI4AI DPO / Formal | v3 解释器失败、v4 SDK 会话失败及其修复证据保留。v5 Agent 自主提交两次 patch，两次均在固定 setup 创建 `/assets` 时被已有权限边界拒绝；操作端确认故障后显式中止。874 条单文件原生记录释放后验证通过；五个 task worker 和五个诊断 worker 均 Stopped。共有 `04e99ff` 已验证按镜像 Python 与降权前断网执行；任务 `0cc6c19` 已将固定 setup 分类为 infrastructure | 尚无训练、proxy 分数、有效选择或 Formal。继续保护 grader 装配与目录适配，再新建 Gemini 快照验证真实源码反馈循环、CUDA 和 baseline/selected fresh Formal413；不把 0 GPU 诊断或失败提交当完成轮次 |
| Gödel GPQA + DROP | 独立历史分支与任务包保留；本轮未开展该任务实跑 | 当前公共入口启动、代码候选与双指标评测、自主修改证据及固定评测权限验证 |
| PostTrainBench AIME2025 | 历史分支、任务包与旧回执保留；本轮未开展该任务实跑 | 当前入口的完整 final_model、自主训练/反馈迭代、官方 AIME 协议及来源审计 |
| Anthropic AAR sycophancy | 独立历史分支保留；本轮未开展该任务实跑 | 任务插件迁移、公开 hill-climb、私有 held-out、能力保持与 Agent 自主闭环 |

共有能力的新增验证：统一配置可启动 Compute worker；driver 与 target 独立；私有 worker Gate relay；原 handle 上的状态刷新和非终态观测错误；错字段在分配前拒绝；源码/权重冻结；异步评测生命周期；配置允许的数值反馈；Monitor 关联；可信插件固定 finalization 与失败清理分开。单个模拟测试、配置 check 或库接口存在均不能代替真实研究验收。

| 适配维度 | 平台共有职责 | 任务配置/插件职责 | 尚需公共改进或验证 |
| --- | --- | --- | --- |
| 启动 | 一个配置入口、明确插件选择、权威快照、Agent worker 生命周期 | 公共材料准备、固定引用、物理环境绑定 | 非共享挂载环境接入与外部用户首跑 |
| 研究循环 | Agent 请求、候选冻结、反馈和最终选择、停止规则 | 改数据/源码/权重、trainer 与方法 | AI4AI 分支 `f01b11c` 新增显式 replay 总额度，装配时间/自主模式而不增加隐藏轮数上限；Windows/Linux 各 101 项检查通过，尚无这两种模式的真实训练验收。已结束的 v3 使用次数模式，因基础设施失败没有完成轮次 |
| 评测 | 异步句柄、能力协商、数字回执、反馈 ACL | GPQA full100、IFEval proxy/Formal、DROP、AIME、AAR 私有协议 | running cancel/live resume、真实 VLM/Agent 库接入 |
| 固定收尾 | 可选 TaskSetup.finalize、保持 Agent 选择、失败报告和独立清理 | AI4AI matched baseline、fresh retrain、checkpoint 规则 | 同一预算账本覆盖所有 Host/层；baseline 生命周期统一 |
| Monitor | session/request/candidate/evaluation 关联；原生 SDK 轨迹释放前导出已有真实 SDK/脚本 driver 验证：2 文件、40 原生记录，worker Stopped 后可读 | 任务专用审计、原始 checkpoint 证据 | 下一次 Gemini 实跑确认留存；字段级安全重放、跨层关联和恢复审计 |
| 权限与恢复 | 基础身份和受控 Compute/评测接口 | 具体环境隔离能力 | 硬 TargetScope、累计预算恢复、多层 RSI 尚未关单 |

主线顺序保持：完成 GPQA 五轮验收 → AI4AI → Gödel → AIME → AAR。细化的权限、恢复、递归和外部可用性仍属于完整目标，未删除或视作完成。

GPQA 分支已同步到共有 worker Python、失败分类和 DSH 会话生命周期修复，并将两个数据依赖检查改为读取 `RSIBENCH_DATA`。当前共有源码与任务分支源码一致；相关 Windows 检查 89 passed/2 skipped（本机无数据），Linux 在现有源任务树上 91 passed/0 skipped。完整 full100 profile 的答案与 100 个源任务的 solve/test 声明逐个一致；源任务树为无 Git 元数据的 staging，记录内容摘要而不虚报版本。证据 `docs/evidence/2026-10-09-gpqa-common-regression.json`。这是无 driver/无 GPU 的合约与源任务回归，不是新训练、full100 推理或最终公共版本验收。此前被跳过的答案文件冒充 weights fixture 已纠正为答案投影测试，真实 weights 必须有 Host checkpoint scorer 的门禁保留。

补充修复：配置入口从冻结 RunIntent 注入循环所有权和停止规则，工作区 inventory 不能切到旧 Host 续提示循环。AI4AI 任务 staging 的所有权投影缺失已在实跑前修正。driver 凭据来源变量通过内部 API_KEY 别名传输，兼容网关保留变量过滤；不向工具继承任意自定义来源变量。GPQA 原生轨迹的历史缺口不能由新 SDK 诊断追溯补造。

AI4AI 分支 `a619cb9` 新增当前配置入口的只读审计，关联冻结权威、Agent Gate 请求/前轮反馈、patch/proxy 回执、DSH 原生请求与 baseline/selected Formal 归档；Windows/Linux 各 105 项相关检查通过。v3 初查时会话仍存活且权威摘要成立，其他最终证据尚未产生；其后发生的真实基础设施失败与操作端中止另记于 `AI4AI_CONFIGURED_V3_INFRASTRUCTURE_REPORT.md`。审计自身不修改运行源码、不发研究请求，也不重启会话；研究推理、固定来源、隔离/原生日志真实性和实际 scheduler 释放仍需分别审查。

后续共有改进 `8f9b99c` 为 EvaluationStatus 增加类型化失败，Broker 只投影类别和可重试布尔值，私有错误正文留在控制侧；Windows/Linux 各 35 项检查通过。AI4AI 分支 `6d43faa` 将 Compute 异常明确映射为 infrastructure/false，相关检查两端各 67 项通过。分类不会触发自动重试或研究指导；已终态的 v4 不热安装该改动，v5 新快照已包含；真实失败反馈和其他第三方库的语义映射仍待验证。

v5 来源为任务分支 `0675dc8`，源码归档摘要 `2f17dd0bff06a8ec2719846140741f09fa885a7cf6b14fdc08abe4fd59522d80`，wheel 摘要 `7a3a1b7c625cb8a72b0c29cd7a4492e2d79a77534515325eb3b9399ce11776d6`。driver 继续 Gemini 3.8 Flash、请求超时 7200 秒，target 独立为 MiniCPM5-2B；Agent 发研究请求，平台 Compute 后端转换调度申请。任务分支启动证据保存的是历史观察，当前 v5 已失败/释放，没有正在运行的研究会话。原始 failure 分类保持 unknown/false。详见 `AI4AI_CONFIGURED_V5_RUNTIME_REPORT.md` 和 `docs/evidence/2026-10-09-ai4ai-v5-runtime-failure.json`。

环境接入修复的当前证据：共有代码 Windows 82 passed/1 skipped、Linux 83 passed；同一后端实际按镜像使用 ROLL conda Python 和 Agent image 系统 Python。断网 ROLL 子进程的 namespace 与可信父进程不同，外网路由不可达，capabilities=0、NoNewPrivs=1、凭据边界通过。namespace 以受控 invocation 为单位，不能据此宣称长期本地 TCP 环境、CUDA 或完整不可信代码隔离已验收。见 `docs/evidence/2026-10-09-controlled-worker-environment.json`。固定 setup 分类改动在任务分支 Windows/Linux 各 70 项检查通过；这不会自动重跑，也不改写已终态 v5 的错误记录。
