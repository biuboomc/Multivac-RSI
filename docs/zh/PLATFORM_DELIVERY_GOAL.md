# 平台总目标与交付验收

更新：2026-10-12。本文说明目标；未勾选项不代表已有完整实现。

交付一套外部研究者可以使用的开放式 RSI 研究平台。用户在启动前通过配置选择任务目标、可修改对象、Driver、算力、环境、评测、预算和停止规则；Agent 自主研究与迭代。平台提供可靠执行、权限边界和可重放证据。

## 责任与模块

| 模块 | 公共职责 | 配置或插件差异 |
| --- | --- | --- |
| Config / Task Package | 校验和冻结权威配置，投影 Agent 可见目标 | 数据、研究对象、权限、指标和停止条件 |
| Agent Runtime / Driver | 工具会话、自主续轮、明确选择与停止 | 远程 API、本地 serve、提示词与工具环境 |
| Compute / Environment | 能力协商、申请、执行、等待、释放和回执 | 用户物理环境、集群、容器、资源接口 |
| Evaluation | 候选评测、异步状态、固定协议、反馈投影和回执 | 自定义评测，以及 LLM / VLM / Agent 开源评测库 |
| Training | 训练请求、能力协商、作业状态、产物与用量回执 | 已有训练插件、配置化Agent提交/观察和归属核验后的评测提交；恢复及真实库/模型验收仍待完成 |
| Inference / Serving | 批量推理或服务部署、健康检查、调用和释放 | 已有InferenceAdapter/vLLM文本batch的配置装配、Agent提交/观察与已完成训练模型选择；serve统一装配、恢复和实际验收仍待完成 |
| Artifact / Candidate | 冻结候选、摘要、父版本与来源 | 数据、solver、权重或其他研究产物 |
| Boundary / Budget | 限制可读可写范围、操作与累计资源用量 | 用户授权范围与后端隔离能力 |
| Monitor / Recovery | 记录轨迹、资源、反馈、版本链和当前状态恢复 | 可见字段、保留策略与重放权限 |
| Recursive RSI | 多层 worker、层间轨迹投影和共享边界 | 配置层数、各层对象、预算及停止规则 |

Driver 和被训练/评测的 Target 独立。Agent 决定修改什么、如何修改、是否继续及选择哪个候选；Host 只执行已授权请求和启动前确定的固定协议。Agent 不直接持有集群管理凭据。配置不能替代隔离：后端不满足要求时必须明确拒绝。

公共机制中不按 GPQA、MiniCPM、ROLL、rjob 或服务商名称决定研究行为。第三方库命令、环境与结果解析属于插件。算力与评测提供可比较的配置、能力、生命周期和回执契约。

需要强制使用受控服务的资源角色可通过TaskSpec.extra.service_only_roles限制
直接Agent申请；它与已有服务资源访问隔离配合，不替代物理隔离。五任务当前
执行路径与公共接口迁移差距见[FIVE_TASK_PUBLIC_INTERFACE_MIGRATION.md](FIVE_TASK_PUBLIC_INTERFACE_MIGRATION.md)。

## 五项验证任务

| 任务 | 验证路径 |
| --- | --- |
| RSIBench GPQA Diamond | Agent 修改/合成数据 → 训练 MiniCPM → 训后权重全量 seed23_random_100 |
| Gödel GPQA+DROP | Agent 自改 solver 代码 → 固定评测，不套 MiniCPM |
| PostTrainBench AIME 2025 | post-train MiniCPM → final_model → 固定 AIME 30 题 |
| AI4AI Formal | 训练/修改 MiniCPM → 固定 Formal 指标关单 |
| Anthropic AAR | 已选择的 sycophancy 研究任务 → 审核后的训练操作 → 固定原生评测 |

允许模型与训练框架适配，报告必须说明变化。指标提升与平台验收分别报告。历史分数不能证明当前统一运行时通过。

## 当前进度与实施顺序

1. 已删除旧 Host 研究循环、旧 policy 和旧格式兼容。继续收敛公共插件接口、配置装配与文档；不部署或实跑。
2. 完成可配置评测与 Agent 自主闭环的公共路径。五项任务已有标准启动示例，且通过结构与插件参数检查；继续核验资产、环境、请求上界及运行时装配。缺少依据时明确记录，不能填假值。

   当前已落实Agent明确选择候选、次数上限后的自主收尾、深度冻结评测配置和
   统一回执身份/指标验证；这些是公共代码与本地协议检查结果，不替代真实研究验收。
   评测现可显式配置Compute执行：冻结输入/源码传输、worker评分、回执验证、
   释放及用量恢复已通过本地CPU检查。实际镜像和远端隔离仍未验收，训练和
   推理的真实库/模型验收仍需继续实现。训练现已有公共同步计划执行与LlamaFactory
   SFT/DPO全参插件的CPU协议检查；2026-10-12新增独立三库小模型实跑，尚未通过
   平台Agent配置入口和五任务协议验收。
   TrainingRecipePolicy已把默认recipe与可修改字段绑定为可执行权限，按字段路径
   编译改动并记入计划。Agent现可通过train CLI提交、观察训练，启动配置绑定
   模型来源、数据目录和recipe修改权限；可显式选择已完成训练产物发起固定
   评测，保留来源、预算与Monitor验证。本地脚本已验证两轮及明确最终选择，
   真实Agent/模型、恢复和完整后端隔离仍待实现或验收。
   vLLM文本batch插件已复用INFER资源服务，验证冻结输入、版本、输出对齐和
   用量的CPU协议；Agent推理入口和训练产物到推理的身份交接已通过CLI检查。
   推理失败用量投影已补齐，按请求隔离回执并记录Monitor资源事件；
   恢复、serve、多模态及真实模型加载仍未验收。
   训练/推理已保存执行前的私有作业清单，绑定请求、输入、计划/模型与启动
   授权；已支持封存终态、候选及预算证据的正式native联合恢复。
   运行中作业接回已通过RunResume的显式tracked模式接入正式入口，
   CPU联合协议验证原训练/推理收集、Agent反馈与最终选择；生产Backend接回、
   动态注入环境迁移及受管Driver重建仍未验收或开放。恢复契约见
   RESEARCH_OPERATION_RECOVERY.md。
   配置factory已保留并恢复启动模型/资源身份，评测交接持久化意图并核对
   Broker原attempt；正式native启动前联合预检查已接入，CPU协议检查通过。
3. 用户恢复实跑后，先验证真实 Agent 根据评测反馈自主完成至少两轮，再验证五项固定协议；各运行保存独立目录与冻结配置。
4. 补全权限隔离、异步恢复、累计预算及资源释放验收，扩展开源评测库的真实接入覆盖。
5. 验证配置 N 层 RSI：每层独立 worker，Monitor 向上一层提供授权轨迹重放；不扩大子层权限或预算。
6. 以外部用户首次使用验收文档、安装、示例和自定义插件接入。

## 库选择与适配顺序（2026-10-12，用户要求）

先完成当前检查整理，再把候选开源库、依赖/镜像、接入成本和能力差异交给用户
选择；选定后才进行首批测试适配。不默认把所有候选接入，不自行选库后直接实跑。
这个阶段顺序不恢复已暂停的实验。

用户已选首批LlamaFactory + vLLM + lm-evaluation-harness。三类环境的固定镜像
已在control-host上按配置准备并取得回执；训练/推理/评测模型联通尚未验收，五项
复现继续暂停。本地lm-eval协议检查和镜像CLI检查均不能作为三库组合或五项复现
验收。具体证据与剩余门槛见[镜像准备记录](FRAMEWORK_IMAGE_PREPARATION.md)。

训练和推理也按配置选择插件，镜像作为不可变运行环境绑定。训练插件负责库
入口、数据/recipe/模型契约、执行生命周期和checkpoint回执；推理插件负责批量
推理或serve、模型/endpoint身份、解码、健康和释放。Agent在授权范围内决定研究
修改与执行请求；Host负责配置装配、资源和边界。镜像本身不能代替这些契约。

Agent可使用配置开放的训练、推理和公开自测环境；私有固定评测环境仍由Host
持有，只提供允许的评测反馈。Agent无需持有rjob等集群管理工具或凭据。同一
推理库可服务Driver或Target，两者身份、资源与预算必须分别绑定，不自动互换。

首批测试适配依次验证镜像/版本、模型和数据兼容性、最小实际训练及权重产物、
推理加载、固定评测回执，然后验证Agent自主重跑。先验证平台与协议，不把指标
提升当作接口接入条件。现有五任务训练仍主要由TaskSetup/TaskAction承载；
GPQA已迁移公共训练配置及服务入口，并通过明确CPU替身的完整五轮用例；
PostTrainBench亦已迁移通用Python方法bundle，保留代码/方法修改与固定起点，
并通过CPU反馈和最终协议用例。真实模型/库/镜像身份尚待填入与验证。
AI4AI/AAR的执行接口仍需收敛；Gödel保持代码候选评测，不套用模型训练。
已有Serving接口也不等于任意推理库已接入验证。

预备候选（只读取官方仓库/README，未安装、构建或测试）：

| 类别 | 候选 | 选择依据 |
| --- | --- | --- |
| SFT / DPO | [LlamaFactory](https://github.com/hiyouga/LlamaFactory)、[TRL](https://github.com/huggingface/trl) | 前者偏配置式训练，后者偏Python trainer组合与自定义研究 |
| RL / rollout | [verl](https://github.com/verl-project/verl)、[ROLL](https://github.com/alibaba/ROLL) | 分布式RL训练/生成；接入依赖与资源编排更复杂 |
| 推理 / serving | [vLLM](https://github.com/vllm-project/vllm)、[SGLang](https://github.com/sgl-project/sglang) | 服务与批量生成；具体模型及硬件支持需实测 |
| LLM / 综合评测 | [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)、[EvalScope](https://github.com/modelscope/evalscope) | 文本benchmark或多类型评测/性能测试 |
| Agent / VLM评测 | [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai)、[VLMEvalKit](https://github.com/open-compass/VLMEvalKit) | 工具/多轮评测或专门的VLM benchmark |

候选列表不是兼容认证。MiniCPM、目标数据格式、算法、硬件和精确镜像版本要在
选定后核验。现有ROLL_0722镜像可作为环境候选，需检查内容与digest；不因已有
镜像就把平台实现绑定到ROLL。

## 最终完成标准

- [ ] 一个正式入口装配所有任务，无 Host 研究循环或历史格式兼容。
- [ ] 算力、物理环境、自定义与开源评测可以由用户插件接入。
- [ ] 真实 Agent 自主完成反馈驱动的多轮修改、执行、评测和最终选择。
- [ ] 五项任务在同一公共运行时通过各自固定协议验收，差异留在配置/插件。
- [ ] 硬边界、累计预算、恢复、资源释放与 Monitor 有实际证据。
- [ ] 配置多层 RSI 并验证跨层权限与轨迹重放。
- [ ] 外部用户能按文档完成首个任务并接入自定义后端。

完整计划见 [原始工作目标与计划](../superpowers/plans/2026-10-08-platform-work-goals-and-plan.md)；历史状态以其日期解释。
