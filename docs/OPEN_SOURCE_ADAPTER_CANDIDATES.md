# 开源库候选与首批适配选择（2026-10-12）

状态：用户已选定首批LlamaFactory + vLLM + lm-evaluation-harness；三类环境的
固定镜像和依赖回执已通过远端镜像准备与CLI检查，但尚未验证目标模型，也尚未
完成训练→推理→评测组合。训练/评测公共接口与CPU协议适配已有初版，五任务
研究实跑继续暂停；镜像证据见 FRAMEWORK_IMAGE_PREPARATION.md。
读取官方仓库、README与依赖声明；下面接入成本是根据接口形态的工程判断，
不是实测。检查的main/master快照不作为建议安装版本；选定后选择稳定版本并锁定
提交和镜像digest。没有认证当前MiniCPM checkpoint或集群驱动的兼容性。

## 平台如何提供训练、推理和评测

这三类能力都应由配置选择适配器，再绑定环境镜像、资源、输入输出契约和预算。
镜像封装依赖；适配器转换请求、管理执行生命周期、核验产物并记录Monitor。
不把上游训练/评测库安装进Kernel，不把任务名、模型名或集群名写成Kernel分支。

Agent决定改什么、何时训练/推理、如何根据反馈继续以及选择哪个候选；Host
执行配置装配、权限和资源边界。Agent通过统一能力使用开放的环境，不拿到rjob
管理工具或凭据。公开自测镜像可给Agent；私有固定评测镜像与材料由Host持有。
一个库可以服务Driver或Target，但模型身份、资源和预算各自绑定。

训练请求应携带model/data/recipe引用与配置；结果包含checkpoint制品、摘要、
实际用量及状态。推理请求绑定模型或endpoint、解码配置和输入；结果包含生成
输出与实际用量，serve模式还管理健康、切换和释放。评测请求绑定固定协议与
候选身份，输出经过验证的指标回执。额外库特性留在有版本的插件配置中，并在
执行前校验，不能静默忽略无法支持的参数。恢复、取消等能力需声明和测试，不能
假设每个库支持。

当前评测已有公共生命周期与一致性测试；公共TrainingAdapter及其LlamaFactory插件
已实现并做CPU协议检查，五任务训练执行仍有TaskSetup/TaskAction路径待收敛。
Serving已有接口，尚无完整库接入验收。Host侧离线镜像准备与摘要回执校验已实现，
尚未实际构建首批三库镜像或通过三库组合验收，见
[FRAMEWORK_IMAGE_PREPARATION.md](FRAMEWORK_IMAGE_PREPARATION.md)。

## 训练候选

| 库 | 适合什么 | 环境与适配重点 | 建议位置 |
| --- | --- | --- | --- |
| [LlamaFactory](https://github.com/hiyouga/LlamaFactory) | 配置式SFT、DPO、LoRA/全参 | 当前声明Python>=3.11、Torch>=2.4；Transformers/Datasets/PEFT都有约束。有Docker入口。需转换数据配置、导出/合并权重并核验MiniCPM具体版本 | 首批配置式训练候选，预计成本中 |
| [TRL](https://github.com/huggingface/trl) | SFT/DPO/GRPO及自定义trainer研究 | 当前Python>=3.11、Accelerate>=1.4、Datasets>=4.7、Transformers>=4.56.2；可选依赖随算法不同。需提供worker入口与稳定recipe协议 | 首批灵活训练候选，预计成本中 |
| [ROLL](https://github.com/alibaba/ROLL) | SFT/DPO、分布式RL与rollout | setup声明Python>=3.10，未在该文件完整声明执行依赖，须查算法对应安装材料。已有ROLL_0722镜像可候选，内容/digest未核验 | 若优先复用已有环境，可先做镜像兼容检查；分布式适配预计成本高 |
| [verl](https://github.com/verl-project/verl) | PPO/GRPO及分布式训练/生成 | 当前Python>=3.10,<3.13、Ray及训练/生成后端组合；不同安装入口约束并不完全相同。必须选定一条安装路径和后端组合 | 后续RL扩展候选，预计成本高 |

LlamaFactory与当前TRL快照对Datasets的约束存在冲突：前者<=4.0，后者>=4.7。
这证明需要独立环境，不代表两种适配器不能在同一平台并存。已有镜像的日期也
不能证明它兼容当前上游main；应固定兼容版本而非追随latest。

## 推理候选

| 库 | 适合什么 | 环境与适配重点 | 建议位置 |
| --- | --- | --- | --- |
| [vLLM](https://github.com/vllm-project/vllm) | 本地批量生成和API serving | 当前Python>=3.11,<3.15；Torch/CUDA/算子组合需锁定。统一模型加载、health、endpoint、生成、stop与用量；核验权重和chat template | 首批候选，预计成本中 |
| [SGLang](https://github.com/sgl-project/sglang) | LLM/VLM serving、复杂生成工作负载 | 官方提供Docker；Python依赖位于python/pyproject.toml。当前Torch和Transformers严格固定，不能直接叠加到旧训练镜像 | 同等备选，预计成本中 |

两者都需要验证具体MiniCPM架构、量化/LoRA格式、GPU型号和驱动。接口看起来
兼容OpenAI API不能证明工具调用格式、取消或模型切换能力兼容。

## 评测候选

| 库 | 适合什么 | 环境与适配重点 | 建议位置 |
| --- | --- | --- | --- |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | LLM固定benchmark；HF或服务端模型 | Python>=3.10；HF/vLLM/math等extras按协议选择。任务配置、样本集合、prompt、解码、答案提取和结果字段需冻结 | 首批LLM评测候选，预计成本低至中 |
| [EvalScope](https://github.com/modelscope/evalscope) | LLM、多模态、Agent和性能评测 | Python>=3.10；framework与vlmeval/sandbox等可选依赖分离。多轮AgentLoop只能用于评测被测Agent，不得替代平台研究外循环 | 综合首批候选，预计成本中；复杂沙箱任务成本高 |
| [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai) | 工具使用、多轮对话、模型裁判、自定义评测 | Python>=3.10；Python核心依赖与sandbox环境分开。需绑定被测solver/模型、scorer与评测日志，避免混淆研究Agent和被测Agent | 首批Agent/自定义评测候选，预计成本中 |
| [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) | 图像/视频等VLM benchmark | Torch/Transformers/OpenCV等；README明确不同模型要求不同Transformers版本，setup的Python最低版本不能作完整兼容依据 | VLM扩展候选，预计成本中至高 |

接入现成库仍必须保留五项任务的固定评测语义。库中的同名GPQA/AIME任务未必
等同指定样本、答案提取、采样和计分协议；有差异则由自定义评测插件保留原协议，
不能换个任务名就宣称复现通过。

## 给用户的首批选择

- 配置式最小组合：LlamaFactory + vLLM + lm-evaluation-harness。
- 综合能力组合：LlamaFactory或TRL + vLLM或SGLang + EvalScope。
- Agent评测覆盖：在以上选定组合后加入Inspect AI。
- 复用现有环境：先检查ROLL_0722，再决定是否以ROLL作为首个训练插件；不预先
  认定旧镜像支持目标模型和算法。

建议每类先选一个，逐个适配。VLM和分布式RL候选保留到对应需求验证阶段，避免
一次拉入所有依赖。用户也可指定其他库；Kernel契约不以这张列表作为固定枚举。

## 选定后的测试顺序

1. 固定版本、镜像digest、依赖和能力清单，核验目标模型与数据契约。
2. 在独立运行目录验证最小实际训练，核验checkpoint、日志、状态和用量。
3. 由选定推理库加载该产物，验证批量输出或serve生命周期与模型身份。
4. 评测插件通过公共一致性测试，再验证固定样本和真实指标回执。
5. 验证Agent根据反馈自主修改并再次提交，Host不生成研究决策。
6. 在五项任务中验证配置/任务插件差异，报告协议通过与分数变化各自的证据。

截至2026-10-12已完成前三库的镜像准备和独立小模型联通；尚未通过统一配置的
Agent自主运行、生产Backend恢复及五任务固定协议验收。后续研究实跑保持暂停，
验收证据和门槛见[镜像准备记录](FRAMEWORK_IMAGE_PREPARATION.md)。

## 调研证据

官方源码快照、README和依赖声明保存于本机
`D:/test_for_skill/artifacts/rsi-library-candidates-20261012/`，每个库的
`evidence.json`记录完整提交号与原始GitHub文件链接。根目录index记录初次采集，
后补的SGLang与EvalScope依赖链接以各库evidence.json为准。404表示该入口文件
不存在，不表示整个库缺少依赖。所有候选仅下载了调研文本，没有安装或执行。
