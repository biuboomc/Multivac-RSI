# 支持任务清单

本页汇总平台所承载的全部任务：智能体在每项任务中交付的候选产物形式、负责打分的评测插件，以及各任务当前的实际运行状态。[README](../../README_zh.md#实证亮点)概括了核心实证研究支柱；支撑这些结论的 AC002 基线数据详见本页及[版本发布说明](RELEASE_NOTES.md)。

## 验收矩阵与实测数据


**无论正向提升还是未产生提升，均如实记录在案。** 下表为截至 2026-11-20 从各运行目录直接读取的 AC002 验收矩阵。符号含义：▲ 在保留测试集（held-out split）上取得提升 · ≈ 处于噪声波动范围内 · ▼ 表现退化 · ⏳ 正在运行 · — 尚未运行。除非另有说明，下表中的每一个 ▲ 均对应单次运行结果。

| 任务 | 改进 Harness | 改进模型权重（Weights） |
|---|---|---|
| 🧪 化学 — AISLE `color_001` | ≈ / ▼ 首个候选赢在**可靠性**（8/8 可行），而非化学配方本身；五代演进链在将逐实例查找表硬编码进候选后，最终在保留集上反而退化了 1.6 | — 27B LoRA 配置已完成校验，尚未运行 |
| 🧪 化学 — AISLE 配色安全（colour-matching safety） | ≈ 第 2 代未获晋升——且保留集聚合指标无法反映全貌：某候选在 8 个保留集实例中的 7 个上均更优，但因 1 个越界样本触发了 120 的重罚分而将均值拉至 22.543，掩盖了其余实例的改进 | — |
| 🧪 化学 — AISLE pKa 预测 | ≈ 第 1 代未获晋升：它在门控评测中落败（7.152 对比 0.113），但在保留集上反而更优（0.416 对比 0.503） | — |
| ∑ 数学 — AIME 2026 | ≈ 智能体保留了第 0 代；所有终评分支均为 40/120；第 0 代自身存在 48 → 40 的波动 | ▼ 重复运行：三个候选得分分别为 0.042 / 0.058 / 0.125，低于基线 0.300 |
| 🖥️ 计算机操作 — OSWorld | ≈ 两轮演进取得 +1/30，但两轮之间的绝对基线分数本身就漂移了 2/30 | — 冒烟运行受阻：权重适配器尚未计算该任务的配对增益（paired gain） |
| 🖥️ 计算机操作 — WildClaw | ≈ 最终保留了参考基线 Harness | — 未规划 |
| 🤖 具身智能 — RoboCasa365 | ≈ 测试集得分 0.1625，对比第 0 代的 0.175 | — 已暂停 |
| 📐 组合优化 — EPFL LUT-6 | ▲ 求解器代码：保留集平均 LUT 比值 `1.926 → 1.401`（单次三层运行，无对照分支）；FlashRSI 为 `1.926 → 1.766` | n/a |
| 🔊 语音 — mu-bench | — 等待音频通道接入 | — |

包括 CPU 求解器任务及 AC001 历史任务在内的逐任务详情，请参阅[支持任务清单](SUPPORTED_TASKS.md)。

## 全部任务一览

μ-Bench MiniCPM-o 4.5 [任务包](../../examples/task_packages/mu_bench_minicpmo45/README.md)现已包含四套双层自由智能体（free-Agent）配置，覆盖从数据到权重（data-to-weights）的训练流程以及两条音频赛道。其中 Tool-Augmented 赛道采用显式适配的原生工具接口；注意当前仅完成了**任务包与接口级校验，并非已跑完的训练或语音实测运行**。上方历史验收矩阵保持不变。网络攻防难度分支（cyber difficulty fork）的移植工作暂缓，等待获取其外部生成流水线源码。


状态列阅读指南：✅ 已在当前发布版本上完成真实运行；⏳ 当前发布版本上的真实运行正在执行或排队中；🟡 拥有历史真实运行记录，但在当前发布版本上的验收尚待完成；⚪ 仅完成了配置静态校验与本地测试。**注意该列仅代表“是否已运行过”，并不等同于“已证明有效”**：任何关于改进效果的判断都必须考察随机种子数量，详见 [AC001 版本发布说明](RELEASE_NOTES.md)。

### 模型训练与后训练（智能体改进目标模型权重）

| 任务 | 来源 | 智能体交付的候选产物 | 评测插件 | 示例配置 | 状态 |
|---|---|---|---|---|---|
| GPQA-Diamond | RSIBench | 后训练权重（MiniCPM5-2B） | `rsibench-gpqa-weights` | `rsibench_gpqa_configured` | 🟡 |
| AIME 2026 | RSIBench (Harbor + terminus-2) | 后训练权重（Qwen3.5-4B-Base） | `harbor-weights` | `rsibench_aime26_configured` | ✅ |
| AIME 2025 | PostTrainBench | `final_model` | `posttrain-aime-official` | `posttrain_aime2025_configured` | 🟡 |
| Sycophancy（迎合度缓解） | Anthropic AAR | 经受审训练动作产出的模型权重 | `aar-sycophancy-native` | `aar_sycophancy_configured` | 🟡 |
| DPO 偏好对齐 | AI4AI | 针对 DPO 训练器的源码补丁 | `ai4ai-dpo-formal` | `ai4ai_dpo_configured` | 🟡 |

### 程序与求解器（智能体改进代码）

| 任务 | 问题描述 | 核心指标 | 评测插件 | 示例配置 | 状态 |
|---|---|---|---|---|---|
| Gödel GPQA + DROP | 改进求解器程序 | GPQA + DROP 准确率 ↑ | `godel-solver` | `godel_gpqa_drop_configured` | 🟡 |
| ROADEF 2020 RTE | 电网检修排程优化 | `mean_gap` ↓ | `solver-checker` | `roadef2020_rte_maintenance_configured` | ⏳ |
| EPFL LUT-6 | 电路 LUT-6 工艺映射优化 | `mean_lut_ratio` ↓ | `solver-checker` | `epfl_lut6_synthesis_configured` | ✅ |
| ROADEF 2026 SR | 分段路由（Segment Routing）流量工程 | `mean_mlu_gap` ↓ | `solver-checker` | `roadef2026_segment_routing_configured` | 🟡 |
| MIPLIB 2017 primal | 混合整数规划（MIP）原始启发式求解 | `mean_primal_gap` ↓ | `solver-checker` | `miplib2017_primal_configured` | 🟡 |
| IEA37 风电场布局 | Borssele 风电场机位布局优化 | `mean_aep_gap` ↓ | `solver-checker` | `iea37_wind_layout_configured` | ✅ |

其中两项任务在 10/27 批次的运行未通过验收：在 ROADEF 2026 SR 运行期间，智能体按命令行匹配清理旧进程时误将自身所在会话一并终止；而 MIPLIB 2017 primal 校验器所使用的 HiGHS 无法直接读取 `.mps.gz` 压缩文件，导致所有实例均被判为不可读，需后续修复任务数据格式或校验器读取逻辑。

全部五项求解器任务的候选产物均为一个 `solver/` 目录：每个评测实例都在全新的离线评测租约中独立运行，校验器则位于另一份独立租约中，二者绝不共享同一执行单元；智能体全程仅能接触开发集（dev split）。详见 [CPU 求解器任务](CPU_SOLVER_TASKS.md)。

### 智能体自身迭代与多层元嵌套栈

| 形态 | 被改进的对象 | 示例配置 | 状态 |
|---|---|---|---|
| 自我迭代：驱动模型权重（Driver weights） | 智能体自身使用的底层模型（受管部署，按代次演进晋升） | `self_weights_gpqa`, `self_weights_gpqa_chain` | 🟡 |
| 自我迭代：Harness | 智能体自身的 Harness（在由同一驱动模型驱动的真实会话上打分） | `self_harness_gpqa` | 🟡 |
| OSWorld 内层 Harness RSI | `target_agent/osworld` 视觉策略，在固定 30 任务剖面上评分 | `self_osworld_harness_smoke` | ⚪ |
| OSWorld 外层 Harness RSI | `outer_rsi_agent/dsh` 指导全新构建器生成 OSWorld 目标 Harness | `self_outer_osworld_harness_smoke` | ⚪ |
| 多层嵌套栈（GPQA） | L1–L3 依次改进下一层的 Harness | `layered_gpqa` | 🟡 |
| 多层嵌套栈（AIME 2026） | 四层嵌套结构 | `layered_aime26` | ✅ |
| 多层嵌套栈（CPU 求解器） | 每项求解器任务各配一套三层嵌套栈 | `layered_<task>` | ✅ |

### 外部算法接入与本地开源库示例

| 示例 | 内容说明 | 状态 |
|---|---|---|
| `examples/algorithm_packages/` | 将 RSIHub 的 `hill_climb` / `hyperagents` 与 FlashRSI 的 OPRO 绑定到统一循环的各个槽位上，每项均产出了单次真实运行结果 | ✅，但**每个算法均为 n=1**，单行之间的分数差异不足以构成算法有效性的统计证据 |
| `src/multivac_rsi/loop_operations/{rsihub,flashrsi}.py` | 将上述两种算法改写为**配置内置算子**（9 阶段拆解 / 单个覆盖三个槽位的 `evolve` 算子），由 `val_epfl6_rsihub` 与 `val_epfl6_flashrsi` 在 EPFL LUT-6 上驱动执行 | ⚪ 机制已跑通；但这些运行**并未**用于证明两种算法本身的优劣，具体数值见 [AC001 版本发布说明](RELEASE_NOTES.md) 第 6 条 |
| `library_arc_cpu` | lm-evaluation-harness ARC Easy，`sshleifer/tiny-gpt2`，本地 CPU 运行 | ⚪ |
| `examples/plugins/user_process` | 用户自定义进程算力插件配合 `json_accuracy` 评测插件 | ⚪ |

同一项任务可自由切换不同智能体：诸如 `--patch agent_claude_code` 与 `--patch agent_codex` 等配置补丁可在不改动任务本身的前提下替换 Harness 与底层驱动（Driver）。智能体的访问权限边界（可申请的角色、推理服务、可见指标、直连 SSH 等）同样由运行配置统一声明，详见[运行级访问策略](RUN_ACCESS_POLICY.md)。
