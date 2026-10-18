# 2026-10-18 自我迭代：权重与harness接入主路径，运行内自动换代

目的：让Agent改进驱动它自身的部分，并走 `rsiplat.run_config` 主路径；去掉旧代码中的
stub。任务选GPQA Diamond（rsibench包）：既有权重候选与LlamaFactory训练，也能用真实
DSH会话给harness评分。模型为MiniCPM5-2B。

## 设计

run config顶层 `self_iteration` 段选择迭代对象，其余段不变：

| `subject` | 本代 | Agent的候选 | 晋升后 |
| --- | --- | --- | --- |
| `driver_weights` | 托管vLLM（`driver_service: managed-vllm`）启动时部署本代模型，接为Agent的Driver | 训练本代模型得到的checkpoint | 下一代的Driver服务该checkpoint |
| `harness` | 本代harness（`AGENTS.md` + `skills/*.md`）写入Agent自己的DSH profile；Driver为托管模型或外部端点 | 改写后的harness，由本代Driver驱动的真实DSH会话在GPQA上评分 | 下一代Agent的profile |

- **代际在一次运行内自动推进**（`generations`，`fea67a0`）。控制器在
  `<run_dir>/generations/gen<k>` 依次运行各代，每代是完整的Agent会话，有自己的
  final评测与晋升。第k+1代以第k代为parent重新载入同一份配置，所以 `{self_model}` /
  `{self_harness}` 自动指向晋升产物。达到上限或某代未晋升即停止，记录在
  `<run_dir>/control/self_iteration/chain.json`。不需要手动启动下一代；
  `--parent-run` 只用于从已结束运行的某一代接着跑。
- **晋升**：`never`、`after_final`（选中候选在final上超过 `reference` 的 `metric`
  多于 `min_delta`），以及 `always`（任何完成final的选中候选，用于验证链路，仍记录增益）。
- **校验**：晋升产物按记录的摘要复核；托管Driver必须实际加载本代模型
  （`served_model().weight_dir`），并在GenerationRegistry中标记served与harness attached。
- **stub已从产品代码移除**（`afec359`）：StubHarness、stub计算后端、self-boot路径、
  surface-only模式与stub冒烟脚本。测试使用测试专用替身。

## 运行中发现并修复的问题

| 提交 | 现象 | 修复 |
| --- | --- | --- |
| `8a246de` | harness评测会话全部报错 | local_serve无key时用占位bearer；首个会话串行；会话全失败时评测失败而非计0分 |
| `bd77507` | 候选路径不存在时报错含糊，且已消耗attempt_id | 先校验路径（相对工作区根），再占用id |
| `9cfb8e1` | LlamaFactory `KeyError 'file_name'` 在租GPU之后才暴露 | 租约前检查dataset_info条目、格式、列映射与首条记录 |
| `718c1ac` | harness自改需要外部Driver验证 | 本代可用外部端点；harness评测经Host计量proxy访问，proxy凭据经文件传入 |
| `26a451f` | final评测选中的checkpoint时未带交接溯源，权重评测拒绝（"training artifact provenance is missing"） | 选中候选的执行上下文带上Broker记录的交接溯源 |
| `639e18e` | final评测把参照模型当普通候选，再次要求训练溯源 | 参照按参照评测：Broker冻结副本、purpose `reference` |
| `5aed2a0` | gen1对话涨到约98k输入token时vLLM返回400（输入+预留32768输出超过131072窗口），会话中断 | DSH的contextWindow设为窗口减输出额度，提前压缩 |

每次修复后全量测试通过（最终2381 passed，13 skipped），agent-runner wheel已重建。

## 运行结果

运行使用推送GitHub前的提交（与推送版本只差CI配置一行），快照目录按原提交号命名：`5aed2a0` 对应
`platform-snapshot-15a3a48`，`fea67a0` 对应 `platform-snapshot-77ccdcc`。

### 权重：`self-weights-chain-auto-20261017d`（`5aed2a0`）

配置 `self_weights_gpqa_chain.json`：预置一轮训练数据，`always` 晋升，2代。
目的是验证代际链路，分数不代表研究质量。

| 代 | 驱动模型 | 选中checkpoint（final） | 本代模型（final） | 晋升产物 |
| --- | --- | --- | --- | --- |
| gen0 | MiniCPM5-2B `d2e0fad9…` | 0.38 | 0.37 | `0695ae19…` |
| gen1 | `0695ae19…`（gen0训出） | 0.39 | 0.38 | `72f8a05b…` |

- **gen1自动开始**：控制器在gen0结束后自动开始gen1。托管vLLM部署 `0695ae19…`，
  校验加载的确为该模型后接为Driver（`self_iteration_driver_attached`），gen1的Agent
  再训练这个驱动自己的模型。
- **结束**：`stop: max_generations`。两代的rjob作业均已释放。
- **前几次运行的停止点**：`-auto`、`-b`、`-c` 分别停在上表 `26a451f`、`639e18e`、`5aed2a0`
  对应的问题处。每次都如实记录为未晋升或失败，没有继续往下跑。

### harness：`self-harness-auto-20261017`（`fea67a0`，外部Driver glm-5.3-flash）

配置 `self_harness_gpqa.json`：`after_final` 晋升（选中harness须超过本代harness），3代。

gen0（初始harness `examples/self_iteration/gpqa_harness_gen0`），每次评分为100题、每题一个真实DSH会话：

| 评分 | accuracy | invalid |
| --- | --- | --- |
| 本代harness（参照请求） | 0.83 | 0.12 |
| 候选round-1 | 0.82 | 0.16 |
| 候选round-2 | 0.84 | 0.13 |
| 候选round-3 | 0.84 | 0.12 |
| **final**：本代harness | 0.82 | 0.14 |
| **final**：选中round-2 | 0.85 | 0.11 |

- **晋升**：final上选中的round-2超过本代harness 0.03，按 `after_final` 晋升
  （`66fc9ad6…`）。
- **改动内容**：Agent把 `AGENTS.md` 从三条通用规则改成GPQA专用的解题协议：
  先求解再对选项、逐项排除、校验单位与数量级、用python算数且限制工具调用、
  严格的 `FINAL: X` 格式。同时细化了 `skills/multiple-choice.md`。
- **gen1自动开始**：控制器自动开始gen1，晋升的harness写入新Agent的profile，
  也作为gen1的参照 `generation_harness`。
- **噪声**：同一参照两次评分为0.83与0.82，差值与增益同量级，单次0.03的增益不足以说明显著提升。

gen1（gen0晋升的harness，同一Driver）：

| 评分 | accuracy | invalid |
| --- | --- | --- |
| 候选round-1 | 0.83 | — |
| 候选round-2 | 0.84 | — |
| 候选round-3 | 0.81 | — |
| **final**：本代harness | 0.85 | 0.12 |
| **final**：选中候选 | 0.85 | 0.13 |

- **未晋升**：final上选中候选与本代harness同为0.85，未超过 `min_delta`，链按
  `not_promoted` 停止（`chain.json`: stop `not_promoted`），共2代，无需人工介入。
- 结论：gen0→gen1 的自动迭代链路完整；gen0 的改动在第二次评分中保持（0.85），
  gen1 的再次修改没有带来可测的提升，变化都在同一参照约 ±0.01–0.02 的噪声内。

## 待办

- 清理（由用户执行）：旧运行目录与 `platform-snapshot-*`、`/var/tmp` 下的测试目录。
- 推送GitHub前需确认。
