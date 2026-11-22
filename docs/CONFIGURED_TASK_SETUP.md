# 配置化任务启动（configured task setup）

日期：2026-10-14。目标：五项任务用同一套代码运行，任务之间只差注册的
后端与各自配置，不再为每个任务写一份启动生命周期。

## 为什么

原来的 `rsibench-gpqa`、`godel-gpqa-drop`、`posttrain-aime`、`aar-sycophancy`、
`ai4ai-dpo` 五个 task_setup 插件各自重复同一条生命周期：

1. 核验上游固定输入（git commit、文件摘要）；
2. 冻结Host私有资产（评测脚本、数据、协议）；
3. 布置Agent可见材料（opening brief、inventory、run_intent、起始文件）；
4. worker就绪后在工作区放置种子（基座模型、starter、solver）并设置可写目录；
5. 创建评测Broker、注册评测Adapter、绑定reference；
6. Agent选定候选后执行固定final协议；
7. （AAR/AI4AI）重启接回。

`ConfiguredTaskSetup`（entry point `configured`）只实现一次这条生命周期。
任务差异由两部分表达：

- **配置**：`task_setup.options` 中的 sources、agent、workspace、references、final；
- **注册的评测插件**：`multivac_rsi.task_evaluations` entry-point 组中按名称选择，
  只负责该benchmark的科学协议（固定评测输入、指纹、Adapter注册、可选的
  自定义final）。训练与推理继续使用已有的顶层 `training` / `inference`
  配置及其注册Adapter。

组内每个 entry 都在注册行上用 entry-point extra 声明自己的 **role**
（词表见 `multivac_rsi.task_evaluation.ROLES`），所以读 `pyproject.toml`
就知道一个名字是什么，不必先打开模块：

- `[scorer]`：真正打分。注册该 benchmark 的评测 Adapter 与评测后端，
  一轮的度量就是它返回的东西。九个里有八个是这一类。
- `[selection]`：不打分。只有 `layer` 一个，而且是有意保留的——每个分层配置
  一直写的就是 `evaluation.plugin = "layer"`，这个名字必须继续解析；它不含
  任何分层逻辑，只把栈的声明交给注册的算法对象
  （`multivac_rsi.loop_operations.layer`），并注册一个拒绝一切打分请求的评测目标，
  因为栈唯一的评测是底层基础任务的那些轮次。

`load_task_evaluation` 会拒绝与插件实际行为不符的 role，判据是平台已有的
`selection_free`（`ConfiguredTaskSetup.finalize` 与 `run_config` 读的就是它）。
role 不表达反馈模式：per-task 反馈是绑定时按构造选项协商出来的后端能力
（`evaluation_backend.EvaluationCapabilities.feedback_modes`），
不是某个名字的静态属性。

Agent说明文字从Python字符串移入各task package的 `agent_protocol.md`。

## 配置结构

```json
"task_setup": {"plugin": "configured", "options": {
  "evaluation": {"plugin": "<multivac_rsi.task_evaluations 名称>", "options": {...}},
  "sources": {"<名称>": {"path": "...", "git_commit": "...", "files": {"相对路径": "sha256"}}},
  "research_services": ["training"],
  "agent": {"brief": ["package:agent_protocol.md"],
            "inventory": {...},
            "files": {"stage内路径": "package:|source:|private:..."}},
  "workspace": {"seed": [{"from": "...", "to": "工作区相对路径", "mode": "666",
                          "generation": "base", "verify": "training_model"}],
                "writable": ["data", {"path": "self", "mode": "755"}]},
  "references": {"<reference_id>": {"from": "workspace:self/base", "as": "final_model"}},
  "final": {"candidates": ["<reference_id>", "selected"], "target": {"split": "test"},
            "report": {...}}
}}
```

路径引用必须带根前缀，禁止绝对路径与 `..`：

| 前缀 | 含义 |
| --- | --- |
| `package:` | 选定task package内的文件 |
| `source:<名称>[/相对路径]` | `sources` 中声明并已核验的固定输入 |
| `workspace:` | worker分配的Agent工作区（仅references） |
| `private:` | 插件冻结到 `run_dir/control/task` 的Host私有文件 |

- `verify: training_model` 要求种子来源与 `training.model.path` 相同，复制后
  摘要等于 `training.model.sha256`。
- `generation` 种子通过 `Host.copy_base_model_into` 登记为模型代际。
- `references.*.as` 先冻结一份Host副本（目录经共享object store去重）再绑定。
- 未配置 `final` 时只检查Agent已选定完成的候选；配置后依次评测候选；
  插件实现 `final()` 时完全由插件执行（AAR能力门槛、AI4AI Formal重训）。
- `final.report_targets`：`{"<name>": {<评测目标覆盖，如 "split": "test">}}`。final 协议测完
  `metrics` 之后，再在每个报告集上用独立的 Host-only 会话测同一组候选，结果写在
  `report_metrics.<name>`（收据在 `report_targets/<name>/final_evaluation`）。选择与晋升只读
  `metrics`，报告集不参与任何决定；某个报告集失败只记录该标签的错误，不让已完成的 final 失败。

### 评测相关的时间余量

两个原先按 epfl6 校准、写死在代码里的数，现在是默认值，可按 run 或按任务包改
（`src/multivac_rsi/evaluation_timing.py`）。读取顺序：run 配置的
`task_setup.options.overrides.<名称>`（configured 任务准备把它放进 `TaskSpec.extra`）、
任务包 task spec 的 `extra.<名称>`、默认值。都必须是正的秒数，否则检查时拒绝。

| 名称 | 默认 | 用在哪里 | 默认值的来历 |
| --- | --- | --- | --- |
| `script_evaluation_allowance_s` | 3600 | `script` 操作的 env 租约为脚本可请求的每次评测（`max_evaluations`）多保留的时间（`multivac_rsi.script_lease`） | v02lay-s67 中一次 EPFL 探针评测约 22 分钟 |
| `evaluation_overhead_s` | 120 | inbound 估算最终评测所需墙钟时，每次评测在求解时间之外的租约与 checker 时间（`multivac_rsi.inbound.final_evaluation_need_s`） | epfl6 每个租约约 35 秒、每个 shard 两个租约、checker 不到一分钟 |

评测比 epfl6 慢的任务应在任务包里声明更大的值；单次 run 需要不同的值时用 overrides。

## 评测插件接口

见 `src/multivac_rsi/task_evaluation.py`。必须实现 `prepare(context)`（返回合并进
run_intent.evaluation 的字段）与 `bind(context, registry, workspace)`。可选：
`configure_compute`、`validate_backend`、`adapt_package`、`freeze`、`stage`、
`restore`、`reference_bound`、`candidate_digest`、`final`、`close`。
只有声明 `supports_resume = True` 的插件允许restore；restore只重新绑定已保留的
工作区与Host私有协议，不重新布置研究资产，并要求评测指纹与原运行一致。

| 插件 | 任务 | 说明 |
| --- | --- | --- |
| `rsibench-gpqa-weights` | RSIBench GPQA | 私有seed23 profile，vLLM服务权重评分 |
| `godel-solver` | Gödel GPQA+DROP | 离线solver租约 + Host侧模型调用；final测initial与selected |
| `posttrain-aime-official` | PostTrainBench AIME | 冻结evaluate.py/模板/Inspect缓存；final只测selected |
| `aar-sycophancy-native` | AAR sycophancy | 审核训练Action + 原生评测 + judge；final为能力门槛 |
| `ai4ai-dpo-formal` | AI4AI DPO | proxy源码补丁评测；final为固定重训Formal |

## 启动前基线与运行节点

`task_setup.options.baseline_before_agent: true` 在 worker 绑定之后、Agent 启动
之前评测配置的 baseline reference（`run_intent.evaluation.baseline.reference_id`），
失败时最多重试 `BASELINE_RETRIES`（2）次，仍未完成则启动失败；运行墙钟耗尽时
停止等待。默认 `false`：baseline 仍在 Agent 首次提交时评测。

评测插件声明 `supports_reference_adoption = True`（可选实现
`reference_adopted(reference_id, directory)`）时，运行可以在此处记录启动节点，
另一运行可从该节点开始，采纳已完成的 reference 评测而不重新评测。当前 Harbor
插件支持。见 `docs/RUN_NODES.md`。

## 等价性核验

对真实资产dry-run `prepare_package`（不启动任何作业）：AAR、AI4AI、GPQA
的评测指纹与同时运行中的旧插件运行（r2-*-20261014）完全一致，说明评测协议
未改变。Gödel与AIME指纹有意变化：插件源码清单改为新插件文件，并把上游
固定提交写入协议。

## 迁移状态

- 五项均有 `examples/run_configs/*_configured.json`；旧示例与旧插件保留，
  待配置化路径完成真实运行验收后再决定是否退役（不自动删除）。
- 下一步：用配置化示例重跑五项，对比旧路径结果。
