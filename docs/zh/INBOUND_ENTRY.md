# 入站委派入口：提交配置、查询状态与获取结果

本入口面向运行在平台外部的智能体 Harness。外部 Harness 可将问题拆解为一份运行配置（run config），提交给平台执行，并在运行结束后统一收集单份结果摘要文件与最终候选产物。该入口包含在控制主机上执行的命令如下：

```
python -m multivac_rsi.inbound submit --config FILE|- [--run-id ID] [--patch NAME ...]
                                 [--budget FIELD=VALUE ...] [--deadline SECONDS|ISO8601]
                                 [--check-only] [--site PROFILE]
python -m multivac_rsi.inbound status RUN_ID
python -m multivac_rsi.inbound fetch  RUN_ID DEST_DIR
python -m multivac_rsi.inbound result RUN_DIR [--out FILE]    # 适用于任意运行目录，绝不向其内部写入任何文件
```

每条命令均向标准输出打印一个 JSON 对象。成功时退出码为 `0`，命令被拒绝时退出码为 `1`。

## E1：提交不属于仓库内置示例的外部配置

`submit` 底层调用 `scripts/launch_example.py --config FILE|- RUN_ID`（你也可以直接运行该脚本）。调用方传入的配置会被视同位于代码快照的 `examples/run_configs/` 目录下进行解析；因此，其中的相对路径 `package`、`{config_dir}` 以及 `base_config` 均按照与内置示例完全相同的规则解析。随后，该配置会经历与内置示例一致的完整启动链路：站点绑定（解析 `{site:NAME}` 及各类占位符）、`--check-plugins` 预检、驱动探测以及后台分离式控制器（detached controller）启动。任何在作为内置示例运行时会被拒绝的配置，在此入口同样会被拒绝。

启动记录会在 `launch.json` 旁将原始输入文本保存为 `caller_config.json`。`launch_inputs.json` 会记录对应的 `config_sha256`，而 `multivac_rsi.run_control.clone` 则会基于这份保留下来的原始文本重新发起克隆运行。

### 预算与截止时间：仅允许收紧，不允许放宽

`--budget FIELD=VALUE` 直接使用 `BudgetSpec` 定义的字段名。`--deadline` 可以是距当前时刻的秒数，也可以是 ISO-8601 时间戳。这两项参数都会写入配置的 `task_setup.options.overrides.budget`，并与该次运行原本生效的基准值进行比对。若配置自身已带有覆盖值，则以该覆盖值为基准；否则取任务包 `task_spec.json` 中的预算配置；若仍未定义，则回退至 `BudgetSpec` 的默认值。

- 任何试图调高某项预算字段上限的 `--budget` 参数都会被直接拒绝。
- `--deadline` 会设置 `wall_s = min(current, deadline)`，使该截止时间成为整次运行的总墙钟预算（wall budget）。同时，它会将 `overrides.final_reserve_s` 设为 `max(multivac_rsi.spec.finalization_reserve_s(deadline), final need)`。其中第一项基准值为 30 分钟，但绝不超过截止总时长的四分之一；第二项“终评所需时间（final need）”涵盖会话结束后宿主仍需完成的工作：等待当时仍在运行中的统一门控（`Agent Gate`）评测自然结束，随后依次对每个最终候选进行评测。每次终评在每个分片（shard）上需要执行 `ceil(instances / shards)` 次求解器运行（数据切分规模从站点解析后的数据源读取；若不可读则按 1 次估算），外加 120 秒的租约分配与校验器开销（即 `evaluation_overhead_s`：可通过运行覆盖项或任务包 task spec 的 `extra` 字段替换，详见 `docs/CONFIGURED_TASK_SETUP.md`）。该预留时间上限不超过截止总时长的一半。智能体会话的预算截止时刻比整次运行的截止时刻提前 `final_reserve_s`，从而确保最终评测能够同时在预算和总截止时间内完成。到达会话预算截止时刻仍在执行中的轮次会在该时刻立即终止（CLI 类引擎通过子进程限时机制终止，DSH 通过中断信号终止），而不会等到下一个轮次边界。
- 在固定终评协议（fixed final protocol）执行期间，由宿主发起的租约请求不会因总墙钟时间耗尽而被拒绝（`multivac_rsi.compute.gateway.final_protocol`）：已经启动的保留集（held-out）测量会被允许跑完，且在超过运行墙钟上限后获准放行的每一份租约都会在账本中附带备注 `"admitted past the run wall for the fixed final protocol"`。租约总数上限依然生效，而来自智能体的算力请求依然会被拒绝。因此，当预留时间低于终评实际所需估算值时，系统会发出告警，提示该次运行可能会晚于截止时间结束，而不会直接将其判定为失败。
- 当运行预算在智能体选定候选之前结束了智能体会话（停止原因为 `budget_exhausted`）时，收尾流程（finalization）会自动交接统一门控已测得的最优候选。这一机制与循环截止时间交接（loop-deadline hand-over）完全一致：轨迹中会记录 `budget_handover_designated` 事件；随后运行结果报告 `ok: true`、停止原因为 `budget_handover`，且 `result.json` 中会记录 `acceptance.selected_by: "host_handover"` 以及包含触发源、智能体停止状态和门控得分的 `acceptance.handover`。这两项信息同样源自指派事件本身，因此即便交接后的最终评测随后失败，结果仍会如实报告为一次宿主交接（hand-over），而不会被误记为智能体主动做出的选择。若智能体在预算耗尽前已经主动选定了候选，则按其所选候选直接进行终评测量，停止原因为 `budget_ended_selected`；若操作员关闭研究任务时智能体已完成候选选择，同样按已选候选进行测量，停止原因为 `operator_finished_selected`。当会话在 `on_exhausted: end` 策略下耗尽空闲轮次上限时（默认策略 `escalate` 绝不会因空闲而结束运行）（停止原因为 `plateau`：智能体停止提交新候选，且被判定为空闲的次数达到策略上限），收尾流程同样会交接门控已测得的最优候选，记录 `plateau_handover_designated`，并报告 `ok: true` 与停止原因 `plateau_handover`。上述保留候选选择效力的结束状态均定义在 `task_setups.configured.SELECTION_OUTLIVES_STOPS` 中，与会话自身墙钟耗尽以及（按各自条件触发的）循环墙钟截止时间和评测基础设施状态一并受控。任何不在该集合内的终止状态——即便手头已有选定候选——也不会触发任何保留集测量：因违规行为、安全守卫拦截、程序崩溃或操作员强制硬停止（hard stop）而中断的运行，绝不会产出保留集评测分数。
- 当收紧后的预算扣除配置自身的最终评测所需开销后所剩无几时，`submit` 会在返回结果中附带 `warnings`。
- 下层子运行会继承截止时间约束。当 `multivac_rsi.child_runs` 启动下一层子运行时，会使用相同的预留时间（`ChildLimits.deadline_reserve_s`），将子运行的 `wall_s` 设为 `min(own, parent remaining - reserve)`。若父运行剩余时间仅够覆盖预留时间，则不再启动任何子运行。每条 `child_run_started` 轨迹事件都会记录绑定后的 `wall_s`。该规则适用于所有多层嵌套栈，不仅限于通过入站入口提交的运行。

此外，`submit` 还会在启动记录目录下写入 `inbound_submit.json`，完整保存调用方的原始请求参数与实际收紧后的生效值。

## E2：`control/result.json`（`multivac_rsi.run_result.v1`）

当控制器（`python -m multivac_rsi.run_config`）退出时，无论是正常返回、收到停止信号还是抛出异常，都会写出 `control/result.json`。该文件完全由运行过程中已落盘的既有记录汇总拼装而成，绝不会为此触发任何新的测量操作。

| 字段 | 数据来源与语义说明 |
|---|---|
| `verdict` | `{ok, stop, failure_type?, child_state?, ending?, level}`。对于多层栈，此处取 **L0** 层运行的 `control/monitor_result.json`（`level: "L0"`）。`failure_type` 仅取自 `runtime_failure.json` 中的错误类型。当智能体在未选定任何候选的情况下自行停止会话、且没有其他外部因素结束运行时，`ending` 记录收尾阶段落盘的细化结局（与运行自身的 `stop` 一致）。“自行停止会话”对应 `stop: agent`，或叠加在其上的 `selection_missing`（来自自主循环，或带有 `session_stop: agent` 的运行器）。收尾阶段直接向统一门控实时统计提交计数，而非采信会话报告中的 `completed_attempts`，并将计数记录为 `task_finalization.submissions` = `{submitted, completed, running, failed, refused, unaccounted}`——其中 `refused` 表示在评测启动前即被拒绝（由 Monitor、反作弊或门控策略拦截），`failed` 表示评测已启动但执行失败；门控会将两者持久化区分，因此断点恢复（resume）后依然能够准确辨别。细分结局包括：`agent_stopped_without_candidate`（未提交任何尝试）、`agent_stopped_no_attempt_completed`（有过提交但无一完成；计数与原因字段会明确说明有多少次被拒绝、失败或仍在运行——这本身并不等同于评测链路损坏）、`agent_stopped_without_selecting`（已有尝试完成评测，但未做最终选择；若有仍在运行的尝试会单独注明）。宿主的显式可选兜底指派（`unselected_fallback: best_scored`）会记录 `fallback.trigger: unselected_fallback`（2026-11-19 之前的运行在此处记录的是 `agent_stopped_without_selecting`）。读取端绝不自行臆测推断：在这些细化状态诞生前生成的历史运行保留 `task_finalization_failed`；由循环截止时间、预算或会话时钟终止的运行则保留对应触发源的结局标识。 |
| `run_verdict` | 顶层运行自身的 `ok`/`stop` 状态。 |
| `candidate` | `{attempt_id, kind, selection_kind, path, is_dir, digest, recorded_digest, digest_verified, weight_hashes?}`。被选中的尝试源自任务收尾记录、`heval/candidate_selection.json` 或 `selection_intent.json`，其冻结字节内容位于 `heval/frozen_candidates/<attempt>/`。`digest` 使用监控器所用的同一函数 `multivac_rsi.monitor.payload_digest` 重新计算，并与运行期间记录的摘要值进行一致性比对。 |
| `candidate_kind` | 该次运行最终交付产物的**大类（family）**：`harness`、`weights`、`reference`、`strategy` 或 `unknown`。注意它并非门控内部使用的细粒度类型。`weights` 表示收尾阶段的产物溯源记录了由候选构建出的模型权重，或智能体编写了 `weights` 类型的改进对象；`strategy` 用于不存在底层候选产物、但上层选中了对下层算法的修改方案的情形。 |
| `candidate_attempt_kind` | 统一门控记录的精确尝试类型，即 `multivac-rsi eval submit-attempt --kind` 接收且由评测目标声明的类型：例如 Harbor Harness 候选为 `agent_harness`，此外还有 `solver_program`、`weights`、`reference` 等。`multivac_rsi.run_result.KIND_OF` 负责将其映射为上述大类，因此凡属平台已知映射的类型均满足 `candidate_kind == KIND_OF[candidate_attempt_kind]`。该值与 `candidate.selection_kind` 相同，在顶层重复列出以便对照阅读。 |
| `held_out` | 提取自 `final_evaluation/` 或 `formal_evaluation/`：包含所选候选的评测回执以及各基线回执，每份回执均带有 `metrics` 与 `scale`（`split`、`instances`、`score`、`phase`、`samples`、`metric`、`direction`、`n`、`stderr`），并在评测支持多种投递机制时包含 `delivery`（详见 `docs/AGENT_HARNESS_DELIVERY.md`）；同时包含收尾阶段汇总的 `score`、`baseline_score`、`accuracy_gain` 与运行内 `metrics`。除此之外，还包含单纯分数无法反映的两项审计信息：一是 `known_gameable_surface`，原样摘录任务包自身声明的可投机表面说明（`extra.known_gameable_surface`，若有）；二是 `practice_carryover`，审查每个最终候选中是否夹带了智能体练习集实例的特征——结构为 `{report, declared_by, candidates: {label: {status, statement, carried_instances, carried_count, applies_on_final, final_only, containers, declared, values, weak_signals, ...}}}`，读取自 `final_evaluation/practice_carryover.json`（当由评测插件自行执行终评、因而不存在终评协议生成的 `final_evaluation/` 目录时，读取自 `control/practice_carryover.json`）（见 `multivac_rsi.practice_carryover`）。该检测包含两部分：`declared` 为任务包显式声明的实例标识符与目标值（`extra.instance_fingerprints`）；`values` 为本次运行自身门控回执测得的逐实例结果（`metadata.per_task`），无论候选代码以何种键名组织，均按 4 位及以上有效数字进行数值匹配（小数位全为零的整数如 `300.0` 仅计整数部分有效位；显式打印的小数末尾零如 `4.930` 计入有效位）；仅匹配结果字段，不计入耗时、费用或调用次数（`seconds`、`cost_usd`、`n_calls`），除非回执将其声明为正式指标。`values` 判定为 `found` 至少需要匹配到两个不同实例各自产生的两个不同数值——同一结果以两种格式写出仍只算一个数值——不足此门槛的零星匹配列入 `values.isolated`。`weak_signals`（长度达到 8 项及以上且条目数恰好等于已练习切分实例数的查找表，或主要由这类表膨胀而成的文件）绝不会单独触发 `found` 判定。仅存在于练习集实例中的夹带值在互不相交的终评切分上不可能生效；`applies_on_final` 列出终评切分实例恰好共享的那些值。无内容可读的部分会标记 `not_scanned` 并注明原因；若两部分皆无可读内容，整体亦标记为 `not_scanned`。每一轮门控评测都会以相同方式在评测启动瞬间拉起独立线程并发扫描（上限 60 秒、16 MB；超出任一上限且已读部分未发现匹配时标记为 `not_scanned` 并说明原因；若分数返回时扫描线程尚未结束，该轮反馈中亦记为 `not_scanned`）。扫描仅读取启动时刻已存在的门控回执，因此扫描期间新完成的轮次回执会留待下一轮扫描读取。仅当对应轮次顺利完成时才落盘记录——失败或被拒绝的轮次不留报告也不写日志行：完整报告保存在 `heval/practice_carryover/<attempt>.json`，而返回给智能体的反馈中仅携带脱敏的 `practice_carryover`（仅告知涉及哪些容器文件及匹配了多少个实例，绝不透露任何具体数值、行号、实例 ID 或关于保留集实例的任何信息）。仅当单个容器文件命中 2 个及以上实例时才会列出文件名（最多列 5 个），其余计入 `containers_not_listed`。仅做合法性校验的目标（即反馈中不向智能体展示实测分数的目标）不会收到任何有关实测结果的提示。提示语仅在运行确实配置了针对保留集实例的终评协议时（包括配置式终评协议，或像 ai4ai 那样声明了 `final_on_held_out` 的插件终评；AAR 的终评只是重读门控回执），才会提及保留集晋升影响。由于上层循环会读取日志，写入 `practice_carryover_scan` 日志行的数据仅包含练习集侧信息；`applies_on_final` 与 `final_only` 仅保留在报告文件中。请注意这只是一份审计报告：`status: none` 并不构成“绝对无夹带”的证明，且扫描结果不会改动任何评测得分。 |
| `acceptance` | 包含 `stop`、选定记录、`selected_by`（终评协议记录的研究决策归属方）、`final_requested`、所选尝试的门控回执（`heval/evaluation_runs/<attempt>/receipt.json`）及其 `last_result` 反馈。对于多层栈，还额外包含 `layers[]`，列出每一层各轮次的门控得分以及最后一次选优决策与依据。 |
| `strategy` | 顶层最后选定的策略版本（`control/layer/objects/decisions.jsonl` → `versions.jsonl` 或 `control/layer/versions/`），包含相对路径与摘要校验值。 |
| `evidence` | `{native_trace: {retained, sessions_missing_trace, sessions[]}}`，读取自本次运行及每次断点续跑（resumed episode）中各个智能体会话的 `agent_process/report.json`（`native_evidence`）。只要有任何一个会话丢失了原生轨迹，`retained` 即为 `false`；每条会话记录均包含 `mode`（配置的 `agent.evidence.native_trace`）、`session_id`、`engine`、`archive_sha256`、`native_records`、`from_snapshot`，以及未成功保留时的 `error_type` 与 `reason`。`from_snapshot` 表示由会话中途快照替代了会话结束时的原生导出：它是该会话一段**前缀（prefix）**的完整归档，并带有 `snapshot_is_prefix_of_session` 标记。该字段仅在运行显式配置了 `native_trace: disabled` 时才会缺省，因此字段缺失不代表证据无故丢失。任何关于智能体*如何开展工作*的论断，均以此原生轨迹为唯一凭据。 |
| `sources` | 汇总生成本文件时所读取的全部源记录路径清单。 |

文件内的所有路径均为相对于该运行目录的相对路径，因此即便将目录拷贝迁移到他处，依然可以正常读取和校验。

## E3：`epfl6` 端到端完整示例

```
# 1. 外部 Harness 生成运行配置。此处基于 epfl6 示例调短了 Agent 超时时间。
python3 -c 'import json; c=json.load(open("examples/run_configs/epfl_lut6_synthesis_configured.json")); \
  c["agent"]["timeout_s"]=36000; print(json.dumps(c))' > my_epfl6.json

# 2. 仅执行预检而不实际启动运行。此时该 run-id 仍保持空闲可用。
python -m multivac_rsi.inbound submit --config - --run-id inb-epfl6-a --deadline 7200 \
    --budget lease_count=50 --check-only < my_epfl6.json
# {"run_id": "inb-epfl6-a", "ok": true, "check_ok": true, "recorded": false,
#  "tightened": {"lease_count": {"from": 200, "to": 50},
#                "wall_s": {"from": 172800, "to": 7200, "by": "deadline"},
#                "final_reserve_s": {"from": null, "to": 3600, "by": "deadline"}},
#  "warnings": ["wall_s 7200 leaves little beside the final evaluation, which needs about 4320 s ...",
#               "final_reserve_s 3600 is below the final evaluation's 4320 s; ..."], ...}

# 3. 正式提交运行。一旦后台控制器成功启动并完成记录，命令即刻返回。
python -m multivac_rsi.inbound submit --config my_epfl6.json --run-id inb-epfl6-a --deadline 7200

# 4. 轮询状态。state 取值为 running | ended | stopped_without_result | not_started | unknown 之一。
python -m multivac_rsi.inbound status inb-epfl6-a

# 5. 运行结束后拉取交付物。DEST_DIR 必须是不存在的新目录或空目录。
python -m multivac_rsi.inbound fetch inb-epfl6-a ./inb-epfl6-a-out
#   ./inb-epfl6-a-out/result.json
#   ./inb-epfl6-a-out/candidate/solver/{run.sh,solve.py}   (digest_matches: true)
```

对于控制器仍在运行中的任务，或缺少 `control/monitor_result.json` 的任务，`fetch` 会直接拒绝拉取。如果某次历史运行在 `result.json` 机制上线前便已结束，`fetch` 会现场即时派生生成结果摘要，而绝不会向原运行目录内补写任何文件。

## 只读验证记录（2026-11-12）

以下结果文件均通过 `result RUN_DIR --out ...` 输出至临时目录生成，未向原运行目录写入任何字节。

| 运行 ID | 裁决状态（verdict） | 产物大类 | 保留集表现（所选候选 vs 运行内基线） | 摘要校验 |
|---|---|---|---|---|
| v02acc-b1-20261111a | ok, selected | harness | mean_lut_ratio 1.8114 vs 1.9256 (test, 7 instances); gate 1.2974 (validation, 5) | verified |
| v02acc-e1-a2-20261111b | ok, selected | harness | 2.4250 vs 1.9256, feasible 0.857; gate 1.2859 | verified |
| v02acc-a3-20261111a | L0 failed (LeaseRejected); top task_finalization_failed | strategy | none | L0-lower-loop@v0001 manifest |
| ac001-val-ai4ai-double-20261109b | L0 ok, selected; top task_finalization_failed | weights | 0.8886 vs 0.3923 (formal, n=413); gate 0.8906 (proxy, 128) | verified (patch); 3 checkpoint hashes |

注意在 `e1-a2` 这组运行中，尽管返回了 `ok: true`，但其保留集实测得分反而不及基线。因此，外部调用方应当将 `held_out` 指标与基线显式对比，而不应仅凭 `ok` 为真就将其视作有效正向改进。
