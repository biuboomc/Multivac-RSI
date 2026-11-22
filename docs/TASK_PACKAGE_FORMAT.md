# 任务包格式

一个任务包是"这个任务是什么"的全部内容。平台的代码对所有任务是同一套，任务之间的
差别只能是数据——所以任务包的形状必须是同一个，否则"读懂一个就读懂全部"不成立。

这份格式由 `tests/test_task_package_format.py` 强制，不是约定。

## 包的种类

每个 `manifest.json` 声明 `package_kind`：

| 值 | 含义 | 必须有 |
| --- | --- | --- |
| `task` | 一个研究任务 | 下面的全部八个文件 |
| `control` | 平台自身的机制（`rsi_layer` 层包装、`demo_control` 冒烟），没有自己的 benchmark | `task_spec.json`、`manifest.json`、`monitor_rules.json`、`opening_brief.md` |
| `draft` | 明确声明尚未完成（`library_arc_cpu`），格式暂不要求 | — |

声明它的理由：在此之前，层包装、控制冒烟和一个"丢了文件的任务"在目录里长得一模一样。

## `task` 必须有的八个文件

| 文件 | 内容 | 谁读 |
| --- | --- | --- |
| `task_spec.json` | 任务本身：目标、预算、角色网络/GPU、镜像、隐藏物 | `TaskSpec.load` |
| `manifest.json` | 指针：上面每个文件在哪、用哪个 score backend | `load_task_package` |
| `evaluation.json` | 评测配置：benchmark、baseline、targets 与每个 metric 的方向 | 评测后端 |
| `targets.json` | 评测范围：`mode` + `fixed_ids` | 评测后端 |
| `monitor_rules.json` | Monitor 规则 | `load_monitor_rules` |
| `opening_brief.md` | Agent 开场看到的任务说明 | run config 的 `agent.brief` |
| `agent_protocol.md` | Agent 的操作协议（提交什么、怎么选最终） | run config 的 `agent.brief` |
| `README.md` | 给人读的：这个包是什么、改编边界、已知限制 | 人 |

根目录还允许：

- `prepare_source.py`——solver/checker 家族共用的源码构建脚本；
- `improvement_objects.json`——这个任务一轮改的是什么（`multivac_rsi.improvement_object` 的 declaration 列表），由 `manifest.json` 的 `improvement_objects` 指过来，run config 的 `task_setup.options.improvement_objects` 再把每个对象绑到它的根目录上；
- `agent_*.md`——协议变体（`agent_infer.md`、`agent_protocol_harness.md`、
  `agent_protocol_weights_chain.md`、`agent_protocol_access_smoke.md`、`agent_access.md`、
  `agent_protocol_probe.md`），
  由 run config 的 `agent.brief` 具名选择；
- 任何**被具名引用**的文件（`solver.py` 在 `readable_files` 里、`starter_train.py` 在 run config
  里、`best_known.json` 在本包 README 的命令里）。根目录放一个谁也没提到的文件是不允许的——
  没人能用它，也没人敢删它。

目录：`eval/`、`checker/`、`baseline/`、`development_records/`。

## `development_records/`

历史工作笔记：回执、pilot 日志、适配日记、状态页。**平台不读其中任何一个文件**——
没有 task_spec、manifest 的 `readable_files` 或评测配置指向它们。它们放在根目录时会被
当成任务契约的一部分来读，所以挪进了这里。

四个包有 23 份这样的笔记：`ai4ai_dpo_preference_alignment`(7)、`godel_gpqa_drop`(8)、
`posttrainbench_aime2025`(4)、`rsibench_gpqa_diamond`(4)。

## Monitor 规则只能写加载器会读的键

`load_monitor_rules` 读这些，别的一律拒绝（fail closed）：

```
schema_version  forbid_patterns / forbidden_patterns  distill_patterns
extra_forbid_patterns / extend_forbid_patterns
forbid_eval_path_leak  forbid_distill_stronger  required_submission_fields
```

这条是补一个真实的洞：`posttrainbench_aime2025`、`godel_gpqa_drop`、
`anthropic_aar_sycophancy` 三个包各自带着一个 `rules` 列表，加载器**从未读过**它，
所以它们在整个生命期里（包括已经跑过的那些 run）都是摆设，而打开文件的人会以为那是生效的策略。
六条规则全是 `"action": "audit"`，没有东西被错误地放行；`forbid_eval_path_leak` 默认为真，
它们想兜住的评测路径泄漏本来就在管。没有一条能翻译成加载器可执行的 pattern，所以是**移除**
而不是猜，原文保存在各自的 `development_records/MONITOR_RULES_REMOVED.md`。
要让它们成为真策略，那是"Monitor 执行什么"的决定，不是格式整理。

## 已经跑过的任务（2026-10-30）

站点 runs root 下 71 次 run，覆盖 15 个任务包（另有 10 次 run 的配置已不可读）。

| 任务包 | runs | 有评分 | 分层 | 驱动 harness |
| --- | ---: | ---: | ---: | --- |
| `rsibench_aime26_harbor` | 27 | 9 | 9 | claude-code, codex, dsh |
| `rsibench_gpqa_diamond` | 9 | 6 | 4 | dsh |
| `iea37_wind_layout` | 4 | 2 | 4 | claude-code, dsh |
| `miplib2017_primal` | 3 | 3 | 3 | claude-code, dsh |
| `roadef2026_segment_routing` | 3 | 3 | 3 | claude-code, dsh |
| `posttrainbench_aime2025` | 3 | 3 | 0 | dsh |
| `godel_gpqa_drop` | 3 | 3 | 0 | dsh |
| `epfl_lut6_synthesis` | 2 | 1 | 2 | claude-code |
| `fewshots_p008_aes_sbox_circuit` | 1 | 1 | 1 | claude-code |
| `fewshots_p006_labs_100` | 1 | 1 | 1 | dsh |
| `fewshots_p005_cap_set_8d` | 1 | 1 | 1 | dsh |
| `fewshots_p003_ramsey_r46` | 1 | 1 | 1 | claude-code |
| `roadef2020_rte_maintenance` | 1 | 1 | 1 | claude-code |
| `anthropic_aar_sycophancy` | 1 | 1 | 0 | dsh |
| `ai4ai_dpo_preference_alignment` | 1 | 1 | 0 | dsh |

没跑过但格式齐全的 `task` 包：`fewshots_p001/p002/p004/p007/p009/p010`。

这张表是站点数据的快照，不是仓库事实；`python -m multivac_rsi.runs --list` 随时给出当前版本。

## 镜像：包只给摘要，registry 在 run config

一个包声明镜像时只写**仓库名加摘要**（`multivac-rsi-agent-runner@sha256:…`），不写 registry
主机、项目命名空间或账号名——那些是部署的事。真正会被 pull 的引用由 run config 用
`{site:registry}` / `{site:user_images}` / `{site:project_images}` 给出，并在
`task_setup.options.overrides.lease_images` 里按角色覆盖包里的声明。覆盖是**合并**的，
而且和包里的值走同一套检查、同样进 frozen run authority。

镜像身份是摘要，所以包里那个名字只是标签：`matches_configured_image` 按 `@sha256:` 比较，
Agent 申请的 lease 带着 site 限定的全引用也照样匹配包里声明的角色镜像。

两个曾经写着 registry 的字段已经没有了：`extra.agent_runner_image` 全平台没有任何读取方
（worker 镜像来自 run config 的 `agent.worker.image`），`extra.eval_image` 只有
`rsibench-gpqa-weights` 读，现在作为 run config 的 evaluation option 传入，缺了会直说。

站点值一律不进仓库，这条由 `tests/test_site_values_stay_local.py` 守着：它读本机那份
**git-ignored** 的 site profile，拿里面的值去搜所有被 git 跟踪的文件；本机没有 site profile
就跳过（没有可泄的东西）。所以这个检查自己不需要知道任何站点值。
