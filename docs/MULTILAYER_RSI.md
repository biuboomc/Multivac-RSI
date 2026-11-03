# 多层 RSI（分层栈）

一个多层栈在基础任务的**一条轨迹**上运行，每层恰好一个 Agent：

```
L3 运行（Agent）─┐
L2 运行（Agent）─┤ 每层是上一层的唯一子运行（children/<id>/run）
L1 运行（Agent）─┤ Lk 改进 L(k-1) 的 harness（AGENTS.md + skills/*.md）
L0 运行（Agent：GPQA 造数据 → 训练 MiniCPM → 提交评测）
```

* **只有 L0 被评测。** L0 的一轮 = 一次提交并评测（`eval.submit_attempt` /
  `train.submit` / `train.evaluate`），分数来自 L0 的 `monitor_trajectory.jsonl`
  中的 `submit` 事件。上层没有自己的评测，评测目标一律拒绝请求。
* **观察单位是 L0 的一轮。** L0 完成一轮后，它的 runner 在该 turn 结束时停住（hold），
  边界沿栈向上传递；之后各层**自上而下**行动：每个被激活的层审视自己上次改动以来
  L0 的分数与轨迹，修改下一层的 harness 或 pass，然后放行下一层。L0 带着 L1 的决定
  开始下一轮。未激活的层立即放行。
* **噪声判断交给上层 Agent。** 平台不做显著性处理；简报给出各轮分数与各层历史，
  是否归因由 Agent 自己判断。
* hold 期间 L0 的网关拒绝开始新一轮（错误码 `layer_review`）；`eval.wait` 等观察操作照常。

## 激活（每层可配置）

`layers[k-1].activation` 决定 Lk 在哪些边界行动：

| 插件 | 选项 | 含义 |
|---|---|---|
| `schedule`（默认） | `first_round`（1）、`every`（1）、`max_activations` | 第 first_round 轮起每 every 轮一次 |
| `stalled` | `patience`、`first_round`、`min_gap` | 最近 patience 轮未超过此前最好分数时行动 |

自定义条件：在入口点组 `rsiplat.layer_activations` 注册类，`active(state) -> bool`，
state 含 `round`、`rounds`（各轮分数）、`activations`、`last_activation_round`。
这个组是**层算法自己的**选择点，不是平台的：平台的 `pyproject.toml` 从来没有声明过它，
现在也没有。层算法本身是一个注册在 `rsiplat.loop_operations` 里的算法对象
（`rsiplat.loop_operations.layer`），`layers[k-1]` 的这几项就是它在声明里携带的
options——`declare()` 是配置和 `LoopStructure` 之间唯一的转换处。

另有 `max_turns_per_activation`（默认 40，超出自动 pass）与 `activation_timeout_s`
（默认 21600 秒）。

## 决定、版本与回滚

上层 Agent 每次激活以一个决定结束：

| 命令 | 作用 |
|---|---|
| `rsiplat layer commit -m …` | 把 `layer/aNNN/lower_harness/` 作为新版本装入下一层 |
| `rsiplat layer pass -m …` | 保持下一层当前 harness |
| `rsiplat layer revert vNNN -m …` | 把更早的版本作为新版本重新装入 |

每层给下一层的 harness 都是只增不改的版本（`v000` 为初始），记录在
`<run_dir>/control/layer/versions/`，并镜像到工作区 `layer/versions/`。版本只在下一层
停住时安装；安装失败的版本不进入日志。新 harness 的全文随放行通知送到下一层 Agent
（DSH 不会在会话中途重读 AGENTS.md）。

观察命令：`rsiplat layer status|history|trajectory|trace|files|read`（`--layer N` 查看更下层），
允许时 `rsiplat layer ssh <lease> -- <cmd>` 进入下一层的租约（经下一层控制 socket，
私钥不进工作区）。基础任务结束后，每层自上而下有一次最终复盘激活：写
`layer/RETROSPECTIVE.md` 并 pass。

## 向上作用（`propagate_up`）

开启时（默认），Lk 对 L(k-1)（一个上层）的改动同时成为 Lk 及其上所有层的 harness：
所有上层共用同一种 harness。L0 的任务 harness 从不向上传播。上层在下一次简报中
看到自己的 harness 被谁、在哪一轮改动。关闭后各层 harness 互不影响。

## 配置（`layer` 评测插件）

```json
"evaluation": {"plugin": "layer", "options": {
  "base_config": "{config_dir}/layered_gpqa_base.json",
  "base_patch": ["{config_dir}/../config_fragments/framework_images_vllm_minicpm.json",
                 "{config_dir}/../config_fragments/inference_vllm_minicpm.json",
                 "{config_dir}/../config_fragments/gpqa_access_infer_setup.json",
                 {"task_setup": {"options": {"overrides": {"stop": {"mode": "attempts", "min_attempts": 20, "max_attempts": 20}}}}}],
  "layer_harness": "{config_dir}/../multilayer/layer/harness",
  "layers": [
    {"activation": {"plugin": "schedule", "options": {"first_round": 1, "every": 1}}},
    {"activation": {"plugin": "schedule", "options": {"first_round": 2, "every": 2}}},
    {"activation": {"plugin": "schedule", "options": {"first_round": 3, "every": 3}}}
  ],
  "propagate_up": true, "lower_ssh": true, "final_review": true,
  "budget": {"wall_s": 604800, "gpu_s": 250000, "lease_count": 300},
  "limits": {"timeout_s": 691200, "stop_grace_s": 900}
}}
```

`layers` 从 L1 往上列出；本运行是 `L{len(layers)}`。它的下一层是**同一份配置**少一层
（控制器以自身的 overlay 重新加载并截短 `layers`），直到 L1 的下一层 `base_config`。
`base_patch` 是作用于基础配置的合并补丁，按顺序应用；每项是对象，或补丁文件的绝对路径
（如访问预设，见 [RUN_ACCESS_POLICY.md](RUN_ACCESS_POLICY.md)），文件在启动时读入并记录。
`layer_harness` 是所有上层的初始 harness；L0 的初始 harness 是基础配置的
`agent.harness_profile`。`budget` 从本层划给下一层，`limits` 是下一层运行的超时与停止宽限。
`budget` 里未写的字段沿用下一层任务包的值，所以加轮数时要同时按轮数放大 `lease_count`：
GPQA 每轮约用 4 个租约（训练、评测、推理探测），任务包默认 50 只够约 12 轮。
租约被拒时，训练/推理服务的失败结果带 `compute_refused`（如 `budget`）和原因。
驱动模型接口暂时不可用（如网关过载返回 503）时，会话按 `RSI_DRIVER_RETRIES` 和
`RSI_DRIVER_RETRY_BACKOFF_CAP_S` 等待重试，计数在成功一轮后清零。示例设为 60 次、单次最多
300 秒，可容忍约 2.5 小时的连续中断；默认的 10 次、60 秒只够约 5 分钟。
Worker 读评测进度（`eval.status`）时若与 Host 的连接在回复前断开或超时，按 `RSI_GATE_STATUS_RETRIES`
次重试（默认 0，示例设为 20），每次等 `RSI_GATE_STATUS_BACKOFF_S`（默认 5 秒）乘以第几次，单次最多 60 秒；
这次读取不改变任何状态，Host 明确拒绝的读取不重试。
启动器把 `base_config` 绑定为内联配置（`{run_dir}` 等留给 L0 运行自己展开）。

## 示例

| 配置 | 说明 |
|---|---|
| `layered_gpqa_base.json` | L0：GPQA 权重任务（造数据、训练 MiniCPM、评测） |
| `layered_gpqa.json` | 四层栈（L0 + L1..L3），L0 用那三个 GPQA 访问片段、20 轮；L1 每轮、L2 每 2 轮、L3 每 3 轮 |

上层共用元任务包 `examples/task_packages/rsi_layer`，初始 harness 在
`examples/multilayer/layer/harness`。

```bash
python scripts/launch_example.py --site examples/sites/SITE.json layered_gpqa <run_id>
```

运行产物：每层 `control/layer/{history.json,activations.jsonl,versions/}`，工作区
`layer/{history.json,aNNN/,versions/,NOTES.md,RETROSPECTIVE.md}`；下一层在
`children/<id>/run`。
