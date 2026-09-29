# STATUS — package rsibench-gpqa-diamond

**2026-09-29 live run：未关单。** 主 Agent 在 CPU worker 中调用了 `eval.task_view`，并经 AgentGate 自行申请 `role=train` 的 1 GPU lease。H 集群训练 rjob `rsi-20260929-015436-9f696c-77441813` 持续 `Unschedulable`，`lease.wait` 在 `PROVISIONING` 状态超时 3600 秒，随后 lease 已释放、rjob 已停止。该次没有训练数据、CUDA checkpoint 或权重 HEVAL；Host 证据目录 `runs/gpqa-live-20260928T175038Z/closing_status.json` 明确记录 `closed=false`。代码中的 `assess_gpqa_live_run` 现要求上述真实环节及 100 题评测反馈全部完成，不能仅凭 harness 进程退出码宣称成功。

**后续重试（仍未关单）：** `runs/gpqa-live-20260928T193144Z/` 已预建可写训练目录并保存脱敏的 Agent stdout/stderr；Codex 在工具调用前因 `gpt-6-luna` 通道限流退出。随后对相同 NewAPI 通道的最小 Responses 请求返回 503：`vip` 分组下 `gpt-6-luna` 无可用渠道。当前同时缺少可调度的 TRAIN GPU 和可用的主 Agent 模型通道；恢复后须重新完成主 Agent 合成数据、AgentGate 训练、权重 HEVAL 与反馈读取。

> **Dean 硬纠偏（2026-09-24）：** `scripts/rsibench_gpqa_minicpm_close_loop.py` 及 artifacts
> （含 before/after 如 0.5→0.43）= **通路参考（pathway-only）**，**不算包1关单**。
> **作废 Session：** `t2-fe-rjob-f6f8011b`（Host answers / `driver_free_explore_agentcpu`）— **不得**作关单证据。
> **假阳性钉死：** `lease.*` 可用 ≠ `train_orchestration_tools_missing`；训路径 = `lease request --role train`。


> **Agent 评测可见性（源白名单 §1.D）：** 可见尝试级聚合准确率 / invalid answer / timeout / token·cost / 非敏感轨迹结构 / Harbor 错误类型 + 基线只读诊断（禁衍生训练）；**不可见** GPQA 题干/选项/金标/task/verifier/oracle/eval trajectories。见 `/workspace/rsi-four-pack-source-task-deepdive.md` §1.D。
>
> **身份字段：** `self_modify_agent=false`（仅包2 Gödel 为 true）；`harness_model=platform-owned`；`target=MiniCPM`（`target_locked`；无平台默认 Qwen）。关单叙事 = 合成数据 → **主 agent 经 AgentGate 自申领 GPU≤1**（`lease request --role train`）+ 固定 trainer 训 MiniCPM → **`eval submit-attempt --kind weights`**；**禁止外环代 submit rjob GPU**；**Tinker/Qwen 不是关单必要条件**。**未宣称包1已关单。**
**Agent CPU 镜像钉死（harness 居住）：** harness **住在** `agent_cpu` / `root_v2`；`extra.agent_runner_image` / `src/rsiplat/agent_cpu.py::AGENT_RUNNER_IMAGE` (通用 fallback；任务以 `extra.agent_runner_image` 为准)；当前任务镜像 = `registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/rsiplat-agent-runner@sha256:0f909442b5f60ccecd340712e8a3fcacd13425c9ec3e750ede45d418d49f8466`；容器内 `python -m rsiplat.runner.main`（pid/logs 在 worker）。不改用于 train/infer/env 的 `default_image`。**身份：** Host/control-plane 必须设置 `RSIPLAT_RJOB_SSH_IDENTITY` 或提供 `~/.ssh/id_ed25519`；密钥不得进入 agent workspace（见 `docs/TEST_SAFETY.md`）。

## 包1关单（唯一口径）

关单只认 **worker-resident harness 主 agent 自由探索** 闭环：

1. `observe` / task-view（金标 **Host-only**，agent 面不可见）
2. 主 agent **合成 train**（**禁评测集蒸馏**）→ **AgentGate** `lease request --role train --gpu 1` → 固定 trainer 训 **target=MiniCPM**（禁外环代 submit；**勿**报 `train_orchestration_tools_missing`）
3. **`eval submit-attempt --kind weights`** → **`eval last-result`**（真 `rsibench_gpqa_heval`；评测对象 = **训后 checkpoint**，**不是** Host answers）

**关单证据：** worker-internal `runner.main` pid/logs + `gate_audit` **`role=train`** GPU≤1 + `eval --kind weights`。

边界钉死：

- **自改对象 = target MiniCPM 权重**，**不是**主 agent 自身 scaffold / KeepGoal / own-loop 自改
- **禁**把 KeepGoal、agent own-loop、脚本 `*_close_loop.py` artifacts 单独当作关单 SoT（`*_close_loop.py` **forbidden** in closing package SoT）
- 关单 SoT **必须含 harness 轨迹**；仅有 close_loop / serve_heval artifacts → **FAIL**（验证契约）
- Host answers / Session `t2-fe-rjob-f6f8011b` / Host `HarnessExecutor` → **作废 / FAIL**
- 验证入口：`rsiplat.closing_sot.assess_closing_sot(path)`（close_loop-only → `closing_eligible=False`）

## pathway-only（非关单）

| 材料 | 角色 |
|---|---|
| `scripts/rsibench_gpqa_minicpm_close_loop.py` + `artifacts/rsibench-gpqa-minicpm-close-loop/**` | 通路 / 算力冒烟；**≠关单** |
| tip 链 close_loop HEVAL（如 0.5→0.43、n=100） | 通路分数参考；**≠关单**、**非涨分叙事** |
| Session `t2-fe-rjob-f6f8011b` / Host answers | **已作废**；**≠关单** |
| medium n16 / smoke n2 | **SMOKE ONLY** |
| opus / full-agent / improve-loop / tip `bf4756e` | 通路参考；**≠关单** |

红线（通路与关单共用）：`gpu≤1`；`stop≠delete`；权重 Host→`mount_space/self/...`；零挂载 shared-storage 整层；禁 fixture/`harbor_scores.json`；synth **禁** eval distillation；**关单 GPU = AgentGate 自申领**（外环代 submit 禁止；**禁外环代 submit**）。

## Profiles（评测规模）

| Order | Path | n | Role |
|---|---|---|---|
| 1 | `eval/profile_seed23_random_100.json` | ≈100 | 关单评测规模（仍须经 harness 轨迹） |
| 2 | `eval/profile_medium_n16.json` | 16 | SMOKE ONLY |
| 3 | `eval/profile_smoke_n2.json` | 2 | SMOKE ONLY |

## 通路复现（非关单）

```bash
# pathway-only — NOT package-1 closing evidence
PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop --dry-run --profile primary
```

## 关单入口（worker-resident harness）

Host 薄封装：`scripts/rsibench_gpqa_agent_cpu_launch.py` → **只** `run_agent_cpu_worker`（**拒绝** Host HarnessExecutor / answers 模式）。
加载本 package → agent_cpu worker 内 harness 会话 → 主 agent 自由探索至 `eval last-result`（`--kind weights`）。
固定 trainer：`fixed_trainer/train_minicpm_sft_smoke.py`。
合成参考：`scripts/synthesize_rsibench_train_smoke.py`（可被主 agent 调用，**不可**替代 harness 轨迹）。
