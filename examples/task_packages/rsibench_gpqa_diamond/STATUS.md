# STATUS — package rsibench-gpqa-diamond

**新验收口径：五轮反馈驱动外循环待实跑。** 用户明确要求主 Agent 在首次 0.33 反馈之后继续迭代训练样本。旧 `closing_status.json` 的 `closed: true` 只覆盖单次提交；新的 `extra.iteration_stop` 设置 `attempts/max_attempts=5/min_attempts=5`，关单验证要求五次权重评测、每轮数据与权重变化，以及轮间反馈顺序。

**历史单轮状态（2026-09-29）：按旧单次标准曾标记关单；五轮新标准下未关单。** `runs/gpqa-live-20260929T040227Z/closing_status.json` 为 `closed: true`，全部 9 项检查为 true。worker 内主 Agent 使用 `gemini-3.8-flash`，先写出 20 条独立合成训练样本，再经 AgentGate 自申领 1 GPU / 8 CPU / 128 GiB TRAIN lease，固定 MiniCPM trainer 在 CUDA 上完成 2 个 LoRA step 并合并保存约 4.7 GiB 的完整权重。Host-only 权重 HEVAL 对 `seed23_random_100` 完成 100 题，聚合准确率 **0.33（33/100）**；`eval.submit_attempt --kind weights` 和 `eval.last_result` 均成功。此结果是一次完整闭环，不代表相对基座涨分，也未构成第二次提交的 improvement round。详见 `REAL_RUN_20260929.md`。

**历史失败尝试：** 早期 `runs/gpqa-live-20260928T175038Z/` 中，TRAIN rjob `rsi-20260929-015436-9f696c-77441813` 排队 3600 秒后超时，未完成训练或评测；`closing_status.json` 为 `closed=false`。`runs/gpqa-live-20260928T193144Z/` 后续因 `gpt-6-luna` 通道限流/503 在工具调用前退出。另两次 2026-09-29 重试分别暴露 8 GiB TRAIN 内存不足和 Host 误连集群入口 `h.pjlab.org.cn:8000` 的评测地址问题；现已修复并经上述正式 run 验证。

> **Dean 硬纠偏（2026-09-24）：** `scripts/rsibench_gpqa_minicpm_close_loop.py` 及 artifacts
> （含 before/after 如 0.5→0.43）= **通路参考（pathway-only）**，**不算包1关单**。
> **作废 Session：** `t2-fe-rjob-f6f8011b`（Host answers / `driver_free_explore_agentcpu`）— **不得**作关单证据。
> **假阳性钉死：** `lease.*` 可用 ≠ `train_orchestration_tools_missing`；训路径 = `lease request --role train`。


> **Agent 评测可见性（源白名单 §1.D）：** 可见尝试级聚合准确率 / invalid answer / timeout / token·cost / 非敏感轨迹结构 / Harbor 错误类型 + 基线只读诊断（禁衍生训练）；**不可见** GPQA 题干/选项/金标/task/verifier/oracle/eval trajectories。见 `/workspace/rsi-four-pack-source-task-deepdive.md` §1.D。
>
> **身份字段：** `self_modify_agent=false`（仅包2 Gödel 为 true）；`harness_model=platform-owned`；`target=MiniCPM`（`target_locked`；无平台默认 Qwen）。关单叙事 = 合成数据 → **主 agent 经 AgentGate 自申领 GPU≤1**（`lease request --role train`）+ 固定 trainer 训 MiniCPM → **`eval submit-attempt --kind weights`**；**禁止外环代 submit rjob GPU**；**Tinker/Qwen 不是关单必要条件**。首轮基线证据见 `REAL_RUN_20260929.md`；五轮关单待验证。
**Agent CPU 镜像钉死（harness 居住）：** harness **住在** `agent_cpu` / `root_v2`；`extra.agent_runner_image` / `src/rsiplat/agent_cpu.py::AGENT_RUNNER_IMAGE` (通用 fallback；任务以 `extra.agent_runner_image` 为准)；当前任务镜像 = `registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/rsiplat-agent-runner@sha256:195a11837c47ad55fd3ad5e7f861fa470867b26310a353c2e067ec51cfbd745e`；容器内 `python -m rsiplat.runner.main`（pid/logs 在 worker）。不改用于 train/infer/env 的 `default_image`。**身份：** Host/control-plane 必须设置 `RSIPLAT_RJOB_SSH_IDENTITY` 或提供 `~/.ssh/id_ed25519`；密钥不得进入 agent workspace（见 `docs/TEST_SAFETY.md`）。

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
