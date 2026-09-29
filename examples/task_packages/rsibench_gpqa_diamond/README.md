# RSIBench-Data GPQA Diamond — task package

Real RSIBench-Data **gpqa_diamond** configuration package (not `demo_control` toy).

**迭代停止策略：** `task_spec.json` 的 `extra.iteration_stop` 可选 `attempts`、`wall_time` 或 `agent_decides`。本次配置为 5 次权重 HEVAL；每次读到聚合反馈后，同一个 worker 内主 Agent 修改合成训练数据、从上轮权重继续训练，再提交新的 checkpoint。早先 `REAL_RUN_20260929.md` 只验证了首轮通路，不是五轮外循环关单。

> **Package-1 closure (关单定义):** harness **住在** `agent_cpu`/`root_v2` worker（Host 仅 `run_agent_cpu_worker`；**禁** Host HarnessExecutor/answers）。主 agent **合成 train**（**禁评测集蒸馏**）→ 经 **AgentGate 自申领** TRAIN lease（`rsiplat lease request --role train --gpu 1`；**GPU≤1**、**stop≠delete**、零额外挂载，仅平台 RSI 目录 remount / **copy into `self/`**）跑 **固定 trainer** 训 **target=MiniCPM** → `eval submit-attempt --kind weights` + 真 ScoreBackend（`rsibench_gpqa_heval`）评测 **训后 checkpoint**。**禁止外环代 submit rjob GPU。** Session `t2-fe-rjob-f6f8011b` / `*_close_loop.py` = **≠关单**。
>
> **Closing primary = full seed23_random_100（n≈100）**。`--profile primary` **OR** `--profile full` → n≈100。**medium n16 / smoke n2 = SMOKE ONLY**，不得当作 closing 证据（Dean 2026-09-24）。
>
> Target 明示 **MiniCPM5-2B**：须经 `RSI_BASE_MODEL_SOURCE` / `--model-source` **显式**给出。EXAMPLE：`/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B`。**无平台默认焊死。**
>
> **红线：** 权重控制面拷贝 → worker `--base`=`/workspace/mount_space/self/<gen>`；禁整层 shared-storage；禁 fixture/`harbor_scores.json`、禁 opus 刷题当关单；synth **禁** eval distillation。**不宣称涨分。**

Load / primary count check:

```bash
PYTHONPATH=src python -c "from rsiplat.task_package import load_task_package as L; \
p=L('examples/task_packages/rsibench_gpqa_diamond'); \
print(p.agent.to_dict()['package_id'], p.host.score_backend_name); \
print(sum(len(list(ds.items)) for ds in p.host.primary_profile.datasets))"
# → rsibench-gpqa-diamond rsibench_gpqa_heval
# → 100
```

**Worker-resident launch:** `PYTHONPATH=src python scripts/rsibench_gpqa_agent_cpu_launch.py --check` (Host thin wrapper → `run_agent_cpu_worker` only; refuses Host answers mode).

**Agent CPU image:** `extra.agent_runner_image` pins the CPU Session worker to `registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/rsiplat-agent-runner@sha256:70ef9c66d370cf898e28e2bc5d56618e1d0f79e6424e7a8bc85e0d6a181fdfbb`; `src/rsiplat/agent_cpu.py::AGENT_RUNNER_IMAGE` is a general fallback; the package pin controls this task. Keep `default_image` / train image selection separate. **Identity:** Host/control-plane must set `RSIPLAT_RJOB_SSH_IDENTITY` or provide `~/.ssh/id_ed25519`; keys never enter the agent workspace (see `docs/TEST_SAFETY.md`).

## ScoreBackend

- **Name**: `rsibench_gpqa_heval`
- **Infer prompt+parser**: close_loop 强制末行 `FINAL: X`、`max_tokens≥2048`；落盘 `infer/raw_*.jsonl`；summary 含 `letter_nonempty_rate_before/after`（**parse-fix，非涨分叙事**）。

## Eval profiles（manifest 顺序）

| Scope | Profile | n | Role |
|---|---|---|---|
| **full_seed23_random_100 (primary / closing)** | `eval/profile_seed23_random_100.json` (+ `eval/profile.json` alias) | ≈100 | **closing only** (`--profile primary` or `--profile full`) |
| **medium_n16_smoke_only** | `eval/profile_medium_n16.json` | 16 | **SMOKE ONLY** — not closing |
| **smoke_n2_only** | `eval/profile_smoke_n2.json` | 2 | **SMOKE ONLY** — not closing |

Full Harbor dataset (Host): `/workspace/RSIBench-Data/benchmarks/gpqa_diamond/datasets/seed23_random_100`  
Env: `RSIBENCH_DATA`（默认 `/workspace/RSIBench-Data`）。

## Closure loop（**pathway-only**，h-dev-new 复现，full≈100；≠关单 — 关单 GPU 走 AgentGate）

```bash
export RSI_BASE_MODEL_SOURCE=/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B
export RSI_DEPLOY_IMAGE=registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/chenguanxu_image:ROLL_0722
RSIBENCH_DATA=/workspace/RSIBench-Data PYTHONPATH=src \
  python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop \
  --profile full --steps 8 --n-train 16 --submit-rjob
# serve HEVAL + raw jsonl:
#   --before-base-url http://.../v1 --base-url http://.../v1
```

`--profile primary` 与 `--profile full` 均解析到 n≈100（按 profile identity / `n_tasks==100`，**不**依赖 manifest 下标）。

### Smoke only（非关单）

```bash
# medium n16 — SMOKE ONLY, NOT closing evidence
PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop-medium-smoke \
  --profile medium --dry-run --steps 1 --n-train 16
```

CLI 默认 `--steps 1`（dry-run CI）。`--n-train` 默认 16（synth 已扩至 ~24 行 FINAL-letter STEM；**禁评测集蒸馏**）。

## Fixed trainer

- `fixed_trainer/train_minicpm_sft_smoke.py`（标签对齐 `FINAL: X`）
- Task Spec：`fixed_recipe_cmd` + `roles.train.max_gpu=1`
