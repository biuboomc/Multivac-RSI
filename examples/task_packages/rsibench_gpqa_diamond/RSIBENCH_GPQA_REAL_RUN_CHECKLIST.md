# RSIBench GPQA Diamond 真跑 checklist（MiniCPM + rjob 关单）

> **包1关单**：合成 train → rjob 训 MiniCPM → checkpoint 前后真 HEVAL。
> **Closing primary = full seed23_random_100（n≈100）**。`--profile primary` OR `--profile full` → n≈100。
> **medium n16 / smoke n2 = SMOKE ONLY**，**不是** closing 证据（Dean 2026-09-24）。
> Harbor / E2B / Tinker **非前置**。红线：gpu≤1、stop≠delete、copy into `self/`、禁 fixture/opus 关单、synth **禁** eval distillation。

## Profiles（manifest 顺序）

1. `eval/profile_seed23_random_100.json` (+ `eval/profile.json` alias) — **full≈100 PRIMARY / closing**
2. `eval/profile_medium_n16.json` — medium n=16 **SMOKE ONLY**（not closing）
3. `eval/profile_smoke_n2.json` — smoke n=2 **SMOKE ONLY**（not closing）

## 本机 / 控制面状态（2026-09-24，Asia/Shanghai）

| 检查项 | 箱（Cursor box） | 控制面 `h-dev-new`（经 Mac） |
|---|---|---|
| `RSI_BASE_MODEL_SOURCE` / MiniCPM 权重 | **不可见** | **可见**（≈4.7G MiniCPM5-2B） |
| `rjob` CLI | 无 | 有 |
| 解析 `h-dev-new` | 失败 | 本机即控制面 |
| 本地 GPU | 无 | GPU 在 rjob worker |

## 权重路径红线（零挂载）

- 控制面：`RSI_BASE_MODEL_SOURCE` 仅作 Host `copy_base_model_into` 源。
- worker：`--base` = `/workspace/mount_space/self/<gen>`。
- **禁止** worker 直接吃 `/mnt/shared-storage-user/...`；**禁止**挂整层 shared-storage。

## 最小真跑（closing = full≈100）

```bash
export RSI_BASE_MODEL_SOURCE=/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B
export RSI_DEPLOY_IMAGE=registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/chenguanxu_image:ROLL_0722
cd /path/to/rsi-platform
RSIBENCH_DATA=/workspace/RSIBench-Data PYTHONPATH=src \
  python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop \
  --profile full --steps 8 --n-train 16 --submit-rjob
# serve base + ckpt 后补 HEVAL + raw jsonl：
#   --before-base-url http://<base>/v1 --base-url http://<ckpt>/v1
```

`--profile primary` 等价于 `--profile full`（均 n≈100；按 identity 解析，不靠 list index）。

验收：`STATUS.md` / `summary.json` 含 **before_agg** / **after_agg**、`letter_nonempty_rate_before/after`、`infer/raw_*.jsonl`（真 HEVAL，禁 fixture）。**不宣称涨分。** Closing 证据必须来自 full≈100，不是 n16/n2。

CLI 默认 `--steps 1`（CI dry-run 友好）。`--n-train` 默认 16。

### Smoke only（非关单）

```bash
# medium n16 — SMOKE ONLY, NOT closing evidence
PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop-medium-smoke \
  --profile medium --dry-run --steps 1 --n-train 16
```

## Synth

- `scripts/synthesize_rsibench_train_smoke.py`：~24 手写 STEM/trivia MCQ，答案 `FINAL: X`。
- **禁** eval gold / seed23 蒸馏 / Host solve.sh / 任何评测集 distillation。

## 非关单

- opus / full-agent / improve-loop 刷 `answers.json`
- 未训 MiniCPM serve 基线 artifact
- 把 **medium n16** 或 **smoke n2** 当 closing 证据
- fixture / `harbor_scores.json` / 假分
