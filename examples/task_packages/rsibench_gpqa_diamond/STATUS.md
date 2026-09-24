# STATUS — package rsibench-gpqa-diamond（MiniCPM + rjob 关单）

- **Primary / closing eval**：**full seed23_random_100（n≈100）**（`eval/profile_seed23_random_100.json` / alias `eval/profile.json`；scope `full_seed23_random_100`）
- **medium n=16 / smoke n=2**：**SMOKE ONLY**，**不是** package closing 证据（Dean 2026-09-24）
- 关单定义：合成 train → 固定 trainer（rjob **gpu≤1**）训 MiniCPM → `rsibench_gpqa_heval` checkpoint 前后分；**closing 只认 full≈100**
- 入口：`scripts/rsibench_gpqa_minicpm_close_loop.py`
- 固定 trainer：`fixed_trainer/train_minicpm_sft_smoke.py`
- 合成：`scripts/synthesize_rsibench_train_smoke.py`（已扩至 ~24 行 FINAL-letter STEM MCQ；**禁评测集蒸馏**）
- Harbor / E2B / Tinker：**非前置**
- 红线不变：`gpu≤1`；`stop≠delete`；权重 **copy into `self/`**；零挂载 shared-storage 整层；**禁** fixture/`harbor_scores.json`、**禁** opus 刷题当关单；synth **禁** eval distillation

## Profiles

| Order | Path | Scope | n | Role |
|---|---|---|---|---|
| 1 (primary / closing) | `eval/profile_seed23_random_100.json` (+ `eval/profile.json` alias) | `full_seed23_random_100` | ≈100 | **closing only** |
| 2 | `eval/profile_medium_n16.json` | `medium_n16_smoke_only` | 16 | **SMOKE ONLY** — not closing |
| 3 | `eval/profile_smoke_n2.json` | `smoke_n2_only` | 2 | **SMOKE ONLY** — not closing |

Closing path: `--profile primary` **OR** `--profile full` → n≈100（identity lookup，不靠 list index）。

## 箱内 dry-run（closing path）

```bash
PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop --dry-run --steps 1 --n-train 16 \
  --profile full
```

CLI `--steps` 默认仍为 **1**（不破坏 dry-run CI）。

## 控制面复现（h-dev-new，closing = full≈100）

```bash
export RSI_BASE_MODEL_SOURCE=/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B
export RSI_DEPLOY_IMAGE=registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/chenguanxu_image:ROLL_0722
RSIBENCH_DATA=/workspace/RSIBench-Data PYTHONPATH=src \
  python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop \
  --profile full --steps 8 --n-train 16 --submit-rjob
# 起 vLLM 后补真评（serve HEVAL + raw jsonl）：
#   --before-base-url http://.../v1 --base-url http://.../v1
# summary 含 letter_nonempty_rate_before/after；infer/raw_{before,after}.jsonl
```

`--profile primary` 与 `--profile full` 等价指向 n≈100。

### Smoke only（非关单）

```bash
# medium n16 — SMOKE ONLY, NOT closing evidence
PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop-medium-smoke \
  --profile medium --dry-run --steps 1 --n-train 16
```

**不宣称涨分**；关单证据必须是 full≈100 HEVAL，不是 n16/n2 smoke。

## 硬阻塞 / 未证

- 箱上无 `RSI_BASE_MODEL_SOURCE` / 无 GPU / 无 `rjob` / 无法解析 `h-dev-new`
- 真 rjob SFT 出 WEIGHTS + 训后 serve → before/after HEVAL on full≈100
- TRAIN 镜像 torch/transformers/peft 可用性
