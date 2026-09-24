# STATUS — package rsibench-gpqa-diamond（MiniCPM + rjob 关单）

- **Primary eval**：**medium n=16**（`gpqa_000`..`gpqa_015`，`eval/profile.json` / scope `medium_n16`）
- **Smoke n=2**：保留为非主 profile（`eval/profile_smoke_n2.json`，`gpqa_001`+`gpqa_004`）
- **Full n=100**：仅 `--profile full` / `eval/profile_seed23_random_100.json`（**非本 expand-n knife**）
- 关单定义：合成 train → 固定 trainer（rjob **gpu≤1**）训 MiniCPM → `rsibench_gpqa_heval` checkpoint 前后分
- 入口：`scripts/rsibench_gpqa_minicpm_close_loop.py`
- 固定 trainer：`fixed_trainer/train_minicpm_sft_smoke.py`
- 合成：`scripts/synthesize_rsibench_train_smoke.py`（已扩至 ~24 行 FINAL-letter STEM MCQ；**禁评测集蒸馏**）
- Harbor / E2B / Tinker：**非前置**
- 红线不变：`gpu≤1`；`stop≠delete`；权重 **copy into `self/`**；零挂载 shared-storage 整层；**禁** fixture/`harbor_scores.json`、**禁** opus 刷题当关单

## Profiles

| Order | Path | Scope | n | Role |
|---|---|---|---|---|
| 1 (primary) | `eval/profile.json` | `medium_n16` | 16 | expand-n knife 主评 |
| 2 | `eval/profile_smoke_n2.json` | `smoke_n2` | 2 | 非主 smoke |
| 3 | `eval/profile_seed23_random_100.json` | `full_seed23_random_100` | 100 | full only |

## 箱内 dry-run

```bash
PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop --dry-run --steps 1 --n-train 16
```

CLI `--steps` 默认仍为 **1**（不破坏 dry-run CI）；medium 真跑文档命令用 **8**。

## 控制面复现（h-dev-new，medium expand-n）

```bash
export RSI_BASE_MODEL_SOURCE=/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B
export RSI_DEPLOY_IMAGE=registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/chenguanxu_image:ROLL_0722
RSIBENCH_DATA=/workspace/RSIBench-Data PYTHONPATH=src \
  python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop \
  --profile primary --steps 8 --n-train 16 --submit-rjob
# 起 vLLM 后补真评（serve HEVAL + raw jsonl）：
#   --before-base-url http://.../v1 --base-url http://.../v1
# summary 含 letter_nonempty_rate_before/after；infer/raw_{before,after}.jsonl
```

**不宣称涨分**；本刀是 expand-n + FINAL 格式强化，不是 score-rise 叙事。

## 硬阻塞 / 未证

- 箱上无 `RSI_BASE_MODEL_SOURCE` / 无 GPU / 无 `rjob` / 无法解析 `h-dev-new`
- 真 rjob 8-step SFT 出 WEIGHTS + 训后 serve → before/after HEVAL
- TRAIN 镜像 torch/transformers/peft 可用性
