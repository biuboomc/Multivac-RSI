# RSIBench GPQA Diamond 真跑 checklist

> **Dean 硬纠偏（2026-09-24）：脚本 ≠ 关单。**
> `scripts/rsibench_gpqa_minicpm_close_loop.py` 与 `artifacts/rsibench-gpqa-minicpm-close-loop/**`
> （含 0.5→0.43 等）= **pathway-only**，**不算包1关单**。

## 包1关单验收（验证 SoT）

**PASS 必须同时满足：**

1. **harness 主 agent 轨迹**（会话 / trajectory / 工具调用记录可复核）
2. 路径形态：`observe` → 合成 train（禁蒸馏）→ 训 **target MiniCPM**（非主 agent 自改）→ **`eval last-result`**
3. 金标 **Host-only**；真 `rsibench_gpqa_heval`；禁 fixture / `harbor_scores.json`
4. 评测规模：closing 认 **full seed23_random_100 ≈100**（n16/n2 最多冒烟）

**FAIL（不得关单）：**

- 仅有 `*_close_loop.py` / `serve_heval_summary.json` / close_loop `summary.json`，**无** harness 轨迹
- 契约：`python -c "from rsiplat.closing_sot import assess_closing_sot; print(assess_closing_sot('artifacts/...'))"` → close_loop-only 必须 FAIL
- KeepGoal / agent own-loop / 主 agent 自改 scaffold 当作关单叙事
- opus / improve-loop 刷 `answers.json`
- 把 pathway 分数（含 0.5→0.43）写成关单或涨分

## pathway-only 通路（算力冒烟，非关单）

红线仍适用：`gpu≤1`、`stop≠delete`、Host→`self/`、零挂载整层 shared-storage、synth 禁蒸馏。

```bash
# PATHWAY ONLY — NOT package-1 closing
export RSI_BASE_MODEL_SOURCE=/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B
RSIBENCH_DATA=/workspace/RSIBench-Data PYTHONPATH=src \
  python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop \
  --profile primary --steps 8 --n-train 16 --submit-rjob
```

## Profiles

1. `eval/profile_seed23_random_100.json` — ≈100（关单评测规模；仍须 harness）
2. `eval/profile_medium_n16.json` — SMOKE ONLY
3. `eval/profile_smoke_n2.json` — SMOKE ONLY

## 自改边界

- **允许关单叙事：** 主 agent 驱动对 **target=MiniCPM** 的训/合并权重
- **禁止关单叙事：** 主 agent KeepGoal / own-loop 自改自身；脚本代跑无 harness 轨迹
