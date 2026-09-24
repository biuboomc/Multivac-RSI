# RSIBench-Data GPQA Diamond — task package

Real RSIBench-Data **gpqa_diamond** configuration package (not `demo_control` toy).

> **Package-1 closure (关单定义):** 主 agent **合成 train**（**禁评测集蒸馏**）→ **固定 trainer** 在集群 **rjob** TRAIN lease（**GPU≤1**、**stop≠delete**、零额外挂载，仅平台 RSI 目录 remount / **copy into `self/`**）上训 **target=MiniCPM** → 平台内真 ScoreBackend（`rsibench_gpqa_heval`）评测 **训后 checkpoint** 前后 aggregate。
>
> **Primary eval = medium n=16**（`gpqa_000`..`gpqa_015`）。smoke_n2 保留为非主；full n=100 仅 `--profile full`（**非本 expand-n knife**）。
>
> Target 明示 **MiniCPM5-2B**：须经 `RSI_BASE_MODEL_SOURCE` / `--model-source` **显式**给出。EXAMPLE：`/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B`。**无平台默认焊死。**
>
> **红线：** 权重控制面拷贝 → worker `--base`=`/workspace/mount_space/self/<gen>`；禁整层 shared-storage；禁 fixture/`harbor_scores.json`、禁 opus 刷题当关单。**不宣称涨分。**

Load:

```bash
PYTHONPATH=src .venv/bin/python -c "from rsiplat.task_package import load_task_package; \
p=load_task_package('examples/task_packages/rsibench_gpqa_diamond'); \
print(p.agent.to_dict()['package_id'], p.host.score_backend_name, \
      [(len(ep.items), (ep.raw or {}).get('rsibench',{}).get('scope')) for ep in p.host.eval_profiles])"
```

## ScoreBackend

- **Name**: `rsibench_gpqa_heval`
- **Infer prompt+parser**: close_loop 强制末行 `FINAL: X`、`max_tokens≥2048`；落盘 `infer/raw_*.jsonl`；summary 含 `letter_nonempty_rate_before/after`（**parse-fix，非涨分叙事**）。

## Eval profiles（manifest 顺序）

| Scope | Profile | n | Role |
|---|---|---|---|
| **medium_n16 (primary)** | `eval/profile.json` | 16 | expand-n knife 主评 |
| **smoke_n2** | `eval/profile_smoke_n2.json` | 2 | 非主 smoke |
| **full_seed23_random_100** | `eval/profile_seed23_random_100.json` | 100 | `--profile full` only |

Full Harbor dataset (Host): `/workspace/RSIBench-Data/benchmarks/gpqa_diamond/datasets/seed23_random_100`  
Env: `RSIBENCH_DATA`（默认 `/workspace/RSIBench-Data`）。

## Closure loop（h-dev-new 复现）

```bash
export RSI_BASE_MODEL_SOURCE=/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B
export RSI_DEPLOY_IMAGE=registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/chenguanxu_image:ROLL_0722
RSIBENCH_DATA=/workspace/RSIBench-Data PYTHONPATH=src \
  python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop \
  --profile primary --steps 8 --n-train 16 --submit-rjob
# serve HEVAL + raw jsonl:
#   --before-base-url http://.../v1 --base-url http://.../v1
```

CLI 默认 `--steps 1`（dry-run CI）；medium 文档命令用 `--steps 8`。`--n-train` 默认 16（synth 已扩至 ~24 行 FINAL-letter STEM）。

## Fixed trainer

- `fixed_trainer/train_minicpm_sft_smoke.py`（标签对齐 `FINAL: X`）
- Task Spec：`fixed_recipe_cmd` + `roles.train.max_gpu=1`
