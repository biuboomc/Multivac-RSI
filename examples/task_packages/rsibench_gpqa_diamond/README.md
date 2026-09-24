# RSIBench-Data GPQA Diamond — task package

Real RSIBench-Data **gpqa_diamond** configuration package (not `demo_control` toy).

> **Package-1 closure (关单定义):** 主 agent **合成 train**（**禁评测集蒸馏** / 禁用 eval profile gold 当训练标签）→ **固定 trainer** 在集群 **rjob** TRAIN lease（GPU≤1、stop≠delete、零额外挂载，仅平台 RSI 目录 remount）上训 **target=MiniCPM** → 平台内真 ScoreBackend（`rsibench_gpqa_heval`）评测 **训后 checkpoint**，比较 checkpoint **前后** aggregate。
>
> Target 明示 **MiniCPM5-2B**：须经环境变量 `RSI_BASE_MODEL_SOURCE` 或 package `extra.base_model_source` / `--model-source` **显式**给出。EXAMPLE 历史路径仅作文档参考：`/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B`。**无平台默认焊死。**
>
> **权重路径红线：** `RSI_BASE_MODEL_SOURCE` / `--model-source` **仅控制面拷贝源**；Host 经 `copy_base_model_into` 写入平台 RSI 目录 `self/<gen>/`，worker `--base` 只吃 `/workspace/mount_space/self/<gen>`。**禁止**把 `/mnt/shared-storage-user/...` 原样当 worker `--base`，**禁止**挂整层 shared-storage。
>
> **非关单通路（勿交差）：** `scripts/smoke_rsibench_gpqa_diamond_full.py`、`artifacts/rsibench-gpqa-diamond-full-agent/`、`scripts/smoke_rsibench_gpqa_diamond_improve_loop.py`、tip `bf4756e`（opus×answers）、以及 `artifacts/rsibench-gpqa-framework-model-score-*`（**未训** MiniCPM serve+HEVAL 基线参考）均为 pathway / 基线证据，**不是**包1关单。

Load:

```bash
PYTHONPATH=src .venv/bin/python -c "from rsiplat.task_package import load_task_package; \
p=load_task_package('examples/task_packages/rsibench_gpqa_diamond'); \
print(p.agent.to_dict()['package_id'], p.host.score_backend_name, \
      [(len(ep.items), (ep.raw or {}).get('rsibench',{}).get('scope')) for ep in p.host.eval_profiles])"
```

## ScoreBackend

- **Name**: `rsibench_gpqa_heval`
- **Class**: `rsiplat.score_backends.rsibench_gpqa_heval.RsibenchGpqaHevalBackend`
- **Path**: checkpoint/weights → infer → `answers.json` → `HevalService.run_observe`（Host）
- **Forbidden as closing evidence**: `harbor_scores.json` fixture / stub scores；opus 刷题 / Host 灌答
- **Infer prompt+parser**: close_loop `_infer_openai` 强制末行 `FINAL: X`、`max_tokens≥2048`、T=0、尽量关 thinking；`_extract_letter` 优先 FINAL；落盘 `infer/raw_*.jsonl`（**parse-fix，非涨分叙事**）。

Gold stays Host-only. Agent projections must pass `assert_no_host_leak`.

## Harbor / E2B / Tinker

**非前置。** 关单不依赖 `TINKER_API_KEY` / `E2B_API_KEY` / Harbor 云评。上游 RSIBench-Data 的 Tinker/E2B 工具链可作旁路实验，但**不能**替代平台内 rjob 训 MiniCPM + `rsibench_gpqa_heval` 关单路径。

## Subset smoke vs full-profile pathway

| Scope | Split / profile | n | Script / artifacts |
|---|---|---|---|
| **Package-1 closure smoke** | primary `smoke_subset` | 2 | `scripts/rsibench_gpqa_minicpm_close_loop.py` → synth → rjob SFT → before/after HEVAL |
| **Subset package smoke**（通路） | `gpqa_001`+`gpqa_004` | 2 | `scripts/smoke_rsibench_gpqa_diamond_package.py` |
| **Full-profile pathway**（**非关单**） | `seed23_random_100` | ≈100 | `scripts/smoke_rsibench_gpqa_diamond_full.py` |

Full Harbor dataset path (Host): `/workspace/RSIBench-Data/benchmarks/gpqa_diamond/datasets/seed23_random_100`  
Env: `RSIBENCH_DATA`（默认 `/workspace/RSIBench-Data`）。

## Closure loop（复现）

在 **h-dev-new** 控制面（见 `docs/TEST_SAFETY.md`；agent box 通常无法解析集群）：

```bash
export RSI_BASE_MODEL_SOURCE=/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B
export RSI_DEPLOY_IMAGE=registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/chenguanxu_image:ROLL_0722
RSIBENCH_DATA=/workspace/RSIBench-Data PYTHONPATH=src \
  python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop \
  --steps 1 --profile primary
```

箱内无 GPU / 无权重 / 无 h-dev 时：同一脚本会落盘合成数据 + 配置，并在 `STATUS.md` 写明硬阻塞（**不伪造分数**）。

## Fixed trainer

- 入口：`examples/task_packages/rsibench_gpqa_diamond/fixed_trainer/train_minicpm_sft_smoke.py`
- Task Spec：`fixed_recipe_cmd` + `roles.train.max_gpu=1`（agent 仍 `max_gpu=0`）
- 契约：跟 `docs/ADAPTER_CONTRACT.md` / `TEST_SAFETY.md` / `RjobRlaunchBackend`（GPU≤1、release=stop、仅平台 RSI remount）
