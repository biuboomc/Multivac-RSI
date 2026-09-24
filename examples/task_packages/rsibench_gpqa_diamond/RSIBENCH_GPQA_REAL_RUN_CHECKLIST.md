# RSIBench GPQA Diamond 真跑 checklist（MiniCPM + rjob 关单）

> 本清单描述 **包1关单**：合成 train → rjob 训 MiniCPM → checkpoint 前后真 HEVAL。
> `smoke_rsibench_gpqa_diamond_full.py`、full-agent、improve-loop、tip `bf4756e` 是通路证据，**不是关单**。
> Harbor / E2B / Tinker **非前置**（缺 key 不阻塞本关单路径）。

## 本机 / 控制面状态（2026-09-24，Asia/Shanghai）

| 检查项 | 箱（Cursor box） | 控制面 `h-dev-new`（经 Mac） |
|---|---|---|
| `RSI_BASE_MODEL_SOURCE` / MiniCPM 权重 | **不可见**（无 `/mnt/shared-storage-user/...`） | **可见**（≈4.7G MiniCPM5-2B） |
| `rjob` CLI | 无 | 有（`~/.local/bin/rjob`） |
| 解析 `h-dev-new` | 失败 | 本机即控制面 |
| 本地 GPU（控制面节点） | 无 | 控制面无 `nvidia-smi`；GPU 在 rjob worker |
| `TINKER_API_KEY` / `E2B_API_KEY` | 无关单前置 | 无关单前置 |

## 权重路径红线（零挂载）

- 控制面：`RSI_BASE_MODEL_SOURCE` / `--model-source` 仅作 Host `copy_base_model_into` 源。
- worker：`--base` / `base_ref` = `/workspace/mount_space/self/<gen>`（平台 RSI remount）。
- **禁止** worker 直接吃 `/mnt/shared-storage-user/...`；**禁止**挂整层 shared-storage。
- close_loop 顺序：`ensure_platform_rsi_dir` → copy → `submit_job`（TRAIN remount 同一 `name`）。

## 最小真跑步骤（关单）

1. 在 **h-dev-new**（或 Mac→ssh）准备显式环境（**勿**依赖平台焊死默认）：

   ```bash
   export RSI_BASE_MODEL_SOURCE=/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B
   export RSI_DEPLOY_IMAGE=registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/chenguanxu_image:ROLL_0722
   ```

2. 同步本仓库到控制面工作目录（勿把密钥写入 git / artifacts）。

3. 跑闭环 smoke（primary profile n=2，1 step SFT）：

   ```bash
   cd /path/to/rsi-platform
   RSIBENCH_DATA=/workspace/RSIBench-Data PYTHONPATH=src \
     python scripts/rsibench_gpqa_minicpm_close_loop.py \
     --out artifacts/rsibench-gpqa-minicpm-close-loop \
     --steps 1 --profile primary --submit-rjob
   ```

4. 验收：`STATUS.md` / `summary.json` 含 **before_agg** 与 **after_agg**（真 `rsibench_gpqa_heval`，禁 `harbor_scores.json` fixture）。

## 硬阻塞（箱内执行时）

- 箱无法解析 / SSH 到 `h-dev-new`（见 `docs/TEST_SAFETY.md`：真 rjob 须控制面）。
- 箱上 MiniCPM 权重路径不可见；`RSI_BASE_MODEL_SOURCE` 未设且无平台默认。
- 箱无 GPU；1-step 真训须 rjob TRAIN lease（gpu=1）。
- 训练镜像须含 `torch` / `transformers`（及可选 `peft`）；若 `ROLL_0722` 缺依赖，需另备 TRAIN 镜像并经 `RSI_TRAIN_IMAGE` / `--image` 显式传入。

## 非关单（勿当作关单证）

- opus / full-agent / improve-loop 刷 `answers.json`
- 未训 MiniCPM serve 基线（`artifacts/rsibench-gpqa-framework-model-score-*`）
- Tinker 训 Qwen + E2B/Harbor 评测叙事（已废弃为关单定义）
## Infer prompt+parser（刀 B）

关单 infer 用 `FINAL: X` + `max_tokens≥2048` + T=0 + `enable_thinking=false`；parser 优先 FINAL；`artifacts/.../infer/raw_{before,after}.jsonl` 验空 letter。 **仍非涨分叙事**。

