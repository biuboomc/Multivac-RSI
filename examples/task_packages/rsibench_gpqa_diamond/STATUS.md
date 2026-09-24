# STATUS — package rsibench-gpqa-diamond（MiniCPM + rjob 关单）

- 关单定义：合成 train → 固定 trainer（rjob gpu≤1）训 MiniCPM → `rsibench_gpqa_heval` checkpoint 前后分
- 入口：`scripts/rsibench_gpqa_minicpm_close_loop.py`
- 固定 trainer：`fixed_trainer/train_minicpm_sft_smoke.py`
- 合成：`scripts/synthesize_rsibench_train_smoke.py`
- Harbor / E2B / Tinker：**非前置**
- 权重红线：`RSI_BASE_MODEL_SOURCE` 仅控制面拷贝；worker `--base`=`mount_space/self/<gen>`；零挂载 shared-storage 整层
- opus / full-agent / improve-loop：**非关单**

## 箱内 dry-run（2026-09-24 14:53 CST / Asia/Shanghai）

```bash
PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop --dry-run --steps 1
```

结果：`synth_ok=true`，`train_ok=true`（dry-run 布局），`before_agg=null`，`after_agg=null`（**未伪造分**）。

硬阻塞：
- 箱上 `RSI_BASE_MODEL_SOURCE` 未设 / MiniCPM 权重不可见
- 无 `nvidia-smi` / 无 `rjob` CLI
- 无法解析 `h-dev-new`（真训须控制面，见 `docs/TEST_SAFETY.md`）
- 无 `--before-base-url` / `--base-url` → 真 HEVAL 未跑

## 控制面复现（h-dev-new）

```bash
export RSI_BASE_MODEL_SOURCE=/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B
export RSI_DEPLOY_IMAGE=registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/chenguanxu_image:ROLL_0722
PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop --steps 1 --submit-rjob
# 起 vLLM 后补真评：
#   --before-base-url http://... --base-url http://...
```

## 未证边界

- 真 rjob 1-step SFT 成功出 WEIGHTS
- 训后 serve → infer → before/after aggregate
- TRAIN 镜像是否含 torch/transformers/peft
## Infer prompt+parser（刀 B，parse-fix）

- `scripts/rsibench_gpqa_minicpm_close_loop.py`：user prompt 强制末行 `FINAL: X`；`max_tokens=2048`；`temperature=0.0`；`chat_template_kwargs.enable_thinking=false`；`_extract_letter` 优先 `FINAL:` → Answer/Final → 末尾独立字母；写出 `infer/raw_{before,after}.jsonl`。 **仍非涨分叙事**（只修空 letter / 可解析性）。

