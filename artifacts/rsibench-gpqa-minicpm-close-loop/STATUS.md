# STATUS — rsibench GPQA MiniCPM close-loop

- time: `2026-09-24 17:47:02 +0800 CST (Asia/Shanghai)`
- tip: `cd83429`
- BOUNDARY: BOUNDARY: package-1 MiniCPM close-loop = synth train → fixed trainer → checkpoint → rsibench_gpqa_heval; NOT opus/full-agent/improve-loop; NOT harbor_scores.json fixture; NOT eval-gold distillation; MiniCPM via RSI_BASE_MODEL_SOURCE / --model-source (no platform default); RSI_BASE_MODEL_SOURCE is control-plane copy source only — Host.copy_base_model_into into mount_space/self/<gen>; worker --base must NOT be /mnt/shared-storage-user/... (zero whole-layer shared-storage mount); infer prompt+parser (FINAL letter / max_tokens≥2048) is parse-fix only — NOT a score-rise /涨分 narrative
- mode: `serve_heval`
- profile_n: `100`
- source_of_truth: `serve_heval_summary.json`
- heval_is_live: `True`

## Stages

- synth: `True` n=4
- train: `True` dry_run=True
- checkpoint: `/workspace/rsi-platform/artifacts/rsibench-gpqa-minicpm-close-loop/checkpoint`
- infer_before: `True`
- infer_after: `True`
- heval_before_agg: `0.5`
- heval_after_agg: `0.43`

## Hard blockers

- RSI_BASE_MODEL_SOURCE / --model-source unset (no platform MiniCPM default; EXAMPLE path is docs-only)
- no local nvidia-smi (box/control-plane node may lack GPU)
- rjob CLI missing on this host (expected on box; ok for --dry-run)
- trainer ran in dry-run only — checkpoint is NOT real WEIGHTS / not closing evidence

## Reproduce

```bash
PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop --dry-run
# control plane (h-dev-new) medium expand-n knife:
export RSI_BASE_MODEL_SOURCE=/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B
export RSI_DEPLOY_IMAGE=registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/chenguanxu_image:ROLL_0722
PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop \
  --profile primary --steps 8 --n-train 16 --submit-rjob
# after serving base / ckpt (control plane GPU) + HEVAL + raw jsonl:
PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop --dry-run \
  --before-base-url http://<base-serve>/v1 --base-url http://<ckpt-serve>/v1
```

## Unproven

- Real before/after HEVAL on trained MiniCPM checkpoint (needs h-dev + weights + GPU lease).
- TRAIN image torch/transformers/peft availability on ROLL_0722.

