# STATUS — rsibench GPQA MiniCPM close-loop

- time: `2026-09-24 15:31:05 +0800 CST (Asia/Shanghai)`
- tip: `6a3c5272827623b646a33fde581a81b73e84be07`
- BOUNDARY: BOUNDARY: package-1 MiniCPM close-loop = synth train → fixed trainer → checkpoint → rsibench_gpqa_heval; NOT opus/full-agent/improve-loop; NOT harbor_scores.json fixture; NOT eval-gold distillation; MiniCPM via RSI_BASE_MODEL_SOURCE / --model-source (no platform default); RSI_BASE_MODEL_SOURCE is control-plane copy source only — Host.copy_base_model_into into mount_space/self/<gen>; worker --base must NOT be /mnt/shared-storage-user/... (zero whole-layer shared-storage mount)
- mode: `dry_run`

## Stages

- synth: `True` n=4
- train: `True` dry_run=True
- checkpoint: `/workspace/rsi-platform/artifacts/rsibench-gpqa-minicpm-close-loop/checkpoint`
- infer_before: `False`
- infer_after: `False`
- heval_before_agg: `None`
- heval_after_agg: `None`

## Hard blockers

- RSI_BASE_MODEL_SOURCE / --model-source unset (no platform MiniCPM default; EXAMPLE path is docs-only)
- no local nvidia-smi (box/control-plane node may lack GPU)
- rjob CLI missing on this host (expected on box; ok for --dry-run)
- trainer ran in dry-run only — checkpoint is NOT real WEIGHTS / not closing evidence
- before HEVAL not run: pass --before-base-url to a served baseline MiniCPM
- after HEVAL not run: pass --base-url to a served post-train MiniCPM (or serve checkpoint on control plane first)

## Reproduce

```bash
PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop --dry-run
# control plane (h-dev-new):
export RSI_BASE_MODEL_SOURCE=/mnt/shared-storage-user/chenguanxu/rsi/models/models--openbmb--MiniCPM5-2B
export RSI_DEPLOY_IMAGE=registry.h.pjlab.org.cn/ailab-ai4good2-ai4good2_gpu/chenguanxu_image:ROLL_0722
PYTHONPATH=src python scripts/rsibench_gpqa_minicpm_close_loop.py \
  --out artifacts/rsibench-gpqa-minicpm-close-loop --steps 1 --submit-rjob
```

## Unproven

- Real before/after HEVAL on trained MiniCPM checkpoint (needs h-dev + weights + GPU lease).
- TRAIN image torch/transformers/peft availability on ROLL_0722.

