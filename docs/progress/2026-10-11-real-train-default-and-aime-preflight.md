# Real lease default resolution and next-task preparation

Fresh GPQA episode `2fd179dfd9` crossed the prior image rejection. Its actual
Agent request omitted image; gate audit at10:02:25 UTC granted TRAIN lease
`lease-6d1b79bc1d51`. Subsequent lease waits succeeded. This is real default-image
admission evidence, not proof of successful training.

The native transcript shows the Agent wrote placeholder Question/Answer rows,
called the trainer directly in its CPU worker instead of connecting to the TRAIN
lease, and invented an unsupported `--dry-run`. Weight submissions were refused
for missing metadata and an incomplete reference evaluation. There are zero
accepted candidates. Native turn/end reports `completed`; the platform outcome
is `continuation_missing`, one turn, not an explicit Agent stop or budget limit.
No max-step failure was observed; inspecting the SDK run signature and installed
wrapper found no usable max-step setting. This does not prove absence of limits
in every upstream component and is not grounds to relax them.

The baseline drained and controller exited. All four corresponding scheduler
jobs were separately observed Stopped: Driver175456, Actor175805, reference175945
and TRAIN180222. Actual model tokens including startup probes:723723. Raw session
and checkpoint remain, and no Host research continuation or samples were added.

AIME local-Driver configuration is prepared through the same configuration-based
operator assembly. Read-only preflight `aime-local-preflight-20261011-31b2c474e7`
validated pinned upstream code/template, initial weights, official30 cache and
receipt, offline evaluator capabilities, final_model contract and fingerprint.
No models, GPUs, leases or research iterations were launched. The configured
root allowance is wall72000s, GPU144000s (original target allowance plus explicit
Driver allowance), max2 concurrent GPUs and1 GPU per lease. Public DEPLOY is open
only for the Driver; the AIME plugin retains its private offline execution policy.
This preflight is not AIME research acceptance.

The larger pinned Driver download PID1941354 is still live, with14/16 safetensors
shards verified at the last check. It has no GPU or model calls. Deployment waits
for a complete successful receipt and must preserve context262144/output128000.
No second Driver GPU is allocated concurrently with the prior episode.

Download completed successfully: all selected files total61079846238 bytes,
model_type=qwen3_moe, declared context262144, pinned revision
`144afc2f379b542fdd4e85a1fcd5e1f79112d95d`. Each file size and LFS/Git identity
was verified. Receipt is archived under `docs/evidence/2026-10-11-moe-driver-assets.json`.
This remains asset evidence, not inference capacity evidence.

Fresh episode `gpqa-local-driver-20261011-d0f4ab340e`, controller1944460, launched
through the same configuration-based utility after asset rehashing. One Driver
GPU/8CPU/128GiB, context262144, output128000 and timeout7200s; MiniCPM, complete
training input and full100 five-round task unchanged. Startup must prove the
configured service bounds and tool-history transport before research calls.
Single-GPU readiness and accepted candidates are pending.
