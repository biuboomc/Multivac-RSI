# Adapter smoke jobs: what they are and how to collect or delete them

Written before the first job was submitted, so that a job outliving the process
that started it can still be identified, collected and deleted by someone else.
Two jobs were orphaned on 2026-11-02 with nothing recording what they were, and
one of them (`adpsmoke-lmdeploy-20261102-134849-8c5c39-31106331`, which reached
`RSI_RJOB_WORKER_OK` and then died with its agent) is why this file exists.

## What is being run

`scripts/adapter_smoke_platform.py` drives one configured adapter end to end on
a real GPU lease against a real checkpoint: the platform's own lease, transfer
and exec path, the adapter's own `validate_inputs` / worker / `validate_result`.
Three adapters are at `adapter_unverified` in `src/rsiplat/library_catalog.py`
and each needs exactly one such run to reach `smoke_verified`:

| adapter | kind | entry point | config fragment |
| --- | --- | --- | --- |
| `sglang` | inference | `rsiplat.inferencers.sglang:SglangBatchAdapter` | `examples/adapter_smoke/sglang.json` |
| `lmdeploy` | inference | `rsiplat.inferencers.lmdeploy:LmdeployBatchAdapter` | `examples/adapter_smoke/lmdeploy.json` |
| `ms_swift` | training | `rsiplat.trainers.ms_swift:MsSwiftAdapter` | `examples/adapter_smoke/ms_swift.json` |

## The checkpoint

`{site:rsi_root}/source/assets/models/models--Qwen--Qwen3-4B-Instruct-2507`
— a real Qwen3 4B Instruct checkpoint, 8,060,897,511 bytes, already a flat
directory of regular files (no symlinks, which both the artifact store and the
adapter workers refuse).

It is deliberately **not** the 14B checkpoint the library locks used. Both
inference workers sha256 the whole model directory twice, the artifact store
hashes its own copy, and the confined transfer tars the tree and streams it over
ssh, so the model is read five times per run. Measured GPFS read here is
~100 MB/s, which makes 56 GB roughly 50 minutes of hashing alone; 8 GB is about
80 s per pass. The checkpoint still has to be real for the smoke to mean
anything, and this one is.

## Where the libraries come from

No pushed image carries sglang, lmdeploy or ms-swift. Each lives in an offline
venv built by the library-lock work at
`{site:rsi_root}/adapter-venvs/<sglang|lmdeploy|ms_swift>`, and the backend
remounts that parent directory at the lease's `/workspace/mount_space`, so the
config fragment's `python` field is `/workspace/mount_space/<name>/bin/python`.
That is what `--rsi-host-root` and `--mount-dir` below select; do not point them
anywhere else, or the interpreter the configuration names will not exist.

## The command

Run from the worktree root on the control host, with `PYTHONPATH=src`:

    source /etc/profile.d/ssh-init.sh
    PYTHONPATH=src nohup python3 scripts/adapter_smoke_platform.py \
      --site examples/sites/<local site profile>.json \
      --config examples/adapter_smoke/<adapter>.json \
      --kind <inference|training> \
      --model {site:rsi_root}/source/assets/models/models--Qwen--Qwen3-4B-Instruct-2507 \
      --items examples/adapter_smoke/items.json \
      --dataset examples/adapter_smoke/dataset.jsonl \
      --recipe examples/adapter_smoke/recipe.json \
      --run-root {site:rsi_root}/adapter-smoke-runs/<adapter> \
      --rsi-host-root {site:rsi_root} \
      --mount-dir adapter-venvs \
      --receipt artifacts/adapter-smoke/<adapter>.json \
      --charged-group {site:gpu_pool_charged_group} \
      --private-machine '' \
      --job-prefix adpsmoke-<adapter> \
      > {site:rsi_root}/adapter-smoke-runs/<adapter>.log 2>&1 &

`--items` is for an inference adapter, `--dataset`/`--recipe` for a training
one. `--private-machine ''` is required: the shared GPU pool
`{site:gpu_pool_charged_group}` refuses a job with a private-machine selector,
and it also refuses `gpu=0`, so there is no cheap probe of this pool. The lease
in each fragment is one GPU, 4 CPU, 64 GB.

## Job names

Every job this script submits is named `adpsmoke-<adapter>-<stamp>-<hex>` and is
the only job it ever touches. Nothing else in the cluster is `adpsmoke-*`:

    source /etc/profile.d/ssh-init.sh; rjob list 2>&1 | grep adpsmoke

## Collecting a result

* `artifacts/adapter-smoke/<adapter>.json` — the receipt. It is written in a
  `finally`, so it exists even for a failed or refused run, and carries
  `ok`, `exit_code`, `timings_s`, the model sha256, the stdout/stderr tails and,
  when the run passed, the projected output (row count, prompt and completion
  token totals, the first rows' text) or the checkpoint read back.
* `{site:rsi_root}/adapter-smoke-runs/<adapter>.log` — the driver's own stdout,
  with one `STAGE <name> <seconds>` line per stage.
* `{site:rsi_root}/adapter-smoke-runs/<adapter>/run/` — the run tree: the
  artifact store, `compute_device.jsonl` (which lease held which GPU) and the
  backend's per-job log.

## Releasing the GPU

`InferService.run` and `TrainService.run_plan` release the lease in a `finally`,
and the backend's `destroy` runs `rjob stop` — **not** `rjob delete`. So a job
that finished still has a record to clean up, and a job whose driver was killed
mid-lease may still be RUNNING and holding an H200:

    source /etc/profile.d/ssh-init.sh
    rjob get <name>              # STOPPED means the card is already released
    rjob delete <name>           # always, once it is not RUNNING

If the driver process is gone and a job is still RUNNING, delete it: nothing
will ever collect it, and an idle H200 breaks the operator's 40 W rule.

## Measuring the GPU

Inside one of these leases, over the replica's ssh:

    /usr/bin/nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used \
        --format=csv,noheader,nounits

See `docs/GPU_POWER_MEASUREMENT.md` for the measured readings and why
`/usr/local/nvidia/bin/nvidia-smi` is not the path to use.

## What happened (filled in afterwards, 2026-11-02)

All three ran and all three rows are now `smoke_verified`. Five GPU leases were
taken in all, one at a time, and every job this note's prefixes name was
deleted by name; `rjob list | grep adpsmoke` should show nothing of mine. The
one `adpsmoke-lmdeploy-20261102-134849-...` still listed as `Stopped` is the
orphan from the attempt that died on 2026-11-02 before this note existed. It
was not created by this work and holds no device, so it was left alone.

| adapter | leases | result |
| --- | --- | --- |
| `lmdeploy` | 1 | first try; 8 items, 146 prompt and 144 completion tokens |
| `sglang` | 2 | first hung on its own spawned children; guarded, then 155 completion tokens |
| `ms_swift` | 3 | first lost its output to a symlink, second hit a bug in this script, third collected `checkpoint-6` |

Three defects, each of which needed a real model to find, because every
contract test stubs the library:

* `sglang`'s worker had no `__main__` guard, so `Engine`'s spawned children
  re-imported it and died, and the parent held an H200 at 125 W and 0%
  utilization in `pipe_read` until it was killed. Fixed in the adapter.
* `ms_swift` could not hand its output back: ms-swift links
  `<output_dir>/last-checkpoint` on every save and the confined download
  refuses any member that is not a regular file or directory. Fixed in the
  adapter, which now removes links from the output inside the unit.
* This script read `TrainResult.logs`, which does not exist, and threw after a
  run that had trained and passed `validate_result`. Fixed here.

The run trees' 8 GB checkpoint copies were deleted afterwards; the receipts,
logs, device journals and the collected LoRA checkpoint are what remain, and
the receipts are committed under `artifacts/adapter-smoke/`.

One thing to know before reusing this: a `--run-root` that already holds a
`run/` from a previous attempt was always cleared first, so resuming into one
is untested.

## 2026-11-04: the training-contract adapters, and two things that blocked them

Four agents were using the `adpsmoke-` prefix on this day, so **nothing here may
be acted on by prefix** — only by the exact job names below. `rjob` also
rewrites an underscore in a job name (`adpsmoke-megatron_lm-…` comes back as
`adpsmoke-megatron-lm-…`), and `rjob list` / `get` / `delete` cannot see a job
outside the current `KUBEBRAIN_NAMESPACE`: a CPU-pool job is invisible, and
`rjob delete` answers "non-existent" for it, unless `KUBEBRAIN_NAMESPACE` is
set to the CPU namespace first.

### The jobs this work created

| job | pool | what happened |
| --- | --- | --- |
| `adpsmoke-trl-20261104-123740-2ad4e9-61913656` | CPU | refused before the lease: `cannot resolve trusted worker interpreter`, because the driver had no `--worker-python` flag yet. Stopped, holds nothing. |
| `adpsmoke-trl-20261104-124130-a0ccb2-93905590` | CPU | provisioned in 62s, worker printed `RSI_RJOB_WORKER_OK`, then the backend refused the lease with `cannot resolve physical worker interpreter`. This is the sshd finding below. Stopped, holds nothing. |

Both are `Stopped`, so neither holds a device. They are kept rather than deleted
because they are the evidence for the finding below; delete them with
`KUBEBRAIN_NAMESPACE` set to the CPU namespace when that is no longer wanted.

### The CPU pool refused the lease because `namespace` and `ssh_namespace` are two options

Three measurements, in this order. The first two each looked like the answer and
the first one would have condemned twelve images that are probably fine.

**First.** The image `prepare` derives from `python:3.12-slim` carries no
openssh at all — `dpkg -l | grep -c openssh` is 0, there is no `/etc/ssh` and
no `sshd` user — while the GPU base has openssh's own package. The lease of
that image was refused at `cannot resolve physical worker interpreter`
(`adpsmoke-trl-20261104-124130-a0ccb2-93905590`: provisioned in 62s, the worker
printed `RSI_RJOB_WORKER_OK`, then refused). That reads exactly like the
missing openssh.

**Second.** The same smoke, the same CPU pool, a GPU-base-derived trl image
that *does* have openssh: refused at the step before,
`cannot resolve trusted worker interpreter`. Those are the two consecutive
steps of `rjob_rlaunch._channel_for` — `bash -lc 'command -v python3'` over the
replica's ssh, then `readlink -f` on what it returns — and both failures are
that ssh exec returning nothing. So openssh is a real difference between the
bases and it is not the cause.

**Third, and this is the cause.** In the rjob backend `namespace` (where the
job is submitted) and `ssh_namespace` (where the pod is addressed) are
independent options, and this site profile's `rjob_ssh_namespace` is **not**
the CPU pool's namespace. Submitting into the CPU namespace while addressing
the pod in the site's namespace cannot reach it; the two messages above are
just the first two steps that need that ssh. Moving the same image and the same
adapter to the GPU pool — whose namespace *is* the site profile's — leased,
transferred, executed and released without touching anything else.

So this was the caller configuring two namespaces inconsistently, not a
property of the image. What a CPU-pool lease needs is a way to pass the ssh
namespace as well as the submit namespace.

What is still true and independent of all three: no `prepare`-built image had
ever been leased before this. The three smokes that passed on 2026-11-02 leased
the GPU base with the library in a mounted offline venv. After this one, a
GPU-base-derived `prepare` image has been leased; the twelve CPU images built
on `python:3.12-slim` still have not, and the openssh difference is a reason to
expect trouble there rather than a measurement of it.

### What trl needed instead

trl 1.17.1 and peft 0.21.2 resolved against the GPU base, which also had to
pull numpy forward: trl's `pyarrow` 26.0.1 checks `numpy >= 2.0` at import and
the base carries 1.26.4. pip's resolver cannot see that, because pyarrow's
metadata says only `numpy>=1.16.6`; the image build fails at the version probe
with `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4`. The
descriptor pair is `examples/framework_images/resolve_trl_gpu.json` and
`prepare_trl_gpu.json`, and the smoke fragment is
`examples/adapter_smoke/trl.json`.

### Three flags the driver gained

`scripts/adapter_smoke_platform.py` could not reach a CPU-only library image at
all before this. `--namespace` passes the CPU pool's Kubernetes namespace, which
the backend always took; `--train-gpu 0` lets the role table grant a TRAIN lease
with no GPU; `--worker-python` names the interpreter for an image whose login
shell PATH has no `python3`.

### What happened (filled in afterwards, 2026-11-04)

`trl` is `smoke_verified`. Four leases in all, one at a time, every one of them
named below; nothing was deleted, because the first three are the evidence for
the two adapter defects and the namespace finding.

| job | pool | result |
| --- | --- | --- |
| `adpsmoke-trl-20261104-123740-2ad4e9-61913656` | CPU | refused before the lease: the driver had no `--worker-python` yet |
| `adpsmoke-trl-20261104-124130-a0ccb2-93905590` | CPU | refused at `cannot resolve physical worker interpreter` — the namespace finding above |
| `adpsmoke-trl-20261104-131142-a06c72-2970423` | GPU | leased, transferred, ran; died in `datasets.load_dataset` on a single-file dataset path |
| `adpsmoke-trl-20261104-132319-74c81a-327742` | GPU | model on the device, progress bar at 0/6, died on the Triton cross-directory rename |
| `adpsmoke-trl-20261104-132919-dabd36-60152289` | GPU | **exit 0**, 328.6s for the stage, lease released and terminal |

The passing run's numbers, from TRL's own report and from the collected
artifact rather than from the driver: six steps in a 2.824s `train_runtime` at
2.125 steps/s, `train_loss` 4.873, and the loss over the six steps going
4.741, 4.378, 4.775, 3.782, 5.544, 6.018 — noise on 24 rows, not learning,
exactly as ms-swift's own six steps were. The output is at the **root** of the
output directory and not in a `checkpoint-<step>` directory, because
`trl.scripts.sft.main` ends with `trainer.save_model(output_dir)`:
`adapter_config.json` naming peft 0.21.2, `lora_alpha` 16 and `r` 8 over
q/k/v/o, beside a 23,631,240-byte `adapter_model.safetensors` of 288 tensors
and 5,898,240 parameters — a rank-8 LoRA over 36 layers.

That root-saved shape is also why this script's receipt reported
`checkpoints: [], files: []` for a run that had saved a 288-tensor adapter: the
summariser was written for ms-swift's `checkpoint-<step>` layout. It now
reports whichever of the two the output has, and reads a PEFT adapter's tensor
count and parameter total out of the safetensors header, because that is the
number anyone reading the receipt wants.

One more thing to know before reusing this: the driver writes the receipt
itself, and its traceback and run paths name the deployment's own roots, so a
receipt that is going to be committed has to be rewritten with `{site:NAME}`
first — `scripts/site_leak_check.py` catches it, and it caught it twice here.
