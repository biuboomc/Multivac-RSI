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
