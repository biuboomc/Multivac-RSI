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

## The CPU variant (added 2026-11-04 by the `mlx_lm` run)

`mlx_lm` is the first adapter here whose library has no GPU build on this
platform: Linux gets `mlx-cpu`, the pinned digest's `mx.default_device()` is
`Device(cpu, 0)`, and `MlxLmBatchAdapter.__post_init__` refuses a lease whose
`gpu` is not 0 so that a card cannot be leased and held at idle. That changes
three things about the command above, and two of them are flags this script did
not have.

* The pool. A `gpu=0` job goes to the CPU group, which needs all three of
  `--charged-group <cpu group> --namespace <cpu namespace> --private-machine group`
  — the opposite of the GPU pool, which refuses a private-machine selector and
  refuses `gpu=0`. The two values are site values; they live in the site
  profile's `values` as `cpu_charged_group` and `cpu_namespace`.
* `--worker-python`. The backend resolves the unit's trusted interpreter with
  `bash -lc 'command -v python3'` and, by design, refuses rather than guessing
  when that fails. It fails in the library images built on the `python@sha256:…`
  base, so pass `/usr/local/bin/python` (or `/usr/local/bin/python3.12`). This
  is the same symptom `docs/CONFIGURED_WORKER_PYTHON.md` records for the ROLL
  digest; the flag keys it to the one image the run leases.
* `--ssh-namespace`, which defaults to `--namespace`. The backend keeps
  `namespace` (the submit, and `KUBEBRAIN_NAMESPACE` for every observation) and
  `ssh_namespace` (what the relay's ssh user is built from) as independent
  options, and the site profile supplies the latter. Without this the run leases
  a unit in the right namespace and then addresses the pod in the site's one,
  and the only symptom is

      <replica>.<user>.<site namespace>.pod@<gateway>: Permission denied (publickey)

  one stage in, which reads as a key problem. That cost two leases here before
  it was instrumented.

Also worth knowing: `rjob get`/`logs`/`stop`/`delete` take no `--namespace` and
read `KUBEBRAIN_NAMESPACE`, so a job submitted into the CPU namespace is
invisible — and `rjob delete` will call it non-existent — unless that variable
is exported with the same value. And `rjob` rewrites `_` to `-` in a job name
and appends a suffix, so query by the name it prints rather than the one you
asked for.

The run itself: `adpsmoke-mlx-lm-20261104-130059-8787bb-60834699`, one CPU job
at 4 CPU and 64 GB, exit 0, lease released and terminal, 554.5s. 8 items, 146
prompt tokens — the same 146 the sglang and lmdeploy adapters measured on these
same items — and 109 completion tokens; all eight answers right. The generation
dominated the lease rather than the 8 GB transfer, which is the reverse of every
GPU adapter here: four CPUs give about 0.4 output tokens/s.

## Driving a prebuilt image somebody else built (added 2026-11-04 by `tgi`)

Six GPU leases produced one passing TGI run. The five failures were all the
same shape -- something the image declares about itself that does not survive
the trip into a lease -- so they are listed in order, because the next prebuilt
image will hit the same list rather than TGI's specifics.

1. `text-generation-launcher: error while loading shared libraries:
   libpython3.11.so.1.0`. **An ssh exec into the pod carries none of the
   image's `ENV`.** The platform runs the worker's argv over ssh, and an ssh
   session's environment comes from the host's login files, so every variable
   in `docker image inspect --format '{{json .Config.Env}}'` is simply absent.
   This is also why `worker_python` cannot be discovered in such an image:
   `PATH` has no `/usr/src/.venv/bin` either.
2. `ModuleNotFoundError: No module named 'punica_sgmv'` with a
   `LocalEntryNotFoundError` under it, which reads as an offline problem and is
   not one: `kernels.utils.load_kernel` passes `local_files_only=True`
   unconditionally, and the image had pre-downloaded the kernel and declared
   `HF_KERNELS_CACHE=/kernels` to find it. Three hand-picked variables were not
   enough and two invented ones (`HF_HOME`, `HUGGINGFACE_HUB_CACHE` pointed at
   empty `/tmp` paths) actively broke it. **Transcribe the whole declared
   environment** into the adapter's `server_env`, and say which entries you
   left out and why.
3. `OSError: [Errno 18] Invalid cross-device link` from Triton, publishing
   `cuda_utils.so` from `<key>/tmp.pid_<n>_<uuid>/` into `<key>/`. Moving the
   cache to the pod's own disk did **not** help -- the location was never the
   problem. Landlock ABI 1 has no `ACCESS_FS_REFER`, so a rename is allowed
   only *within one directory*. Use the platform's own
   `runtime_compat/triton_cache.py` through a `triton_cache_manager:
   same_directory` field, as the sglang and vLLM adapters do. For a server
   whose workers are started by something other than Python, export it into the
   environment handed to that server rather than into `os.environ`.
4. An empty `details.prefill` on a request the router answered in 150ms with
   both `details` and `decoder_input_details` echoed back. The switch was a
   launcher flag, `--enable-prefill-logprobs`. The lesson is not about TGI: the
   claim that the request flag was sufficient came from a probe that had only
   ever sent the *other* flag, so it was an inference wearing a measurement's
   clothes.

The adapter reported all five precisely -- each failure named its own cause in
`stderr_tail` with the server's own output in `stdout_tail` -- which is the
argument for a worker that refuses rather than one that carries on. A run that
had skipped the prefill check would have returned eight plausible answers and
no evidence that the prompts it measured were the prompts it sent.

The run that passed: `adpsmoke-tgi-20261104-161003-b4ef5c-3868637`, one GPU,
4 CPU, 64 GB, exit 0, lease released and terminal, 275.9s. 8 items, **146
prompt and 109 completion tokens -- the same two numbers the MLX-LM run
measured on the same checkpoint and the same items**, and the same answers,
which is a cross-check between two unrelated engines rather than a coincidence
worth ignoring.

## Rows this work did not land, and what each is blocked on

Measured on 2026-11-04 inside each row's own pinned digest, so that none of
these is an opinion. The detail is in each catalog row.

| row | job | blocked on |
| --- | --- | --- |
| `llama_cpp` | `adpsmoke-llama-cppprobe-20261104-124856-37404610` | an input asset. No `.gguf` exists anywhere on this deployment, and the image can neither load a safetensors checkpoint nor convert one |
| `ollama` | `adpsmoke-ollamaprobe-20261104-124857-38787039` | the same missing GGUF, or an MLX runtime library the image lacks for its safetensors importer |
| `ray_serve` | none | the image-push lane: there is no pushed image and no image descriptor, so no digest for a lease to name |
