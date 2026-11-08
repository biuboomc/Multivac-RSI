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
## Evaluation adapters, 2026-11-04

`scripts/adapter_smoke_platform.py` does **not** cover these. Its `--kind`
accepts only `inference` and `training`, and the gap is not an oversight:
`CommandEvaluationAdapter.score` runs the evaluator with `subprocess.run` in
the calling process, so an evaluation adapter has no worker to send to a lease.
An evaluation smoke is therefore the other way round — **the adapter's own
process goes into the library's image** — and the driver is a small script per
library under `{site:rsi_root}/adapter-smoke-runs/<library>/`.

### Job names and namespaces

| job | pool | namespace | what |
| --- | --- | --- | --- |
| `adpsmoke-deepeval-20261104-115439-4d819a-80248469` | CPU | `{site:cpu_namespace}` | probe: image, GPFS mount, endpoint reachability |
| `adpsmoke-deepeval-20261104-115903-11aa49-44167827` | CPU | `{site:cpu_namespace}` | the scoring run; `smoke_verified` |
| `adpsmoke-lmms-eval-20261104-121254-e3edfc-74-a7f9d` | CPU | `{site:cpu_namespace}` | `gpu=0` wiring probe on the GPU base |
| `adpsmoke-lmms-eval-20261104-122533-c62c42-34-b4bb2` | GPU | default | first scoring attempt; refused on the shard paths, one H200 |
| `adpsmoke-lmms-eval-20261104-124140-ef93a9-98-5c613` | GPU | default | the scoring run; `smoke_verified`, one H200 |
| `adpsmoke-ragas-20261104-130455-5afef8-1354538` | CPU | `{site:cpu_namespace}` | the scoring run; `smoke_verified`, first try |
| `adpsmoke-lighteval-20261104-131821-7c4484-2157774` | CPU | `{site:cpu_namespace}` | the scoring run; `smoke_verified`, first try |
| `adpsmoke-evalscope-20261104-133008-0863d5-9622261` | CPU | `{site:cpu_namespace}` | failed: `-m evalscope` -- the distribution ships no `evalscope/__main__.py` |
| `adpsmoke-evalscope-20261104-133138-7c157b-99080674` | CPU | `{site:cpu_namespace}` | failed: `--eval-type server`, which 1.14.1 does not define; its error named the twelve it does |
| `adpsmoke-evalscope-20261104-133352-c38be8-32828750` | CPU | `{site:cpu_namespace}` | scored, and reading it is what found the metric collapse and the silent BLEU zero |
| `adpsmoke-evalscope-20261104-134027-9643da-28598298` | CPU | `{site:cpu_namespace}` | the scoring run this receipt is from; `smoke_verified` |

Two things about these names and how to see them again:

* **`rjob list`, `get`, `logs`, `delete` and `stop` have no namespace flag.**
  They resolve it from `KUBEBRAIN_NAMESPACE`, so a job submitted to the CPU
  pool with `--namespace` is **invisible** to them by default and `rjob delete`
  answers "non-existent". Every observation of a CPU-pool job above needs
  `export KUBEBRAIN_NAMESPACE={site:cpu_namespace}` first. The GPU job is in
  the default namespace and needs the variable *unset*. The rjob backend
  already records this in `_rjob_env`; it is repeated here because the first
  check of these jobs read an empty `rjob list` as "the job never existed".
* **`rjob` rewrites an underscore in a job name.** `adpsmoke-lmms_eval-...`
  was normalized to `adpsmoke-lmms-eval-...-74-a7f9d`. So the name a submitter
  prints is not the name the cluster uses: capture it from the submit output.

### Collecting and cleaning up

    source /etc/profile.d/ssh-init.sh
    export KUBEBRAIN_NAMESPACE={site:cpu_namespace}   # CPU jobs only
    rjob list | grep adpsmoke
    rjob get <name>                                   # Succeeded means it is done
    rjob delete <name>                                # once it is not RUNNING

The CPU jobs are one-shot `rjob submit -- <command>`: they exit on their own
and hold no device. The GPU job holds an H200 for the length of one
`lmms-eval` run, and its driver has `timeout_s` 3300, so if it is still
RUNNING well past that the adapter is not what is holding it — check it and
delete it, because an idle H200 breaks the 40 W rule.

`adpsmoke-lmdeploy-20261102-134849-...` still listed as `Stopped` is the 11-02
orphan the top of this file describes. It was not created by this work.

Every job above is a one-shot `rjob submit -- <command>`: the command exits and
the job goes `Succeeded`, so none of them needs stopping and none holds a
device after it finishes. That includes the GPU jobs, and it is worth saying
plainly, because a `Succeeded` job here does **not** mean the smoke passed --
the driver writes its receipt in a `finally` and exits 0 either way. Read
`ok` in the receipt, not the job state. The first GPU attempt is exactly this
case: `Succeeded`, card released, `ok: false`.

### Outcome

| adapter | leases | result |
| --- | --- | --- |
| `deepeval` | 2 CPU (one probe, one scoring) | first try; 1.0 / 0.0 over the configured judge, `smoke_verified` |
| `lmms_eval` | 1 CPU probe + 2 H200 | third try; `exact_match` 0.825, stderr 0.0608, which is the library lock's own number exactly, `smoke_verified` |
| `ragas` | 1 CPU | first try; 1.0 / 0.0 grounded vs invented, the library lock's own pair, `smoke_verified` |
| `lighteval` | 1 CPU | first try; `extractive_match` 0.75 over 4 gsm8k samples -- NOT the lock's 1.0, and see the receipt for why that is expected rather than wrong, `smoke_verified` |
| `vlmevalkit` | none spent | adapter + 48 tests landed, NEVER DRIVEN, so `adapter_unverified`. The judge block this row recorded is resolved; the real block is that it is the only eval row with no pushed image, and its locked wheels, subject checkpoint, benchmark TSV and saved predictions are all gone from storage too. A real smoke is an image build plus three refetches plus one GPU lease |
| `opencompass` | 4 CPU x2 + 2 probes | two tries; score 100.00 over the five-item set, which reproduces the lock's own 100.0. Its config is Python and mmengine parses rather than runs it, refusing any non-`read_base` `with` block, so the configured values go in as one JSON literal with a parse-and-read-back check. `smoke_verified` |
| `tau_bench` | 4 CPU x2 + 1 probe | two tries; retail task 0 scored reward 1.0 over a 24-turn trajectory, reproducing the lock. The environment owns the score. First try was lost to tau-bench interpolating `user_model` raw into its checkpoint filename -- a `provider/model` name puts a path separator in it and the save fails after the trajectory has been scored. `smoke_verified` |
| `evalscope` | 4 CPU | four tries; Rouge-L recall 0.3333 over 3 `general_qa` rows, the metric the library itself names primary. Corrects the lock in one place (`eval_type` is `openai_api`, not `server`, which 1.14.1 does not define) and fixed two adapter defects it exposed: thirteen metrics collapsing onto one key, and BLEU's offline `0.0` being indistinguishable from a real zero. `smoke_verified` |

Both rows were `library_locked` or `adapter_unverified` before this and are
`smoke_verified` now. The `gpu=0` probe on the GPU base image is the part worth
reusing: it costs no card and it caught a `model_args` key the library does not
accept, which would otherwise have been a wasted H200.

### Receipts

* `artifacts/adapter-smoke/deepeval.json` — committed.
* `{site:rsi_root}/adapter-smoke-runs/deepeval-eval/` — driver, submitter, run tree.
* `{site:rsi_root}/adapter-smoke-runs/lmms-eval-run/` — same for lmms-eval.
* `{site:rsi_root}/adapter-smoke-runs/lmms-eval-assets/` — the refetched
  Qwen2.5-VL-3B-Instruct checkpoint (7,520,919,614 bytes), the two AI2D test
  parquet shards (62,292,686 and 77,173,738 bytes, identical to the library
  lock's record) and the `ai2d_cached` task directory rebuilt from the wheel's
  own `ai2d.yaml` and `utils.py`. **These are inputs, not outputs**: the lock's
  copies had been collected, and refetching them needs the mihomo relay because
  the platform's egress proxy does not reach huggingface.co.

### One configuration fact that cost a job

`lmms_eval`'s `qwen2_5_vl` class ends its `__init__` with
`assert kwargs == {}`, so **every** `model_args` key has to be one it declares.
`dtype` is not one of them — `max_pixels`, `min_pixels`, `attn_implementation`,
`device_map`, `system_prompt` and `batch_size` are. The `gpu=0` wiring probe is
what found this, which is the argument for running one before taking a card:
it reached model construction, proved the install, the adapter, the rendered
argv, `--include_path` and the custom offline task all work, and cost no GPU.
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

## Driving a perf row through the evaluation contract (added 2026-11-04 by `guidellm`)

Four things worth knowing before the next one, which is `genai_perf`.

1. **The evaluation contract runs Host-side.** `CommandEvaluationAdapter`
   executes the evaluator command itself, and `evaluation_runtime`'s own
   docstring says the caller is responsible for running it in a pinned image.
   So the drive is the *whole* Host-side run inside the image -- registry
   lookup, fingerprint check, candidate identity check, worker, library,
   receipt -- not the platform's lease/transfer/exec path that
   `adapter_smoke_platform.py` drives for an inference adapter. The receipt
   says so in a `driven_on` block rather than leaving it to prose. `rsiplat`
   imports cleanly inside the guidellm image with the checkout mounted and
   `/work/src` on `sys.path`, so nothing has to be installed there.
2. **A leased unit has no egress.** Measured in both perf images: no proxy
   variables, a direct request to the configured gateway raises URLError, a
   bare TCP connect times out. Any evaluator whose endpoint is remote -- the
   perf rows, and `deepeval`'s judge -- can only be driven against something
   inside the same unit until that changes. This is a platform-side gate, not a
   library's.
3. **Discover a structured CLI from the library's own registries, not its
   `--help`.** guidellm 0.8.1 takes `--option kind=NAME,field=value`, and the
   help text lists the kinds without their fields. Walking
   `pkgutil.walk_packages` for classes with a `registry` dict and printing each
   holder's `model_fields` gave every field name and default in one pass, with
   no network and no server. Two guesses had already been wrong by then:
   `guidellm benchmark` (the command is `run`, on the console script -- `python
   -m guidellm` has no `benchmark`) and `--data kind=synthetic_text,samples=N`
   (the request budget is the constraint, not the dataset).
4. **Read the report before choosing metrics.** Its shape is
   `benchmarks[0].metrics.<name>.<status>.<statistic>`, and the request
   breakdown carries `successful`, `errored` and `incomplete` as lists while
   leaving `total` **null** -- so a `requests_total` metric computed as
   `len(rows or [])` reports 0.0, a wrong number that looks like a measurement.
   The adapter refuses a breakdown that is not a list instead.

The run: 8 requests at one concurrent stream against GuideLLM's own
`mock-server`, 2.115 req/s, 156.9ms mean TTFT, 10.09ms mean inter-token
latency, 67.7 output tokens/s, 0 errored, 17.8s wall, with the served
checkpoint's own tokenizer and all six pinned versions read back out of the
digest. A scheduler job doing the identical drive on a CPU lease,
`adpsmoke-guidellm-20261104-170336-17321253`, was still queued 25 minutes after
submission -- the pool was contended, and nothing about it had failed.

## The second perf row, and the egress finding corrected (added 2026-11-05 by `genai_perf`)

Three things, and the first one supersedes a measurement above.

1. **"A leased unit has no egress at all" is true only of unproxied traffic.**
   Measured from a leased CPU unit, job
   `gpnet-probe-20261105-032549-744-50299878`, and the first three lines agree
   with the 2026-11-04 finding while the last three are new:
   no proxy variable is set in the unit; an HTTPS request to a public index
   times out after 80s; a bare TCP connect to the model gateway times out after
   15s. **But** TCP to the control host succeeded in 0.069s -- which had never
   been measured, and which the earlier finding cannot answer because it
   measured the route to an external gateway -- and through the proxy the site
   profile names in its `egress_proxy` field the same unit got **200 from a
   public index in 0.626s** and **401 from the model gateway in 0.932s**. So a
   unit has no egress *of its own* and is not sealed off. Any library that needs
   outbound traffic from a lease can have it.

2. **The way to give it is configuration that already existed, plus one place
   it was missing.** `scripts/launch_example.py` substitutes
   `REPLACE_WITH_EGRESS_PROXY` from the site profile across the *whole* bound
   configuration, not only inside `agent.env`, so a fragment can put the proxy
   anywhere. What was missing was somewhere for an evaluator to receive it:
   `overrides.evaluation` accepted only `metrics` and `feedback`. It now also
   accepts `evaluator_env`, merged into
   `run_intent.evaluation.evaluator_runtime.env`, and
   `examples/config_fragments/evaluation_web_access.json` turns it on per run.
   `genai_perf` is that capability's **first consumer, not its owner**: no proxy
   address, port or software name is in any tracked file, the value lives only in
   the git-ignored site profile, and the fingerprint deliberately excludes `env`
   so giving a run outbound access cannot invalidate a pinned protocol.

3. **Two inherited `genai_perf` claims, re-measured in its pinned digest, and
   one of them was wrong as stated.** Streaming is endpoint-conditional, not
   broken: 0.0.16 reads `data.get("choices", [{}])[0]` at
   `llm_profile_data_parser.py:518`, so a stream ending in a usage-only chunk
   with `choices: []` exits 1 and writes no report -- while the same image
   streamed 8 requests at exit 0 against a server that does not send that chunk.
   The under-count holds: `output_sequence_length` 7.0 against 87 completion
   tokens, 7 content and 80 reasoning, counted with the same tokenizer the
   profiler was given. And the sharp one holds twice: without streaming the
   reported `time_to_first_token` is request latency **to the last digit**
   (311.7153345 and 311.7153345 on a stub; 464.58457875 and 464.58457875 on a
   real server, medians equal too), while the streaming run on that same server
   reported 154.137257875 against a 467.776401625 latency. The adapter therefore
   **refuses** the four streaming-only metrics when `stream` is false rather than
   renaming them or publishing them with a note.

The run: `scripts/adapter_smoke_evaluation.py` with
`examples/adapter_smoke/genai_perf.json`, 8 streamed requests at concurrency 1
against an OpenAI-compatible server named in the candidate and reached over a
real TCP hop, exit 0 in 12.6s -- 2.1245 req/s, 156.48ms mean and 153.12ms median
TTFT against a server configured for 150ms, 10.159ms to the second token,
17.450ms mean inter-token latency, 470.58ms mean request latency, 40.36 output
tokens/s, 19.0 mean output and 24.0 mean input sequence length by the served
checkpoint's own tokenizer, all five pinned versions read back inside the digest.
Receipt: `artifacts/adapter-smoke/genai_perf.json`.

`scripts/adapter_smoke_evaluation.py` exists because the first evaluator smoke's
driver was not kept, which is the same problem this file was written for. It is
committed, so the run above can be repeated rather than only read.

## Rows this work did not land, and what each is blocked on

Measured on 2026-11-04 inside each row's own pinned digest, so that none of
these is an opinion. The detail is in each catalog row.

| row | job | blocked on |
| --- | --- | --- |
| `llama_cpp` | `adpsmoke-llama-cppprobe-20261104-124856-37404610` | an input asset. No `.gguf` exists anywhere on this deployment, and the image can neither load a safetensors checkpoint nor convert one |
| `ollama` | `adpsmoke-ollamaprobe-20261104-124857-38787039` | the same missing GGUF, or an MLX runtime library the image lacks for its safetensors importer |
| `ray_serve` | none | the image-push lane: there is no pushed image and no image descriptor, so no digest for a lease to name |
