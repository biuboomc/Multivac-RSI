# Handoff: measuring the GPU power keepalive on a real card

Written before the first submit so that a job found running by somebody else can
be identified without this session. Both jobs below have finished; the result is
at the bottom.

## What the job is

One **GPU measurement job**, not a run arm and not part of any experiment. It
exists to answer one question: does
`scripts/gpu_power_keepalive.py` raise a per-GPU power average from the idle
~130 W this cluster reads to the ~300 W the operator asked for, and does
`scripts/gpu_keepalive.py` behave as the skill it came from says it does.

Do not pool anything it prints with any run's numbers. It trains nothing, scores
nothing, and writes no candidate.

## Why it needs a card at all

Every number behind this work -- 124.5 W idle, 130.2 W with `swift sft`
stepping, a 12.5 W spread -- is a measurement, and the one claim being added
(that a keepalive lifts that average toward 300 W) can only be measured the same
way. The control host has no GPU. There is no way to test a power trigger
without power.

## The jobs

| job | state | what it found |
| --- | --- | --- |
| `gpu-keepalive-probe-20261103a-33831278` | Succeeded, measured nothing | this cluster's `nvidia-smi` **refuses** the skill's looped sampling command; see below |
| `gpu-keepalive-probe-20261103b-85538120` | Succeeded | the measurement, after the sampler was given a fallback |

Both ran on one H200 (700 W limit, torch 2.10.0+cu130, one visible device) under
the GPU pool's charged group, with `--gpu=1` and no `--private-machine`.

## How to see one

    source /etc/profile.d/ssh-init.sh
    rjob get <job-name>
    rjob logs job <job-name> --tail 400

Note `rjob logs` needs the literal `job` before the name. These are **GPU** jobs
in the default namespace, so they are visible to a plain `rjob list` -- unlike
the CPU algorithm jobs, which need `KUBEBRAIN_NAMESPACE=<cpu namespace>`.

## How to read the result

Everything is on stdout, so `rjob logs` is the whole record. The lines to read:

| line | what it holds |
| --- | --- |
| `before [loop\|repeat]: gpu=N power_avg=...W util_avg=...% mem_avg=...MiB n=30` | the baseline, averaged over 30 one-second samples |
| `{"event": "started", "sleep_s": ..., "env": {...}}` | which rung of the ladder was started, with the four `KEEPALIVE_*` knobs |
| `after sleep=... [loop\|repeat]: gpu=N power_avg=...W ...` | the same measurement with that rung running |
| `{"event": "report", ...}` | `before`, `after`, `reached`, and whether throughput was checked |

`n=30` on every line is the point: a single `nvidia-smi` read moves enough
between loops to reverse a comparison, which is how an earlier reading of the
idle-versus-working table came out wrong. The `[loop]` or `[repeat]` tag says
which of the two sampling paths produced the window, so no number is ambiguous
about how it was taken.

## The sampling command this cluster refuses

Job **a** measured nothing at all. Every invocation answered:

    {"event": "refused", "error": "nvidia-smi exited 255: ERROR: Option
     --query-gpu=index,power.draw,utilization.gpu,memory.used is not recognized."}

while two lines earlier in the same shell,
`nvidia-smi --query-gpu=index,name,power.limit --format=csv,noheader` had
answered `0, NVIDIA H200, 700.00 W`. The option is recognised; the **loop flags**
are the problem. To this `nvidia-smi` build `-c` is `--compute-mode`, so
`-c 30` puts it in device-modification mode, where `--query-gpu` really is not a
valid option -- and the skill's documented command is
`... -lms 1000 -c 30`.

So `measure()` now tries the skill's looped command first and, when it is
refused, invokes the same query `--samples` times at `--interval-ms` instead.
Thirty separately invoked reads, averaged, are the same statistic: what made the
earlier numbers misleading was taking *one* reading, not taking them from one
process. Every window reports which path it used.

## The result, measured 2026-11-03

One H200, `gpu-l-lg-cmc-h-h200-0054`, every row the average of 30 one-second
samples, `method=repeat` throughout:

| phase | power.draw | utilization.gpu | memory.used |
| --- | --- | --- | --- |
| idle, nothing started (window 1) | 132.9 W | 0.0 % | 0 MiB |
| idle, nothing started (window 2) | 132.8 W | 0.0 % | 0 MiB |
| idle, nothing started (window 3) | 132.8 W | 0.0 % | 0 MiB |
| keepalive at the first rung | **477.8 W** | 41.8 % | 8477 MiB |
| keepalive still running, measured again | **518.5 W** | 45.9 % | 9419 MiB |
| 10 s after `--stop` | 134.6 W | 0.0 % | 0 MiB |

The first rung is the setting that worked on 4-GPU Qwen3-14B SFT workers --
`TARGET_GIB=8, MATMUL_N=8192, SLEEP=0.0028, CHUNK_MIB=512` -- and it cleared the
300 W target on its own, so the ladder never needed a second rung. `--stop`
signalled pid 418's process group and the card came back to 134.6 W at 0 MiB,
which is the check that the keepalive really let go rather than merely being
asked to.

Three things this does **not** show:

* **Nothing else was running on the card.** The point of the skill's rules is
  that a keepalive must not cost the real work its throughput, and this probe
  had no real work to cost. `--guard-file` is the mechanism and it was not
  exercised here: the report says `"throughput_checked": false`.
* One card. The skill's setting was tuned on four.
* The idle baseline here is 132.8 W, not the 124.5 W of the earlier table --
  a different H200 node, measured the same way. Worth knowing before any floor
  is set near 130.
