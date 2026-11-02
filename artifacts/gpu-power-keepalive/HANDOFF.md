# Handoff: measuring the GPU power keepalive on a real card

Written before the first submit so that a job found running by somebody else can
be identified without this session.

## What the job is

One **GPU measurement job**, not a run arm and not part of any experiment. It
exists to answer one question: does
`scripts/gpu_power_keepalive.py` raise a per-GPU power average from the idle
~120 W this cluster reads to the ~300 W the operator asked for, and does
`scripts/gpu_keepalive.py` behave as the skill it came from says it does.

Do not pool anything it prints with any run's numbers. It trains nothing, scores
nothing, and writes no candidate.

## Why it needs a card at all

Every number in the brief that motivated this work -- 124.5 W idle, 130.2 W with
`swift sft` stepping, a 12.5 W spread -- is a measurement, and the one claim
being added (that a keepalive lifts that average toward 300 W) can only be
measured the same way. The control host has no GPU. There is no way to test a
power trigger without power.

## How to see it

    source /etc/profile.d/ssh-init.sh
    rjob get <job-name>
    rjob logs <job-name> --tail 200

This is a **GPU** job in the default namespace, so it is visible to a plain
`rjob list` -- unlike the CPU algorithm jobs, which need
`KUBEBRAIN_NAMESPACE=<cpu namespace>`.

## How to read the result

Everything is on stdout, so `rjob logs` is the whole record. The lines to read:

| line | what it holds |
| --- | --- |
| `before: gpu=N power_avg=...W util_avg=...% mem_avg=...MiB n=30` | the baseline, averaged over 30 one-second samples |
| `{"event": "started", "sleep_s": ..., "env": {...}}` | which rung of the ladder was started, with the four `KEEPALIVE_*` knobs |
| `after sleep=...: gpu=N power_avg=...W ...` | the same measurement with that rung running |
| `{"event": "report", ...}` | `before`, `after`, `reached`, and whether throughput was checked |

`n=30` on every line is the point: a single-shot `nvidia-smi` read moves enough
between loops to reverse a comparison, which is how an earlier reading of the
idle-versus-working table came out wrong.

## What it will and will not touch

* It signals exactly one process: the keepalive it started itself, identified by
  a pidfile **and** by `scripts/gpu_keepalive.py` appearing in that pid's
  `/proc/<pid>/cmdline`. A pid it does not recognise is left alone and the
  stale pidfile is cleared.
* It never kills or restarts anything else, and there is nothing else on this
  pod to kill: the job holds one card and runs nothing but the measurement.
* The job stops its own keepalive before exiting. If the job is killed first,
  the pod goes with it and the card is released by the scheduler.

## If it is still running and should not be

It is one card for a few minutes. Stopping it is `rjob delete <job-name>`, and
nothing depends on its output but this session's report.
