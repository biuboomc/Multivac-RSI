# Measuring a leased GPU: where nvidia-smi is, and what it reads

The operator's rule is that a GPU job must draw more than 40 W. Until now
there was no command on record that reads the draw, because the one that was
tried -- `/usr/local/nvidia/bin/nvidia-smi` -- exits 127. This is the command
that works, the readings it gives, and the reason the 40 W rule cannot be
checked with it alone.

Measured on 2026-11-02 inside the GPU leases of the three adapter smokes
(`artifacts/adapter-smoke/HANDOFF.md`), on three different H200 nodes, in the
digest-pinned GPU base image those configurations name (`{site:gpu_base}`).

## The command

    /usr/bin/nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used \
        --format=csv,noheader,nounits

Run it over the replica's own ssh, without a login shell:

    ssh -o BatchMode=yes -o StrictHostKeyChecking=no \
        -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
        -i <adapter identity> \
        '<replica>.<cluster user>+root.<namespace>.pod@<ssh gateway>' \
        '/usr/bin/nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits'

The user spec is the one `RjobRlaunchBackend._ssh_user_for` composes, and the
replica name is the one `rjob get` prints -- *not* the job name. A job name
there is rejected as `Permission denied (publickey)`, which reads like a key
problem and is not one. The namespace must be the pod's own.

## Where nvidia-smi actually is

    /usr/bin/nvidia-smi        exists      (this is the one to use)
    /bin/nvidia-smi            exists      (same file)
    /usr/local/nvidia/bin/     DOES NOT EXIST in this image

So the 127 was not a missing binary on a present path: the whole
`/usr/local/nvidia/bin` directory is absent. It is not on the lease's
non-login `PATH` either, which is exactly
`/bin:/usr/bin:/sbin:/usr/sbin:/opt/ssh-static/bin` -- so a login shell's
profile is what used to put a non-existent directory on `PATH`, and anything
that trusted it got 127. A bare `nvidia-smi` resolves on the non-login `PATH`.

## What it reads

| state of the lease | power.draw | utilization.gpu | memory.used |
| --- | --- | --- | --- |
| pod up, nothing started | 124.5 W | 0 % | 0 MiB |
| 8 GB of checkpoint being streamed in over ssh, GPU untouched | 125.0-125.2 W | 0 % | 4 MiB |
| 4B model resident, between training steps | 117.7 W | 0 % | 8315 MiB |
| `swift sft` stepping | 130.2 W | 21 % | 8625 MiB |

`power.limit` is 700 W and `memory.total` is 143771 MiB. The SM clock sat at
1980 MHz and the temperature at 28-29 C in every sample, busy or not.

## Why this does not give you the 40 W rule

**An idle H200 here draws 124.5 W.** A lease that has started nothing, holds
no memory and runs no kernel passes a 40 W test by a factor of three. So
`power.draw` cannot answer "is this job doing anything": it answers "is a card
attached and powered", and on this hardware the answer is always yes.

What discriminates is `utilization.gpu`, together with whether the run is
writing anything. The widest spread measured here is 117.7 W
idle-with-weights against 130.2 W stepping -- 12.5 W, well inside what anyone
would read as noise, while utilisation went 0 % to 21 % and is unambiguous.

**`memory.used` must not be part of that decision**, and the row above is the
reason. A resident model doing nothing reads 0 % utilisation and 8315 MiB: a
rule that took held memory as a sign of work would excuse precisely the lease
that needs catching, because loading weights and then wedging is what an idle
hold looks like. Memory is worth recording -- it says whether a model was ever
loaded, which is useful when reading a journal afterwards -- but it is
evidence about the past, not about whether anything is happening now. The
decision is utilisation plus a heartbeat: utilisation says the device is
quiet, and a run tree whose files have stopped being touched says the process
is quiet too, and only the two together distinguish a wedged lease from a long
model load or a slow checkpoint write.

This is what `scripts/gpu_lease_watchdog.py` already assumes, and the
measurements above confirm its reasoning on a second set of nodes: it records
power for the operator's rule and decides on utilisation. Its
`SMI_PATHS` list tries bare `nvidia-smi` first, which resolves here, so its
non-login probe works as written; `/usr/local/nvidia/bin/nvidia-smi` is dead
weight in that list but harmless, since it is tried last and only after the
two that exist. Nothing in the watchdog needs to change.

## Two cautions

A **stopped pod answers the probe**, in the sense that ssh fails rather than
hanging: `Permission denied (publickey)` or `Connection to <gateway> closed by
remote host`. Both are indistinguishable from a key or gateway problem, so a
probe that cannot answer is evidence of nothing, which is the rule the
watchdog already applies.

**Do not sample in a tight loop while a transfer is running.** A 10-second
sampling loop against a pod whose sshd was simultaneously carrying a confined
8 GB artifact stream got `closed by remote host` within a minute; the lease's
sshd advertises `0 of 10-100 startups`. Single-shot probes a minute or more
apart cost nothing and were never refused.
