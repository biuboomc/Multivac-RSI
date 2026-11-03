# epfl6 layering experiment — launched runs and how to read them

Two arms on one task, each meant to get a distribution. Every earlier layered
result on this platform is n=1 with no control, so it cannot address whether
layering helps. These arms can, if each reaches three seeds.

Paths below are given relative to the site profile's own fields
(`runs_root`, `records_root`, `snapshots_root`) rather than spelled out, and
the pool and namespace names are site values. Both live only in the
git-ignored `examples/sites/<deployment>.json`; tracked files say
`{site:...}`.

## The question and the measurement

Task package `examples/task_packages/epfl_lut6_synthesis`, metric
`mean_lut_ratio`, direction **minimize** — read from the package's
`evaluation.json`, not assumed. The number that counts is the held-out one:
the `selected` candidate's `mean_lut_ratio` under `metadata.split == "test"`.
CPU only, `gpu=0`, at most 4 CPU per job.

Report each run's own value. Never a relative gap or a normalised score
against the baseline: the baseline is a fixed reference solver, not a ceiling,
and a prior defect in this platform was exactly that kind of relative score.

**Report the gate score and the sealed score separately for every seed, never
whichever of the two is better.** They can move in opposite directions. On
2026-11-02 a `hyperagents` run on this task had the *best* gate score of its
cohort, 1.498877, and the *worst* sealed score, 1.938247 -- worse than the
1.925573 baseline. It was also the only one whose gate carried a tolerance
(0.02 against 0.0). A gate that improves while sealed degrades is the thing to
watch for, and averaging or picking between them hides it.

**The reference solver has two baselines, and they are far apart.** Compare a
gate score only against the gate baseline and a sealed score only against the
sealed one; crossing them inverts the result.

| split | baseline `mean_lut_ratio` | where it comes from |
|---|---|---|
| validation (what the gate scores), 5 instances | **1.5773059818086757** | measured in `epfl6-single-20261102a` at 07:05:22Z |
| test (sealed) | **1.925573** | five separate CPU runs on 2026-11-02 |

Five instances is a small gate. That is a plausible mechanism for a run that
scores best on gate and worst sealed, so treat a gate improvement on this
task as weak until the sealed number agrees.

The sealed baseline is independently confirmed: five separate CPU runs on
2026-11-02 all produced **1.925573**, matching the 1.9256 already on record.
The objective shells out to the package's own `checker/score.py`, so that
agreement means the measurement is the task's real metric and not a
re-implementation of it.

## The two arms

| arm | example config | patches |
|---|---|---|
| single-layer | `epfl_lut6_synthesis_configured` | `rjob_cpu_shared_pool`, `epfl6_solver_l0_opus55`, `epfl6_solver_l0_profile` |
| layered (3 layers: L2 over L1 over L0) | `layered_epfl_lut6_synthesis` | `rjob_cpu_shared_pool`, `epfl6_layered_l0` |

Both launch with `--site examples/sites/<deployment>.json` from
`scripts/launch_example.py`, run from the worktree on branch
`feature/rjob-namespace`.

The arms are matched: `cmp_arms.py` in this folder shows the single arm's
top-level `agent`, `compute` and solver `evaluation` are **identical** to the
layered arm's L0 (`base_config` merged with `base_patch`), ignoring only
`run_dir`, `rsi_host_root`, `transfer_temp_root`, `job_prefix`, `session_id`,
`advertise_host` and `artifact_object_store`, which are per-run by
construction. So the arms differ only in the two layers above L0.

To re-verify after any config change (exits non-zero if they have drifted):

    python3 artifacts/epfl6-layering-20261102/cmp_arms.py \
        examples/sites/<deployment>.json <single_run_id> <layered_run_id>

## Launched runs

Runs live under the site profile's `runs_root`, in a directory named for the
run id.

| run id | arm | submitted (UTC) | agent pod | code |
|---|---|---|---|---|
| `epfl6-single-20261102a` | single-layer | 2026-11-02T07:00:04Z | `epfl6-agent-20261102-150004-bccca6-5310850` | `7c23eeb8` |
| `epfl6-layered-20261102a` | layered (3) | 2026-11-02T08:15:49Z | **died at startup, no pods** | `2801d61a` |
| `epfl6-layered-20261102b` | layered (3) | 2026-11-02T~08:4?Z | `epfl6-agent-*` / `epfl6-eval-*` | `bc31bb51` |
| `epfl6-layered-20261102c` | layered (3) | 2026-11-02T16:47Z | `epfl6-agent-*` / `epfl6-eval-*` | `aa89de43` |
| `epfl6-single-20261102d` | single-layer | 2026-11-02T17:00Z | `epfl6-agent-*` / `epfl6-eval-*` | `8d1ffd57` |
| `epfl6-single-20261103e` | single-layer | 2026-11-03T03:19:09Z | `epfl6-agent-20261103-111909-41551c-50503074` | `9f999a91` |
| `epfl6-layered-20261103f` | layered (3) | 2026-11-03T03:51:28Z | `epfl6-agent-20261103-115259-e5194e-80154295` | `981fd6f1` |
| `epfl6-layered-20261103g` | layered (3) | 2026-11-03T03:54:29Z | `epfl6-agent-20261103-115615-ee3fc9-77051102` | `2cc7e0bf` |
| `epfl6-single-20261103h` | single-layer | 2026-11-03T03:54:50Z | `epfl6-agent-20261103-115450-45cbb7-91836269` | `c2928807` |

Seed `a` created nothing: it failed in `LayerEvaluation.__init__` with
`unexpected keyword argument evaluator_compute`, because
`rjob_cpu_shared_pool` is single-layer-shaped. Its records are kept at
`<records_root>/epfl6-layered-20261102a` as the evidence that `--check-only`
passes on a config that cannot start. Seed `b` is the same arm with
`rjob_cpu_shared_pool_layer`.

The layered seed was launched only after the single-layer one reached a scored
attempt (`att-c6de62c2fe`, 08:06:26Z), which was the precondition in the work
order: a seed that hangs in provisioning looks alive for hours and teaches
nothing.

Evaluator pods for that run are named `epfl6-eval-20261102-*`; they are
short-lived shard workers (four shards), so seeing one STOPPED is normal.

### Results so far — gate only, no sealed score for either arm

| seed | arm | attempt | gate (validation, n=5) | sealed (test) |
|---|---|---|---|---|
| baseline reference | — | `ref-7b3c9573…` | 1.5773059818086757 | 1.925573 |
| `epfl6-single-20261102a` | single-layer | `att-c6de62c2fe` | **1.2393680095349777** | not yet run |
| `epfl6-layered-20261102b` | layered (3) | — | none yet | not yet run |

`feasible_rate` is 1.0 for every row above.

**That single gate number is not an answer to anything.** It is one attempt of
one seed of one arm, the other arm has no attempt yet, and no sealed
evaluation has run for either. A gate improvement on five instances is exactly
the shape of result that went the other way on the sealed split for
`hyperagents`. Read it as "the arm is producing real candidates", not as
evidence about layering.

State of the single-layer seed when it was handed over, about 25 minutes in: agent pod
RUNNING, bound to a node 40 s after submit, `baseline-solver` evaluated
(`reference_completed`, which is where the 1.9256 reference comes from), zero
`infra_failure` entries in `ledger.jsonl`, and verified by its process list to
be running `solve.py` on `mult64.aig` with two `yosys-abc` workers. No scored
attempt yet -- the first round in the comparable run landed about 1 h 15 m in,
and this target needs at least five before its held-out evaluation runs. So
this seed has **no `mean_lut_ratio` of its own yet**; whoever picks it up reads
one off the files listed below.

Add a row here for every further seed **before** submitting it.

## The remaining seeds, and the exact command for each

Three seeds per arm is the floor; below that there is no distribution. Launch
**one at a time**, alternating arms, and confirm each one binds to a node and
reaches a scored attempt before starting the next. A seed that hangs in
provisioning looks alive for hours and teaches nothing.

Run from the worktree, on branch `feature/rjob-namespace`:

    cd <worktree>
    SITE=examples/sites/<deployment>.json

Single-layer seeds (b, c — `a` is already launched):

    PYTHONPATH=src python3 scripts/launch_example.py \
        epfl_lut6_synthesis_configured epfl6-single-20261102b --site $SITE \
        --patch rjob_cpu_shared_pool \
        --patch epfl6_solver_l0_opus55 \
        --patch epfl6_solver_l0_profile

Layered seeds (a, b, c):

    PYTHONPATH=src python3 scripts/launch_example.py \
        layered_epfl_lut6_synthesis epfl6-layered-20261102a --site $SITE \
        --patch rjob_cpu_shared_pool \
        --patch epfl6_layered_l0

Check `free -m` before each launch. The control host has about 16 GiB and runs
one controller per layer, so a layered seed costs roughly three times the
controller memory of a single-layer one, and a harbor child was OOM-killed at
10.6 GB. If memory rather than budget caps the seed count, say so in the
report — that is a result about this deployment, not a failure of the
experiment.

## How long a seed takes

`stop` for this target is `{"mode": "attempts", "min_attempts": 5,
"max_attempts": 15}`, so a seed needs at least five scored attempts before its
held-out evaluation runs. In the comparable layered run of 2026-10-27 the five
rounds landed about 1-3 h apart and the whole seed took roughly eight hours.
Budget on the order of 8-10 h per seed, which is why six seeds is days of wall
clock and not one sitting.

## Whether the 2026-10-27 layered result counts as a seed

It does **not**, and it is not counted in any distribution here. That run
(`layered-epfl6-opus55-20261027b`) reached `mean_lut_ratio` 1.4008 on the
held-out split against the same 1.9256 reference, and it was 3-layer Claude
Code on `claude-opus-5-5`, which is the configuration these arms use. But:

* it has no `launch_inputs.json`, so its configuration cannot be replayed or
  checked against what is launched now;
* its driver `base_url` was a different gateway from the one `{site:llm_gateway}`
  resolves to today;
* it ran on the GPU-pool namespace rather than the shared CPU pool, from an
  earlier commit.

So it is the prior reference point that motivated choosing this task, not a
member of the layered arm's distribution.

## How to read a result

1. Held-out number, the one to report:
   `<run>/**/final_evaluation/selected/receipt.json` → `metrics.mean_lut_ratio`
   (and `baseline-solver/receipt.json` for the fixed reference, 1.9256).
   In a layered run these sit under the innermost child, e.g.
   `children/l001-*/run/children/l001-*/run/final_evaluation/`.
2. Per-round validation scores and what changed:
   `<run>/control/monitor_result.json` → `task_finalization.rounds[]`
   (`score`, `changed_surface`, `rationale`).
3. Liveness: `<run>/monitor_trajectory.jsonl`, the `agent_session_end` event.
   **A present `agent_session_end` means "it stopped", not "it worked"** —
   check `ok` and `stop_reason`.

## How to tell a working CPU run from a hung one

This task has no GPU power signal, so the power-based watchdog cannot see it,
and the obvious proxies all lie:

* **Tokens stop climbing for minutes at a time, normally.** The agent spends
  long stretches inside one local tool call -- an ABC mapping run on a large
  circuit takes minutes, and `solver.time_limit_s` is 600 -- and no driver
  tokens are charged while it does. A flat ledger is not a hang.
* **`monitor_trajectory.jsonl` goes quiet between attempts.** Nothing is
  written between `eval.wait` and the next `eval.submit_attempt`, which in the
  comparable run was one to three hours apart.
* **There are two trajectory journals, and the second one also goes stale.**
  The agent's is at the run root; the evaluator host keeps its own at
  `<run>/evaluator_host/monitor_trajectory.jsonl`, and that is the only place
  `solver_checker_solve_started` appears -- it is emitted by
  `src/rsiplat/score_backends/solver_checker.py`, not by the agent. Do not
  read it as liveness. In `epfl6-single-20261102a` it holds exactly four
  events, one per shard, all `split: validation`, all written at 07:02:41-43Z:
  that is the *baseline reference* being scored at startup, not progress on a
  candidate. Thirty minutes later the file was unchanged while the run was
  demonstrably busy. It fires only while an evaluation is in flight.
* **`/proc/loadavg` inside the pod reads 0.00** even while the pod is busy, so
  it is useless here.

What does answer the question is the pod's own process list. The image has no
`ps`, so read `/proc` directly over the pod ssh principal:

    ssh ... "<replica>.<cluster_user>+root.<cpu_namespace>.pod@<gateway>" \
      'for d in /proc/[0-9]*; do tr "\0" " " < $d/cmdline 2>/dev/null \
         | cut -c1-90; echo; done | sort | uniq -c | sort -rn | head'

A healthy epfl6 agent shows, at the same time: `rsiplat.runner.main --harness
claude-code`, the harness itself (`/opt/harness/bin/claude -p ...`), the
candidate solver (`python3 .../solver/solve.py <circuit>.aig`), and one or
more `yosys-abc` processes doing the actual mapping. If the runner and the
harness are there but nothing is doing synthesis for many minutes, that is
worth looking at. If the runner is gone, the run is over whatever the
trajectory says.

The strongest form of this check is to run it **twice, a few minutes apart,
and watch the circuit change.** A single snapshot showing `yosys-abc` cannot
distinguish progress from one wedged process; two snapshots naming different
circuits can.

Checked this way on `epfl6-single-20261102a`: at 07:24Z, twenty-four minutes
in, two `yosys-abc` processes and `solve.py` on `mult64.aig` under
`/tmp/lutmap_rnm23ek5`, while its token count had been flat for six minutes.
At 07:33Z, `solve.py` on `m128.aig` under `/tmp/lutmap_kclhz3ef`. Different
circuit, different scratch directory: working through the suite, not stuck.

A ready-made version of the check is `alive_check.sh` beside this note.

## The failure this is guarded against

`ctrl-epfl6-20261101b` spent **13 h 54 m** in provisioning and produced
nothing. Its `monitor_trajectory.jsonl` has three lines and ends with a
clean looking `agent_session_end`; the damage is only visible in
`ledger.jsonl`:

    {"kind": "infra_failure", "note": "role=agent state=FAILED",
     "data": {"provisioning_s": 50072.7, "queued_s": 1.7e-06, ...}}

So: **read `ledger.jsonl` for `provisioning_s`**, not only the trajectory. It
had submitted into the GPU pool with `gpu=0`, which that pool refuses, so the
job was created and never bound to a node. Note its `ready_timeout_s` was
7200 and it still ran 50072 s, so the readiness timeout did not bound it —
that is a live defect, not something this note works around.

A healthy CPU submit binds to a node in about **30-40 seconds** and is RUNNING
by about 60 (measured 2026-11-02, both with a bare probe and with
`epfl6-single-20261102a`). If a launch has not left provisioning within a few
minutes, the compute path is suspect — stop and say so rather than waiting it
out.

## The submit form the CPU pool requires

All three flags, and no subset works:

    --charged-group=<cpu_charged_group> --namespace=<cpu_namespace> --private-machine=group

Without `--namespace`, submit is refused with
`has no right to operate[use] the resource[quotagroups]`. With `--namespace`
but no `--private-machine`, the job is created and then denied by the quota
webhook.

`namespace` must also be set for `ssh_namespace`, because the namespace is
part of the pod ssh principal. Measured 2026-11-02: with the pod's own
namespace the ssh answers `SSH_OK`; with the workspace namespace it answers
`Permission denied (publickey)`.

## Things that will mislead you if nobody wrote them down

**A misconfigured runner looks exactly like a flaky suite. Fix the runner
before theorising about the tests.** I spent three explanations on two
failures and all three were wrong, in a way worth copying down because the
wrong ones were each supported by real data.

Two passes with `-p no:randomly`, so the collection order was identical,
failed in different places: one failed first at test 311, twelve failures in
all; the next failed at tests 688 and 689 and nowhere earlier. Ten pytest
processes were running on this host at once. That looked conclusively like
contention, and it was not: **both of those passes shared two
misconfigurations of mine** -- `setsid`, which reparents to PID 1 and breaks
the two `test_child_runs.py` tests that read `os.getppid()`, and `TMPDIR`
inside `--basetemp`, which pytest deletes at startup so that every
`tempfile.mkdtemp` fails. Differing offsets between two differently-broken
runs are not evidence of nondeterminism.

The order of my guesses was: contention, contention again, `TMPDIR`, and then
the real cause -- and only the last was *tested* rather than inferred from
where the failures happened to land. The lesson is the method, not the fact:
**get the named tests out of the summary and re-run those tests alone** before
offering any theory at all. Everything else is pattern-matching on dots.

Two mechanics make the names hard to get, and cost me the first two guesses:
a log tail hides earlier failures, and `grep '^FAILED'` finds nothing until
the run ends, so a failing run reads as clean while it is in flight.

Counting progress characters fills that gap, but **only over lines that are
actually progress output**. Tests print tracebacks into the same log -- a
`driver_proxy` socketserver thread does it routinely -- and every
`File "..."` line in a traceback contains a capital `F`. A naive count across
the whole log reported nine failures in a pass that had none:

    # WRONG: counts the F in every traceback's File "..." line
    tr -d '\n' < suite.log | sed 's/\[ *[0-9]*%\]//g' | tr -d ' ' | tr -cd F | wc -c

    # RIGHT: only lines made of progress characters, with an optional percentage
    grep -E '^[.sFExX]+( +\[ *[0-9]+%\])?$' suite.log \
      | sed 's/\[ *[0-9]*%\]//g' | tr -d ' \n' > /tmp/prog.txt
    tr -cd F < /tmp/prog.txt | wc -c    # failures
    tr -cd E < /tmp/prog.txt | wc -c    # errors

Use that to know *whether* a pass is failing. Do not use it to conclude
*why* -- get the names from the end-of-run summary and re-run them alone.

**Do not run the suite under `setsid`.** This is what actually failed my two
tests, after I had guessed contention twice and `TMPDIR` once:

    FAILED tests/test_child_runs.py::test_child_control_serves_status_and_live_trace
    FAILED tests/test_child_runs.py::test_layer_control_grants_and_tunnels_to_its_units
    ValueError: child_control.parent_pid must be a process id

`tests/test_child_runs.py` lines 294 and 331 pass `os.getppid()` as
`parent_pid`, and `src/rsiplat/child_runs.py:108` rejects anything below 2.
`setsid` makes the runner a session leader whose parent exits, so it is
reparented to PID 1, `os.getppid()` returns 1, and the guard refuses it. Both
tests pass when run with a real parent. Everything else in that pass was
green, at 100%, with only those two failures.

Run it under `tmux` instead, which gives pytest a parent that outlives the
ssh connection without detaching it:

    tmux new-session -d -s <name> "cd <worktree> && TMPDIR=/var/tmp/<n>-tmp \
      PYTHONPATH=src python3 -m pytest -q -p no:randomly --tb=line -rf \
      --basetemp=/var/tmp/<n>-basetemp > <log> 2>&1"

Those two tests are fragile in any reparented context -- a detached CI runner
would hit this too. `child_runs.py` and `tests/test_child_runs.py` are not
mine to change, so this is reported rather than fixed.

**`pgrep -f '<pattern>'` matches the watcher's own command line**, so a loop
that waits with it never exits and goes on reporting a finished suite as
running. The bracket trick does not save you either, because
`pgrep -f '[m]axfail'` still leaves the literal `maxfail` in the shell's
argv. Match the process instead:

    ps -eo pid,cmd | grep '[p]ytest' | grep <your-basetemp>

**A full green suite may not be obtainable while other agents are mid-edit.**
`tests/test_configured_compute_evaluation.py::test_changed_fixed_asset_refused_before_lease`
hashes every file under `src/rsiplat/` through `runtime_source_identity()`, so
uncommitted edits anywhere in `src/` change the hash and fail it. It is not a
property of your change. It **passes** in a worktree whose `src/` is
committed, which is one more reason to commit as you go rather than at the
end. Run a targeted set over what you touched and say so.

**pytest wipes `--basetemp` when it starts, so nothing you need may live
inside it.** Two things get destroyed this way. A log written there disappears
the moment the run begins and the run looks like it never started. And
`TMPDIR` set to a directory *inside* basetemp is deleted too, after which
every test that calls `tempfile.mkdtemp` fails with `FileNotFoundError`.

Put `TMPDIR` in a **sibling** directory:

    --basetemp=/var/tmp/<name>-basetemp   TMPDIR=/var/tmp/<name>-tmp

I had `TMPDIR=/var/tmp/ns-basetemp/tmp`, inside the basetemp, so it did not
exist once pytest started. Fix it regardless -- but note it was **not** what
failed my two tests; see the next section, which is the third explanation I
tried and the first one I actually tested.

**A detached launch loses its redirect often enough to matter.** Starting a
long run as `setsid ... > log &` over ssh sometimes leaves a running process
and no log file. Put the redirect inside a small wrapper script that the
process itself `exec`s, so the redirect belongs to the script and not to the
ssh shell. `run_suite.sh` next to the logs is the pattern.

**`/` on the control host is the scarce resource, and inodes run out before
bytes.** A dead run's abandoned pytest basetemp held 44,666 inodes; removing
it moved free inodes from 1.22M to 1.83M and freed about 293 MB on a
filesystem with under 600 MB left. Check `df -i /` as well as `df -h /`, and
remove your own basetemp when you are done.

## The readiness timeout does not bound provisioning

Worth fixing, and not fixed here. In `ctrl-epfl6-20261101b` the lease went
`null` -> `starting` -> `gone` and stayed `starting` for 13 h 54 m, with
`ready_timeout_s` set to 7200. `RjobRlaunchBackend._wait_running` does honour
that deadline, so whatever waited those fourteen hours was not inside it: the
lease is polled for its state from above, and nothing up there bounds how long
`starting` may last.

This is distinct from an inactivity deadline and distinct from the
power-based watchdog, which cannot see it at all -- epfl6 is CPU-only and has
no GPU power signal. A provisioning deadline is the missing piece. The ai4ai
agent owns it.

## Cluster state left behind

The three abandoned pods named in the work order
(`epfl6-agent-20261101-224605-cadc85-66228133`,
`tasr26-agent-20261101-225103-957b50-64966469`,
`iea37-agent-20261101-225601-3d1d6e-62801714`) were each confirmed STOPPED
with no node bound, then deleted. Their `ledger.jsonl` files stay on shared
storage, which is where the fourteen hours is actually recorded.

Every probe job created while establishing the submit form was deleted; a
`rjob list` in both namespaces shows no `nsprobe-*` remaining.

## Two things left running, on purpose

**The suite is green.** A full pass under `tmux`, with `TMPDIR` a sibling of
the basetemp, reached 100% with **F=0 and E=0** across 3344 progress
characters and 20-odd skips. Its trailing summary line was lost when the tmux
session closed on exit, which does not change the result: a failure shows as
an `F` in the progress stream. Log at `/data/account/ns-logs/fullsuite4.log`.

That settles the two earlier failures: they were entirely the `setsid`
mistake, not this change and not contention.

When it finishes, **remove `/var/tmp/ns-basetemp`**: it is the one pytest
basetemp this work left under `/var/tmp`, and `/` on this host runs out of
inodes before it runs out of bytes.

**The single-layer seed `epfl6-single-20261102a`**, which has hours to go. It
is not finished and has no `mean_lut_ratio` yet; see the table above.

## The control host cannot score this task

There is no ABC on the control host, so the epfl6 objective cannot be
evaluated there at all: every candidate is an ABC script and the checker runs
`cec`. Jobs have to use the image the run config already pins, which carries
`yosys-abc` at `/usr/bin/yosys-abc`, so a candidate is scored by the same ABC
build a platform run uses. Both arms here inherit that pin and neither
overrides it -- `epfl6_solver_l0_opus55` changes only `agent.worker.image`,
not the evaluator's.

## Stopping a run

    PYTHONPATH=src python3 -m rsiplat.runs stop <run_id>

To reach the pods by hand, every `rjob` verb except `submit` needs
`KUBEBRAIN_NAMESPACE=<cpu_namespace>` in its environment — `list`, `get`,
`events`, `logs`, `stop` and `delete` have no namespace flag, so without the
variable `rjob get` prints nothing and `rjob delete` answers "non-existent".

## Image probe jobs, 2026-11-02 (third attempt)

Purpose: `epfl6-layered-20261102b` produced **no layering at all** because the
layer agents ran on `rsiplat-agent-runner@sha256:e3b81a22`, which has no
`claude` binary, while `epfl6_layer_opus55.json` sets `agent.harness =
claude-code`. Confirmed from that run's own
`control/run_config.json`:

    LAYER agent harness = claude-code
    LAYER agent image   = .../rsiplat-agent-runner@sha256:e3b81a22...
    base_patch[0] image = .../account_images@sha256:85a8832f...

The fragment changes the harness and never changes the image, so the layer
inherits the run config's default `rsiplat-agent-runner` pin.

Before picking a replacement image I am verifying the engine is present rather
than assuming. There is no docker access on the control host
(`/var/run/docker.sock` permission denied) and no skopeo/crane, so the only way
to look inside an image is to run a pod from it.

### Jobs

| job name | image | what it checks |
|---|---|---|
| `epfl6-imgprobe-user85a8` | `{site:user_images}@sha256:85a8832f...` | the image the working single-layer arm used |
| `epfl6-imgprobe-runner5e94` | `{site:registry}/rsiplat-agent-runner@sha256:5e94acc8...` | the image the known-good ai4ai **layer** fragment pins |

Both are CPU-only probes: `--gpu 0 --cpu 1 --memory 2048`,
`--charged-group={site:cpu_charged_group} --namespace={site:cpu_namespace}
--private-machine=group`. Each runs one shell command and exits in seconds.

### How to read the result

    KUBEBRAIN_NAMESPACE={site:cpu_namespace} rjob logs job <job name>

A usable layer image prints a path for `claude` (expected
`/opt/harness/bin/claude`), a `claude --version`, and an `ssh` client (the layer
needs `lower_ssh`). Missing `claude` disqualifies the image for a layer agent.

### Arm / run id these feed

The chosen digest goes into `examples/config_fragments/epfl6_layer_opus55.json`
as `agent.worker.image`, which is the layered arm of the epfl6 layering
experiment (`layered_epfl_lut6_synthesis` + `--patch
rjob_cpu_shared_pool_layer --patch epfl6_layer_opus55 --patch
epfl6_layered_l0`). Run ids are `epfl6-layered-20261102*`.

Do not delete these probe jobs; they auto-delete.

## Seed `epfl6-layered-20261102c` (third attempt, the first with an engine)

* **arm** layered, 3 layers (L2 over L1 over L0), run id `epfl6-layered-20261102c`
* **submitted** 2026-11-02T16:47Z, launcher pid 2407603, code `aa89de43`
* **patches** `rjob_cpu_shared_pool_layer`, `epfl6_layer_opus55`, `epfl6_layered_l0`
* **jobs** `epfl6-agent-*` and `epfl6-eval-*` under `{site:cpu_namespace}`
* **control arm it pairs with** `epfl6-single-20261102a`, held-out
  `mean_lut_ratio` 1.6071099808957576

What changed since `epfl6-layered-20261102b`, which contained no layering:

1. `epfl6_layer_opus55` now pins
   `{site:registry}/rsiplat-agent-runner@sha256:5e94acc8...`. Three probe pods
   read `/opt/harness/bin` directly: the old default `e3b81a22` holds bwrap,
   codex, node, opencode and pi and **no claude**; `5e94acc8` and the L0 image
   `85a8832f` each hold `claude`, 290532720 B, `2.1.306 (Claude Code)`.
2. An activation nobody spoke in now closes as `kind: "stalled"`, not
   `kind: "pass"`, and carries `turns` / `answered_turns`.
3. A missing engine ends the layer session at the **first** turn, instead of
   spending the 40-turn cap on every activation and then stopping the base.
4. The single arm's pool fragment is `rjob_cpu_shared_pool`, not `..._layer`,
   so `cmp_arms.py` exits 0 on all three compared sections.

### How to read the result

    ./artifacts/epfl6-layering-20261102/alive_check.sh epfl6-layered-20261102c
    python3 artifacts/epfl6-layering-20261102/scores.py \
        <runs_root>/epfl6-layered-20261102c

**Before counting this as a layered seed**, check the activations are real
decisions, not auto passes or stalls:

    cat <runs_root>/epfl6-layered-20261102c/children/*/run/control/layer/activations.jsonl

Each line's `decision` is the record. `kind` in {`commit`, `revert`} is a real
decision. `pass` with no `auto` key is a deliberate pass -- also a decision.
`stalled`, or `pass` with `auto: true`, is the Host closing an activation
nobody decided in; `answered_turns: 0` says the layer never spoke. That is not
layering and must not be counted as it. The same thing is in
`monitor_trajectory.jsonl` as `layer_activation_closed` with `decision`, `auto`,
`turns` and `answered_turns`.

Report gate and sealed separately. Gate baseline 1.5773059818086757 on five
validation instances; sealed/held-out baseline 1.9255725. `hyperagents` on this
task had the best gate and the worst sealed (1.498877 / 1.938247), so a gate
gain alone says nothing.

## Seed `epfl6-single-20261102d` (the pair for `epfl6-layered-20261102c`)

* **arm** single-layer, run id `epfl6-single-20261102d`
* **submitted** 2026-11-02T17:00Z, code `8d1ffd57`
* **patches** `rjob_cpu_shared_pool`, `epfl6_solver_l0_opus55`,
  `epfl6_solver_l0_profile`
* **jobs** `epfl6-agent-*` and `epfl6-eval-*` under `{site:cpu_namespace}`
* **runs alongside** `epfl6-layered-20261102c`, deliberately

### Why the arms now run as a pair rather than one at a time

Three seeds per arm at about six hours each is 36 hours of wall clock if the
seeds are serialized, which no session delivers. Memory was never the limit: a
single-layer seed's whole control-host footprint measured 106 MB and a 3-layer
arm's three controllers 132 MB, against about 16 GiB on the host, and the
solver work happens in cluster pods.

Pairing is also better for the comparison than strict serialization. Both arms
then meet the same cluster contention. Run serially, a later seed can meet a
quieter pool and finish more attempts inside the same wall budget -- a
confound in exactly the dimension being measured. Two seeds of the *same* arm
still refuse: that is contention with no matching control.

`launch_seed.sh` enforces one seed per arm by reading each run's own
`control/monitor_runtime.json` (`pid`, `phase`). Matching the process table by
name does not work here -- `ps` shows the live controllers as `python -m
rsiplat.run_config launch.json`, with no run id on the top one.

### Arms verified matched at this commit

    python3 artifacts/epfl6-layering-20261102/cmp_arms.py \
        examples/sites/<deployment>.json chk4-single chk3-layered

exits 0: `agent`, `compute` and the solver `evaluation` are identical between
the single arm and the layered arm's L0. It had been exiting 1 -- both arms
were taking `rjob_cpu_shared_pool_layer`, which sets only the top-level
compute block, so the single arm's evaluator pod stayed in the GPU pool's
charged group while the layered arm's moved with its base. The single arm
takes `rjob_cpu_shared_pool` now, which is what the valid control seed
`epfl6-single-20261102a` already ran with.

## How to tell a layered seed from a seed that only looks layered

This replaces the recipe in the `epfl6-layered-20261102c` section above, which
pointed at `control/layer/activations.jsonl` and a `kind: "stalled"` field. A
decision is a first-class improvement object now
(`ObjectKind.DECISION`), so the authoritative record is the version ledger and
there is one mechanism rather than two.

    R=<runs_root>/epfl6-layered-20261102c
    cat $R/control/layer/objects/decisions.jsonl \
        $R/children/*/run/control/layer/objects/decisions.jsonl 2>/dev/null \
      | python3 -c 'import json,sys
for line in sys.stdin:
    d = json.loads(line)
    print(d["decision_id"], d["outcome"],
          "selected=" + str(d["selected"]),
          "turns=%s answered=%s" % (d["detail"].get("turns"), d["detail"].get("answered_turns")),
          "|", (d["grounds"] or d["reason"])[:90])'

Read `outcome`:

* `selected` -- the layer committed or reverted a harness version. A real
  decision. `selected` names the version and `considered` the set it came from.
* `declined` -- the layer read the round and passed, with grounds. Also a real
  decision; `pass` now requires its `-m`.
* `no_decision` -- the Host closed an activation nobody decided in. `grounds`
  is empty by construction and `reason` says why. **This is not layering and
  must not be counted as it.** `detail.answered_turns` 0 means the layer never
  spoke at all, which is what the missing engine produced.

A seed counts as a layered seed when at least one activation per layer has
`outcome` `selected` or `declined`. Count them with the ledger's own filter:

    python3 -c 'import sys
from rsiplat.improvement_object import VersionLedger
root = sys.argv[1]
print(len(VersionLedger(root).decisions(made_only=True)), "real decisions of",
      len(VersionLedger(root).decisions()), "activations")' \
      $R/control/layer/objects

For the record, `epfl6-layered-20261102b` under this reading would show three
`no_decision` records with `answered_turns: 0` and no decision at all -- which
is what it actually was, and what nothing could see at the time.

## Scores, and the two baselines

`scores.py` verified against the completed control seed
`epfl6-single-20261102a`, which is also where the baseline numbers come from:

| what | split | n | `mean_lut_ratio` |
|---|---|---|---|
| `baseline-solver` | test (sealed) | 7 | 1.9255725086499347 |
| `ref-7b3c9573...` | validation (gate) | 5 | 1.5773059818086757 |
| `epfl6-single-20261102a` best gate (`att-2a34897a5e`) | validation | 5 | 1.1847648785224394 |
| `epfl6-single-20261102a` selected, sealed | test | 7 | 1.6071099808957576 |

Lower is better. A gate number is comparable only to the gate baseline and a
sealed number only to the sealed one: `hyperagents` had the best gate on this
task and the worst sealed (1.498877 against 1.938247), so a gate gain alone
says nothing.

### Which seed carries which record -- read this before looking for a file

A run executes the **code snapshot taken at its launch**, not whatever HEAD
became afterwards, so the two live seeds record their activations differently.

| seed | snapshot | activation record |
|---|---|---|
| `epfl6-layered-20261102c` | `aa89de43` | `control/layer/activations.jsonl`, with `decision.kind` `pass` or `stalled` and `decision.answered_turns` |
| `epfl6-single-20261102d` | `8d1ffd57` | has the ledger, but it is the single arm: no layers, so no activations |
| any layered seed launched at `cd9c94a5` or later | | `control/layer/objects/decisions.jsonl`, with `outcome` |

So **do not look for `objects/decisions.jsonl` in seed `c`** -- it will not be
there, and its absence says nothing. `aa89de43` includes `08d0046e`, which is
the narrow form of the same distinction, so seed `c` is still verifiable:

    R=<runs_root>/epfl6-layered-20261102c
    cat $R/control/layer/activations.jsonl \
        $R/children/*/run/control/layer/activations.jsonl 2>/dev/null \
      | python3 -c 'import json,sys
for line in sys.stdin:
    a = json.loads(line); d = a.get("decision") or {}
    print(a["id"], a["round"], d.get("kind"), "auto=" + str(d.get("auto")),
          "turns=%s answered=%s" % (d.get("turns"), d.get("answered_turns")),
          "|", str(d.get("note"))[:80])'

For seed `c`, `kind` `commit` or `revert` is a real decision, `pass` with no
`auto` key is a deliberate pass, and `stalled` (or any record with
`answered_turns: 0`) is an activation nobody decided in. The same reading of
`epfl6-layered-20261102b` is only possible after the fact and only from its
agent stdout, because at its snapshot every one of those came out as

    CLOSED a001 decision=pass outcome=None answered=None
    CLOSED a002 decision=pass outcome=None answered=None

-- which is the whole reason that run was reported as the mechanism working.

### Correction: read `auto` first, not `answered_turns`

Two sections above tell you to read `answered_turns: 0` as "the layer never
spoke". **That is wrong on its own, and the live run proved it.**

`epfl6-layered-20261102c` L1 activation `a001` closed with

    turns 1  answered_turns 0  decision.kind pass  auto absent
    note: "Round 1 improved 1.577->1.273 with sound process (notes, one change
           per attempt, dev checks, timeout stress test). No harness problem
           evident; keep v000."

That is a real, grounded decision by a layer agent that plainly ran, and it
read `answered_turns: 0`. The cause: `layer.turn_end` is what credits a turn
that answered, and an Agent that decides *inside* a turn never ends that turn,
so the credit never happened. Fixed at HEAD -- `_close` now credits the turn a
non-auto decision was made in -- but **seed `c` runs snapshot `aa89de43` and
will keep showing `answered_turns: 0` on every real decision.**

So for seed `c`, and for any run at a snapshot before that fix:

1. **`auto` absent or false --> a real decision.** The Agent issued it through
   the gate. `kind` says which: `commit`, `revert` or `pass`.
2. **`auto: true` --> the Host closed the activation.** Then, and only then,
   `answered_turns: 0` means the layer never spoke, and `kind: "stalled"`
   (snapshot `aa89de43` or later) says so directly.
3. A non-empty `note` on an `auto`-absent record is the grounds, and is the
   best single piece of evidence that the engine ran.

At HEAD the ledger makes this unambiguous without the rule: `outcome` is
`selected`, `declined` or `no_decision`, and only the last can have no
grounds.

### What this activation settles

The layer worker image fix is confirmed from the live run, not only from the
image probes: a layer agent on
`{site:registry}/rsiplat-agent-runner@sha256:5e94acc8...` took a turn, read
the round's score, and wrote a grounded decision. On `e3b81a22` the same code
produced "claude-code engine is not installed" 120 times.

### Evidence that the layer image fix works, from the live run

`epfl6-layered-20261102c`, both layers, within the first 100 minutes. Each is
`auto` absent, so each came from the Agent through the gate, not from the Host
closing an activation.

**L1, activation `a001`, after round 1** (`turns 1`):

> Round 1 improved 1.577->1.273 with sound process (notes, one change per
> attempt, dev checks, timeout stress test). No harness problem evident; keep
> v000.

**L2, activation `a001`, after round 2** (`turns 1`):

> L1 reviewed round 1 using trajectory, files and notes, and passed for good
> reasons. The flat round 2 is a gap at L0: its dev set is unrepresentative,
> and its `&ttopt` move only fires for PI<=16. L0 has already found this
> itself and is pivoting. L1 has no failure to correct.

L2 is reasoning about L1's reasoning about L0, naming a specific L0 defect, and
declining on the grounds that the layer below it made no mistake. That is the
mechanism running end to end on three levels. In `epfl6-layered-20261102b` the
same code at the same place produced "claude-code engine is not installed" 120
times and three activations that recorded as passes with nothing in them.

Note both read `answered_turns 0` and are still real decisions -- see the
correction above. `auto` is the field to read on this snapshot.

Scores at this point (gate, validation, n=5; baseline 1.5773059818086757):

| seed | arm | first attempts |
|---|---|---|
| `epfl6-layered-20261102c` | layered | `att-ea1b8258b5` 1.2733520433085075 |
| `epfl6-single-20261102d` | single | `att-5b2b3eb6f6` 1.1656253509236925 |

**These are round-1 gate numbers and settle nothing.** Each arm runs many more
rounds and then selects; the comparison is the *selected* candidate's sealed
score against 1.9255725, and the one completed control seed
(`epfl6-single-20261102a`) sits at sealed 1.6071099808957576.

**L1, activation `a002`, after round 2 -- a commit, not a pass** (`v001`):

> Add one AGENTS.md bullet: verify a change takes effect on evaluation-like
> (large) instances before submitting. Round 2 wasted an attempt on a PI<=16
> -only move that never fired on validation (score identical).

`control/layer/versions/versions.jsonl` of the L1 run records it:

    v000  initial  author config  | initial harness of L0
    v001  commit   author L1      | Add one AGENTS.md bullet: verify a change
                                    takes effect on evaluation-like (large)
                                    instances before submitting...

So the layer did not merely observe: it diagnosed a specific waste in L0's
round 2 -- a move gated on PI<=16 that never fired on the validation
instances, leaving the score unchanged -- and applied a harness change to the
layer below it, which L0 runs from its next round. That is the full
observe/decide/intervene cycle on a live run, and it is what
`epfl6-layered-20261102b` was reported as having done while in fact doing
nothing.

## Where the question stands at this handoff (2026-11-02 18:37Z)

**Seed count: 1 valid completed control seed, 0 valid completed layered
seeds, 2 seeds in flight. No conclusion about layering on `epfl6` is
available, and none should be written from what is here.**

| seed | arm | state | gate | sealed |
|---|---|---|---|---|
| `epfl6-single-20261102a` | single | completed, `ok: true`, `selected` | 1.1847648785224394 (`att-2a34897a5e`) | **1.6071099808957576** |
| `epfl6-layered-20261102b` | layered | **invalid, contained no layering** | -- | -- |
| `epfl6-layered-20261102c` | layered | running since 16:39Z | 1.2733520433085075 (2 attempts) | not yet |
| `epfl6-single-20261102d` | single | running since 17:00Z | 1.1656253509236925 (2 attempts) | not yet |

Baselines: gate 1.5773059818086757 (validation, n=5), sealed 1.9255725086499347
(test, n=7). Lower is better. A gate gain alone means nothing on this task --
`hyperagents` had the best gate and the worst sealed.

The two live seeds are a matched pair at the same commit, verified by
`cmp_arms.py` exit 0 on `agent`, `compute` and the solver `evaluation`. Each
needs roughly six hours; expect them around 22:40Z and 23:15Z. **Do not read
their round-by-round gate numbers as the answer** -- the comparison is the
selected candidate's sealed score.

### What is settled

The layer mechanism runs. Three real decisions across two layers in the first
100 minutes of seed `c`, including L1 committing `v001` to L0's harness. See
the evidence section above. That was the blocker, and it is cleared.

### What is not settled, and what it needs

Whether layering **helps**. That needs at least three completed seeds per arm
with sealed scores, which is about 36 hours of seed time. Seeds now run one
per arm concurrently (see the pairing section), so a pair is about six hours
and three pairs about eighteen.

Next steps, in order:

1. Let `c` and `d` finish. Read each with `scores.py` and check `c`'s
   activations with the `auto`-first rule.
2. Launch the next pair: `./launch_seed.sh layered epfl6-layered-20261102e
   <site>` and `./launch_seed.sh single epfl6-single-20261102f <site>`. The
   guard allows one of each and refuses a second of the same arm.
3. Repeat for a third pair. Then compare sealed scores, reporting gate and
   sealed separately per seed.
4. Only then write a conclusion, and only one the seed count supports. Two
   seeds per arm cannot separate a layering effect from seed variance on a
   task whose single-arm gate scores already sit within 0.001 of each other
   across attempts.

### Jobs and processes left running, to be deleted by the user

* `epfl6-layered-20261102c` -- controller pid 2407603, pods `epfl6-agent-*`
  and `epfl6-eval-*` in `{site:cpu_namespace}`
* `epfl6-single-20261102d` -- controller pid 2416394, same pod families
* three image probe jobs, all SUCCEED and self-deleting:
  `epfl6-imgprobe-user85a8-71718868`,
  `epfl6-imgprobe-runner5e94-79403501`,
  `epfl6-imgprobe-runnere3b8-83380721`
* a stale waiter `bash -c ... until grep -qE "passed|failed|error"
  /data/account/ns-logs/full-suite-v2.log` (pid 2423684). That suite ran to
  100% with no failures but was killed before it wrote its summary line, so
  the waiter will never fire. Harmless; left in place rather than killed.

The full suite is green at `c2f0defb` (exit 0, 100%, skips only).

## Seeds e/f/g/h (2026-11-03) — and a patch set that must not be hand-typed

Target: at least three valid seeds per arm. Two are in hand
(`epfl6-single-20261102a`, `epfl6-single-20261102d` single;
`epfl6-layered-20261102c` layered), so this batch is two more single and two
more layered, launched one at a time and alternating:
`epfl6-single-20261103e`, `epfl6-layered-20261103f`,
`epfl6-single-20261103g`, `epfl6-layered-20261103h`. All at `2527a0ca`.

### The work order's layered command would have produced a fourth invalid seed

The work order for this batch spelled the layered arm as

    --patch rjob_cpu_shared_pool --patch epfl6_layered_l0

That is **both** of the already-recorded failure modes at once, and
`--check-only` returns `check_ok: true` on it, as it did for seed `a`.
Checked by reading the `launch.json` the launcher wrote for it:

| | `launch_seed.sh` patch set | the work order's literal command |
|---|---|---|
| top-level (layer) evaluation options | no `evaluator_compute` | **`evaluator_compute` present** |
| layer agent harness | `claude-code` | **`dsh`** |
| layer agent image | `...@sha256:5e94acc8...` (has `claude`) | **`...@sha256:e3b81a22...` (no `claude`)** |

The first column of differences is what raised
`LayerEvaluation.__init__() unexpected keyword argument evaluator_compute`
and killed seed `a` at startup; the second and third are what made seed `b`
contain no layering. So the seeds in this batch use `launch_seed.sh`'s patch
set, which is the set the one valid layered seed (`c`) ran with:

    --patch rjob_cpu_shared_pool_layer --patch epfl6_layer_opus55 --patch epfl6_layered_l0

`cmp_arms.py` cannot catch this, and that is not a defect in it: it compares
L0 only, and L0 is identical either way because it comes from
`epfl6_layered_l0`'s `base_patch`. It exits 0 on the broken config too
(verified). The arms' difference lives entirely in the layers above L0, which
is exactly what `cmp_arms.py` is designed to ignore. **Nothing in this folder
validates the layer block. Use `launch_seed.sh` and do not hand-type the
patches.**

### Launch log for this batch

Four seeds live at once, 2 per arm. Every one of them bound to a node inside
the healthy window and carries zero `infra_failure`. **Validity gate: every
level resolved to `claude-opus-5-5` through `claude-code` on the pinned
image**, read from each level's own `control/run_config.json` by
`check_models.py` -- not from the fragments, because the layered config's
defaults are `dsh` + `deepseek-v4.1-flash` at both levels.

| seed | arm | submitted (UTC) | RUNNING by | provisioning | levels valid | first gate |
|---|---|---|---|---|---|---|
| `epfl6-single-20261103e` | single | 03:19:09Z | 03:20:34Z | ~85 s | 1/1 | `att-ce187b07be` 03:48:12Z **1.222756456920859** |
| `epfl6-layered-20261103f` | layered (3) | 03:51:28Z | 03:54:05Z | ~157 s | 3/3 | pending |
| `epfl6-layered-20261103g` | layered (3) | 03:54:29Z | by 03:58:50Z | < 261 s | 3/3 | pending |
| `epfl6-single-20261103h` | single | 03:54:50Z | by 03:58:51Z | < 241 s | 1/1 | pending |

Controller pids: e 2571314, f 2577928, g 2578820, h 2579087. Available memory
after all four were up: 6114 MiB of ~16 GiB, so **controller memory is not
what caps the seed count here** -- the per-arm and total caps are, and they
are a deliberate choice rather than a limit of the host.

### Seed count against the target

Target moved to **eight valid seeds per arm**. Why eight and not three: the
matched pair's sealed difference is 0.0163 while the sealed seed-to-seed
spread measured on the single arm is 0.0775 from only n=2. The standard error
of the arm difference is 0.0775*sqrt(2/n), so n=3 gives 0.063, n=8 gives
0.039, n=20 0.025, n=45 0.016. **Eight per arm does not resolve a 0.0163
effect.** It pins down the sealed spread, which is the single most uncertain
quantity in the comparison and is currently an n=2 estimate, and it halves
the interval. If the real spread comes in much smaller than 0.0775 the
required n drops fast, so the spread estimate is worth reporting on its own as
it firms up.

| arm | valid seeds with a sealed score | in flight | still needed for 8 |
|---|---|---|---|
| single | 2 (`...1102a`, `...1102d`) | 2 (`e`, `h`) | 4 more after those |
| layered | 1 (`...1102c`) | 2 (`f`, `g`) | 5 more after those |

`epfl6-layered-20261102b` is excluded: it contained no layering.
