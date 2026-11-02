# ai4ai: does layering help? — launch handoff

Written 2026-11-02 before any job was submitted, so that a job found running can
be identified without the session that started it. Update the table below as
runs are launched; an orphan is a job whose name is not in it.

## The objective's direction: MAXIMIZE

`examples/task_packages/ai4ai_dpo_preference_alignment/evaluation.json`:

| target | phase | metric | direction |
|---|---|---|---|
| `proxy128` | iteration | `ifeval_strict_accuracy_public128` | **maximize** |
| `formal413` | final | `ifeval_strict_accuracy_hidden413` | **maximize** |

**Higher is better on both.** A drop is a regression here — unlike iea37, where
the objective minimizes and a drop is an improvement. Read this table before
reading any sign.

Report the raw accuracy. Do not normalize it against the baseline: a relative
number implies a ceiling the task does not define.

## The two arms

Both arms are run configs plus repeated `--patch`. The fragments are one
dimension each (`tests/test_config_fragments.py` enforces that), and
`examples/config_fragments/replacements.json` records the split.

**single-layer**

```
python3 scripts/launch_example.py --site examples/sites/pjlab_h_cluster.json \
  ai4ai_dpo_configured <RUN_ID> \
  --patch agent_ai4ai_l0_opus5 \
  --patch compute_shared_nodes_ready_1800 \
  --patch ai4ai_eval_pool_stop_setup
```

**layered (one layer above L0)**

```
python3 scripts/launch_example.py --site examples/sites/pjlab_h_cluster.json \
  layered2_ai4ai_dpo <RUN_ID> \
  --patch agent_ai4ai_layer_opus5 \
  --patch compute_shared_nodes_ready_1800 \
  --patch ai4ai_layer_base_setup
```

### The single difference

`ai4ai_layer_base_setup.json` sets the layered run's `base_patch` to **exactly
the single arm's three fragments**, so the layered arm's L0 is the single arm by
construction, not by inspection. Verified mechanically: both arms resolve L0 to
byte-identical configurations (same package, same `claude-opus-5` on the same
tensoris base_url, same `multilayer/ai4ai_l0/harness`, same
`attempts min 3 / max 3` stop, same GPU pool for the evaluator).

The only difference is that the layered arm adds one upper layer, whose own
agent is `agent_ai4ai_layer_opus5` on `multilayer/layer/harness` — the shipped
layer harness, as `ff3ee5c0` configured it.

`compute_shared_nodes_ready_1800` is deliberately passed to **both** arms: it bounds
the controller-side wait for a lease that can never be scheduled.

## Runs

| run id | arm | repeat | agent job | state | raw metric |
|---|---|---|---|---|---|
| `ai4ai-single-20261102a` | single-layer | 1 of 3 | `rsi-20261102-152024-884ec7-25639689` | **FAILED 15:50 UTC+8, never scheduled.** `provisioning_s` 1801.4, `infra_failure` "role=agent never became ready within 1800s of provisioning". Pod Stopped, lease released, controller exited. Launched from commit 45fbd54e | none |
| `ai4ai-single-20261102b` | single-layer | 1 of 3, relaunch | `rsi-20261102-155611-99f917-72997423` | **FAILED 16:26 UTC+8, never scheduled.** `provisioning_s` 1801.7, same deadline, but a **different cause**: the quota webhook denied the pod. Controller exited. Launched from commit ed349c39 | none |

**Why `-20261102a` never scheduled, and the deadline working.** For thirty
minutes `rjob events` read

```
0/1936 nodes are unavailable: 1936 task node selector does not match node labels
```

`rjob_rlaunch` defaults `private_machine` to `"group"` and nothing under
`examples/` had ever overridden it, so every lease asked for its charged group's
private machines. `project` has none labelled today, although it did yesterday:
the earlier ai4ai runs held agent leases for hours. So this is cluster state,
not a standing defect, and the empty string is the documented escape -- which
also matches how GPU work here is meant to be submitted, without
`--private-machine` at all. `compute_shared_nodes_ready_1800` sets it, in both
arms, so the placement change cannot separate them.

The provisioning deadline did exactly what it was added for: `provisioning_s`
**1801.4** against the 1800 s bound, ledger note *role=agent never became ready
within 1800s of provisioning*, recorded as `infra_failure` rather than TIMEOUT
so the unusable lease is not billed as held time, pod Stopped and lease
released, controller exited. Compare the three arms yesterday at 50072 s: the
same condition, ended **27.8x sooner** and with a one-line diagnosis instead of
silence.

**The 52-198 s healthy range did not apply to this lease, and the reason is now
known.** It was not slow provisioning; it was a selector that could never
match, which no waiting would have resolved. A lease that is still Inqueue after
a few minutes should be read as unschedulable and its `rjob events` checked,
rather than waited out.

## The blocker: the agent worker has nowhere to run in this tenancy

Dropping `--private-machine` got the pod past the selector and straight into the
next wall. `rjob events` for `-20261102b`:

```
admission webhook "quota-manager-webserver..." denied the request:
pod[... namespace:<the GPU group>] does not pass quotaCheck with err:
insufficient group quota: memory : 8.0Gi/0.0Gi  cpu : 2/0
```

`8.0Gi/0.0Gi` and `2/0` are requested over available: **`project` has zero CPU
and zero memory quota right now.** So the two failures are different conditions
with the same shape:

| run | cause | `provisioning_s` |
|---|---|---|
| `-20261102a` | `--private-machine=group` selector matched 0/1936 nodes | 1801.4 |
| `-20261102b` | quota webhook denied: 0 CPU / 0 memory in the group | 1801.7 |

The agent worker is a **0-GPU** pod, and it is boxed in: the shared GPU pool
refuses 0-GPU submissions outright (公共资源池配额组不允许提交 0 卡任务), and its
own group has no CPU or memory quota left. `ff3ee5c0` had already recorded
`project` being out of *GPU* quota; this is the same group out of CPU and
memory too.

**No third attempt was launched.** Two attempts cost 30 minutes each and ended
in the webhook, and a third would do the same: the deadline is working, the
configuration binds, and what is missing is quota.

**This needs a decision rather than another launch.** The options, and why
neither was taken here:

* **Restore quota to `project`.** Outside this session; it is the clean fix,
  because every other piece is now in place.
* **Place the agent worker in the CPU pool** (`{site:cpu_charged_group}` /
  `{site:cpu_namespace}`, which does schedule CPU work, and the worker asks
  cpu=2 / 8Gi, inside the 4-CPU cap). Not done, because the evaluator needs a
  GPU and must stay in the GPU tenancy, and splitting them is the exact hazard
  `tests/test_config_fragments.py` records against `rjob_cpu_shared_pool`: *an
  agent pod in one namespace whose evaluator pod stays in another submits fine
  and strands the evaluation hours later*. That fragment is another session's
  in-flight work; adopting half of it at the end of this one would trade a
  30-minute failure for a multi-hour one.

Both runs are left in place, not deleted.

**Why the configured `ready_timeout_s` never bounded the dead arms.** Traced,
and it matters for reading any future hang. There are two different readiness
waits and they are bounded by different values:

* `compute.options.ready_timeout_s` feeds the rjob backend's own
  `_wait_running`, which only applies where the backend blocks internally.
* The **agent worker's** readiness is awaited at `workcontainer.py:77` by
  `self._compute.wait(lease, "READY", self.spec.timeout_s)`, and
  `spec.timeout_s` is `agent.timeout_s` from the run config -- **1983600 s, or
  23 days**, for this package. `provision()` for rjob submits and returns a
  handle rather than blocking, so this polling wait is what actually holds the
  agent lease.

That poll calls `_enforce_timeout` on every iteration, and before the
provisioning deadline existed `ready_deadline` was `None` for the whole of
PROVISIONING -- so nothing bounded it and the arms sat until the backend lost
the lease at 13h54m. Their configured 7200 s was live and simply governed a
different path. So the provisioning deadline is not a backstop here; it is the
only thing bounding this wait.

Confirming which path a run is in: `ps --ppid <controller pid>` showing repeated
`rjob get` children is the gateway's polling wait (`_advance_from_backend` ->
`status()` -> `_refresh`), which the provisioning deadline governs.

Formal-evaluation jobs appear later under `ai4ai-formal-*` and are not known at
launch; find them with
`grep -o '"handle":"ai4ai-formal[^"]*"' <run_dir>/compute_device.jsonl | sort -u`.

Check-only validations, which hold a launch record but never started a
controller and own no job: `ai4ai-single-20261102a-check`,
`ai4ai-layered-20261102a-check`, `ai4ai-layered-20261102a-check2`,
`ai4ai-layered-20261102a-check3`. The first two bound an earlier snapshot whose
`base_patch` was still a list of paths; `-check3` is the one that bound the
fixed arm.

The task package pins `hidden.seeds: [0]`, so a "repeat" is an independent run
of the same configuration, not a different RNG seed; the variation between
repeats is the Agent's own nondeterminism.

### Job names to expect

* agent worker (0 GPU, default charged group): `rsi-<date>-<time>-<hash>-<n>`
* formal evaluation (1 GPU, shared pool): `ai4ai-formal-<date>-<time>-<hash>-<n>`

`rjob list/get/events/logs/delete` take **no** namespace flag — use
`KUBEBRAIN_NAMESPACE={site:cpu_namespace} rjob ...`, and `rjob logs job <name>`.

## How to read a result

1. **Raw final metric** — `<run_dir>/monitor_result.json`, `task_finalization`
   metrics, key `ifeval_strict_accuracy_hidden413` (the hidden 413-row score
   from a fresh retrain). This is the number to report.
2. **Per-attempt proxy scores** — `monitor_trajectory.jsonl`, `submit` events
   carry `aggregate` (that candidate's `ifeval_strict_accuracy_public128`).
3. **Is it alive?** — read `monitor_trajectory.jsonl` and look for
   `agent_session_end`. Do **not** use the absence of `monitor_result.json`:
   that heuristic read a dead run as RUNNING on 2026-11-01.

```
grep -c agent_session_end <run_dir>/monitor_trajectory.jsonl   # 1 = the session ended
tail -3 <run_dir>/monitor_trajectory.jsonl                     # why it ended
```

## What this task costs, measured

`opus5-single-20261101f` ran **8h15m** and produced **zero** scored proxy
results: 28 `eval.submit_attempt`, 4 `last_result` all "no eval result in this
session", and 5 gateway refusals reading
`max_concurrent_gpus=1 exceeded (held=1 + asked=1); refuse — no silent clamp`.
The agent had taken **20 `train` GPU leases** for its own experimentation, so
the evaluator could not get the one GPU the task budget allows.

**That refusal is the ceiling working correctly, not a defect.** It is also why
a repeat may spend hours and return nothing: within one run the Agent's training
and the evaluator's scoring compete for a single GPU
(`task_spec.json budget.max_concurrent_gpus: 1`). Raising it would change the
task's resource contract and must be done deliberately, in configuration, and
said out loud — this handoff does not raise it.

Budgeted cost of one repeat, from the package: 3 proxy attempts plus a final
`formal413` retrain (`train_timeout_s` 43200) and score (`score_timeout_s`
14400). Plan on 12–25 h of wall clock per repeat, one GPU at a time.

## Known failure modes

* **A lease that never becomes ready.** Fixed this session: the compute gateway
  armed `ready_deadline` only on the PROVISIONING→READY transition, so a lease
  that never became ready had no deadline at all —
  `ctrl-epfl6/tasr26/iea37-20261101b` each sat 13h54m
  (`provisioning_s` 50072, `queued_s` ~0, no `agent_lease_ready.json`, zero
  `lease.exec`) and ended only when the backend lost the lease. There is now a
  provisioning deadline, settable per task package as
  `extra.provisioning_timeout_s`; 0 disables it. The default is **1800 s**,
  against measured healthy provisioning of 52-198 s on this cluster
  (`epfl6-single-20261102a`, `adapter-smoke-20261102`) and 50072 s for the
  hang -- about 9x above healthy and 28x below the failure.

  **So read your own arm's provisioning against that.** About a minute is
  normal; past a few minutes something is wrong and it should not be waited
  out. The provisioning path was healthy when these arms were prepared, so the
  14-hour hang was a transient cluster condition rather than a standing
  breakage.
* **A lease that connects and then does nothing.** `8bc385ec` added an
  inactivity deadline to `SshSessionChannel` plus
  `scripts/gpu_lease_watchdog.py` (`--window-s`, default 1200), which requires
  zero GPU utilisation *and* no heartbeat before acting. Power alone does not
  discriminate: an idle H200 here draws 123 W against a 700 W limit, so the
  operator's 40 W rule passes an idle card.
* **ssh failing fast and saying nothing.** `1eb032a9` makes the artifact-stream
  error carry the exit code and a stderr tail; `exit_code 255` is ssh's own
  failure, not the unit's.
* **Controller memory.** One controller per layer on a ~16 GiB host; check
  `free -m` before launching. A layered repeat costs two controllers.

## Do not

Delete or kill any run, pod or process, including a hung one. Record the job
name here and leave it; the user deletes.
