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

Evaluator pods for that run are named `epfl6-eval-20261102-*`; they are
short-lived shard workers (four shards), so seeing one STOPPED is normal.

Add a row here for every further seed **before** submitting it.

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

## Stopping a run

    PYTHONPATH=src python3 -m rsiplat.runs stop <run_id>

To reach the pods by hand, every `rjob` verb except `submit` needs
`KUBEBRAIN_NAMESPACE=<cpu_namespace>` in its environment — `list`, `get`,
`events`, `logs`, `stop` and `delete` have no namespace flag, so without the
variable `rjob get` prints nothing and `rjob delete` answers "non-existent".
