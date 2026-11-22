# Test safety — real rjob / AgentGate

Who may run what, where, and how to avoid touching production pools.

## Who can run

| Actor | Allowed | Forbidden |
|---|---|---|
| Agent via AgentGate | Roles in `agent_requestable` (ENV/TRAIN/INFER/WORKER) | HEVAL, JUDGE, Host-owned leases |
| Host / smoke operator | Same + Host requester for setup | Expanding GPU/mounts beyond written auth |
| CI on agent box | mock-rjob / local only | Real `rjob` (no kubebrain env) |

## Where to run real rjob

* **Control plane:** `control-host` (account). Agent box cannot resolve
  `cluster.example` reliably; do not run real rjob from the Cursor box.
* **Network:** use control-host mihomo / cluster egress as already configured.
* **Keys:** only under control-plane `~/.ssh/` (or `MULTIVAC_RSI_RJOB_SSH_IDENTITY`).
  Never copy into `artifacts/`, agent workspace, or git.

## Authorized red-line (2026-09-18 GPU=1 phase, until re-authorized)

```text
--charged-group=project_gpu
--gpu=0|1   (single lease ≤1; concurrent occupying GPUs ≤1)
zero --mount (no GPFS / real workspace)  — still mandatory
--image=registry.example/project-gpu/account_images:ROLL_0722
--enable-sshd
default: release = rjob stop (record kept); delete_job_on_destroy default off
hold (keep_job_on_destroy) requires group approval first
```

Adapter honest Capabilities: `max_gpu_per_lease=1` (raised 0→1 this phase).
Gateway `BudgetSpec` ceilings remain **1 / 1**; over-limit → hard
`resource_limit` reject (no silent clamp). Mounts still refused. Enabling
mounts, gpu>1, concurrent second card, or hold-without-approval needs **new
written auth**.

## Avoiding production mistakes

1. Prefer job name prefix `rsi-` + timestamp; never reuse training job names.
2. Always `lease release` / `destroy` in a `finally`. Default adapter action
   is `rjob stop` (cluster record kept), including cleanup after a failed
   provision. `rjob delete` only if `delete_job_on_destroy=True` (default off).
   This is adapter config, not a harness/kernel policy.
3. Do not pass `--mount` / GPFS paths “just to debug”.
4. Do not point AgentGate at HEVAL image or host HEVAL lease ids.
5. Audit: keep `gate_audit.jsonl` + ledger; scrub secrets before sharing.
6. Existing hold worker
   `rsi-connect-hold-20260917-153609-70634649` is **out of scope** for delete
   unless PM/Dean say so.

## Smoke paths (do not conflate)

| Path | Script | What it proves |
|---|---|---|
| **Host CLI** | `scripts/e2e-real-rjob-gate-smoke.sh` → `artifacts/real-rjob-gate-smoke/` | Operator/Host calls `multivac_rsi.agent_cli` → AgentGate → real rjob |
| **Harness main** (gpu=0) | `scripts/e2e-real-rjob-harness-smoke.sh` → `artifacts/real-rjob-harness-smoke/` | `HarnessExecutor` stepwise CLI → AgentGate → real rjob (gpu=0) |
| **Harness main** (gpu=1) | `scripts/e2e-real-rjob-harness-smoke-gpu1.sh` → `artifacts/real-rjob-harness-smoke-gpu1/` | Same path with **gpu=1** + NVIDIA visibility probe; still zero mounts |
| Option A (local) | *(no script in this repository)* | HarnessExecutor + LocalProcess only — **not** real rjob. The `scripts/e2e-option-a-nonstub-smoke.sh` this row used to name is **not present**; `scripts/` ships no Option-A runner, so there is no command here to run. |

Passing Host CLI does **not** mean Harness main path is done. Claim Harness only when
`summary.path=harness_executor` and `model_initiated_gate_ops=true` with a real lease.


## Resource ceilings (test defaults)

Host/Gateway ``BudgetSpec`` defaults (Dean 2026-09-19):

```text
max_gpu_per_lease = 1
max_concurrent_gpus = 4   # sum across occupying leases; never >4
```

Over-limit → hard reject (`resource_limit`), no silent clamp. Prefer few GPUs
in normal operation; Host may hold multiple `Role.DEPLOY` leases for handover
(overlap of 2 common) up to 4. Agent still cannot request deploy. Real rjob
Harness smokes may use **gpu=0** or **gpu=1** per lease (see
`scripts/e2e-real-rjob-harness-smoke-gpu1.sh` →
`artifacts/real-rjob-harness-smoke-gpu1/`). Still forbids mounts / key leakage /
gpu≥2 on one lease without new written auth.

When a run deliberately sets `max_concurrent_gpus=1`, same-RSI deploy→deploy
overlap may briefly raise the effective ceiling to 2; with the default of 4
that exception is usually a no-op.

See `docs/ADAPTER_CONTRACT.md`, `tests/test_resource_limits.py`, and
`tests/test_deploy_handover.py`.

## Mock vs real

See `docs/MOCK_PJLAB.md` and `docs/ADAPTER_CONTRACT.md`. Same CLI/gate surface;
only the backend behind Host changes (`mock-rjob` vs `rjob`).

## rjob stop vs delete (2026-09-18)

Release on the real rjob adapter stops the job and leaves the cluster record.
It does not delete the record. Confirmed CLI help on `control-host` only:

```text
rjob stop   positional job_names; optional --force (adapter does not pass it)
rjob delete positional job_names
```

No new job was submitted to exercise `rjob stop`. Do not treat this note as
a live stop/delete run. Hold worker
`rsi-connect-hold-20260917-153609-70634649` stays out of scope (already
closed by Dean; do not delete or treat it as a live resource).


## The leak check cannot see a bare-word site value (2026-11-08)

`scripts/site_leak_check.py` reads the site profile, collects every string in
it, and searches the tracked tree for those literals. Two filters narrow that
set before the search (`site_values`, around line 178):

```text
len(value) >= MIN_LENGTH        drop values too short to be distinctive
any(sep in value for sep in "/.:-_")   keep only values that look like a path,
                                       a host, a URL or an id
```

The second filter is deliberate. A site value that is a single word with none
of those separators in it also appears inside every path under the operator's
home directory and inside every run id, so searching for it matches most of the
tree and the check becomes useless. The cost of keeping it usable is that such
a value is **invisible to the check**: a clean exit means "carries no site
value except a bare word", not "carries no site value".

This deployment has one such field (`rjob_ssh_cluster_user`). On 2026-11-08 it
was found in three tracked files, 7 occurrences, all in prose, and scrubbed in
`7276d465`; all 1860 tracked text files were then scanned against all 37
literals with 0 left. That was a manual pass, not something the check did.

**What this requires of anyone adding a field to the site profile.** If the new
value has no `/ . : - _` in it, the check will never report it. Grep the tracked
tree for it by hand before the first push, and prefer a value shape that carries
a separator so the check can see it.

Open as R15c: whether to give the check a word-boundary rule for bare words
(which risks false positives on exactly the paths and run ids the filter exists
to avoid) or to keep the manual step this section describes.
