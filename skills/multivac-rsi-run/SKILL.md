---
name: multivac-rsi-run
description: Delegate a hard iterative optimization problem to an already-deployed multivac_rsi platform using a caller-supplied judge script (script-judge) and the inbound workflow (multivac_rsi.inbound submit, status, fetch, result, and run_config --fork-from). Use when an external Agent or user wants Multivac-RSI to autonomously optimize code, prompts, agent harnesses, or model weights against a custom practice/sealed evaluation split and return a verified artifact.
---

# Running a Problem-Solving Task on Multivac-RSI

Use this skill **after** Multivac-RSI is deployed on your host or cluster. If
the platform is not set up yet (site profile, compute backend, container
images), start with [`skills/multivac-deploy/SKILL.md`](../multivac-deploy/SKILL.md).

## Role and Trust Boundary

You (the external Agent or operator) act as the **caller / problem owner**:

- You design the starting workspace (`workspace_seed/`), the `practice` split,
  the held-out `sealed` split, and the scoring script (`judge/judge.py`).
- You do **not** need an opaque wrapper to hide your own benchmark from
  yourself.
- Multivac-RSI enforces the trust boundary on the **inner improving Agents**
  (L0 / L1 / L2): it freezes your judge bundle and splits under a Host-private
  directory, never stages `sealed` into the inner Agent workspace, scores only
  Host-frozen candidate snapshots, records cryptographic `judge_identity` and
  repeat `judge_dispersion`, and returns one verified `result.json` + final
  artifact when the run completes.

## Step 1 — Decide Whether to Delegate

Delegate a sub-problem to Multivac-RSI when all three hold:

1. **Automated grading**: you can write a script or command (`judge.py`) that
   scores a candidate directory and outputs JSON metrics (deterministic tests,
   benchmarks, simulators, or an LLM-as-a-judge rubric).
2. **Iterative search headroom**: improving the artifact benefits from many
   edit-evaluate cycles (code optimization, solver algorithms, prompt/harness
   tuning, or post-training weights) over minutes to days.
3. **Held-out verification matters**: you can partition your evaluation cases
   into a `practice` split (visible for iteration / Gate scoring) and a
   `sealed` split (opened once by the Host at finalization).

## Step 2 — Scaffold the Task Package and Judge

Run the standalone scaffolder (imports nothing from `multivac_rsi`, safe with
`python3 -I`) to generate a ready-to-edit problem bundle and `run_config.json`:

```bash
python3 -I skills/multivac-rsi-run/scripts/scaffold_problem.py \
  --output ~/rsi-problems/my-problem \
  --task-id my-problem \
  --metric score \
  --direction maximize \
  --repeats 1 \
  --final-repeats 3 \
  --backend docker
```

This creates:

```text
~/rsi-problems/my-problem/
├── task_spec.json             # Goal, budget defaults, candidate contract
├── workspace_seed/            # Starting files the inner Agent is allowed to edit
├── references/baseline/       # Frozen baseline candidate for apples-to-apples comparison
├── judge/judge.py             # Your scoring script (frozen by Host on launch)
├── splits/
│   ├── practice/cases.json    # Gate & Agent-visible development cases
│   └── sealed/cases.json      # Host-only held-out cases (never staged to Agent)
└── run_config.json            # Ready for multivac_rsi.inbound submit
```

Edit `workspace_seed/`, `references/baseline/`, `splits/practice/`,
`splits/sealed/`, and `judge/judge.py` for your actual problem. See
[references/judge-contract.md](references/judge-contract.md) for the exact
command placeholders, JSON output schema, stochastic / LLM-as-a-judge
dispersion settings (`repeats`, `final_repeats`, `dispersion_max_std`,
`pass_env`), and compute-lease judge execution (`execution: "compute"`).

For a minimal working reference already in the repository, see
`examples/task_packages/script_judge_example/` and
`examples/run_configs/script_judge_example_local.json`.

## Step 3 — Choose Run Shape, Backend, and Budget

Adjust `run_config.json` before submitting:

- **Single-layer (L0) vs Multi-layer (`rsi_layer`)**:
  - Start with a single layer (L0) when the inner Agent edits the target
    code/harness/weights directly.
  - Add an upper layer (`rsi_layer`) when you want a meta-Agent (L1/L2) to
    monitor stagnation and rewrite the lower layer's harness or search
    strategy across child runs.
- **Compute backend**:
  - Use `docker` for single-machine container runs, or your site's registered
    `multivac_rsi.compute_backends` plugin (such as Slurm or Kubernetes) for
    multi-node / GPU workloads.
  - Set `task_setup.options.evaluation.options.execution` to `"local"` (fast
    isolated subprocess on the control host) or `"compute"` (runs the frozen
    judge inside a `Role.HEVAL` compute lease on `evaluator_compute`).
- **Deadline & budget**:
  - Always bound delegated runs with `--deadline` (seconds or ISO-8601) and
    optional `--budget FIELD=VALUE` flags. `multivac_rsi.inbound submit` only
    tightens budgets and automatically reserves `final_reserve_s` so held-out
    finalization finishes inside your deadline.

## Step 4 — Preflight and Submit via `multivac_rsi.inbound`

First validate the config without starting a run:

```bash
python3 -m multivac_rsi.inbound submit \
  --config ~/rsi-problems/my-problem/run_config.json \
  --deadline 7200 \
  --check-only
```

Inspect the JSON output (`ok`, `tightened`, `warnings`). If `warnings` notes
that the deadline leaves little margin for final evaluation, raise `--deadline`
or lower `final_repeats` / split size.

Then submit the real run:

```bash
python3 -m multivac_rsi.inbound submit \
  --config ~/rsi-problems/my-problem/run_config.json \
  --run-id my-problem-001 \
  --deadline 7200 \
  --budget max_attempts=12
```

Record the returned `run_id` and `run_dir`. See
[`docs/INBOUND_ENTRY.md`](../../docs/INBOUND_ENTRY.md) for all flags and
tightening rules.

## Step 5 — Monitor, Fetch, or Fork

Check live state and verdict (returns one JSON object):

```bash
python3 -m multivac_rsi.inbound status my-problem-001
```

Once finished (`state: "ended"`), fetch the verified `result.json` and final
candidate artifact into a clean destination directory:

```bash
python3 -m multivac_rsi.inbound fetch my-problem-001 ~/rsi-results/my-problem-001
```

You can also derive a `result.json` read-only from any existing run directory
without modifying it:

```bash
python3 -m multivac_rsi.inbound result <run_dir>
```

If a run reached its budget or deadline while still improving, branch and
extend it from the best scored attempt (preserving full scored history and
lineage):

```bash
python3 -m multivac_rsi.run_config \
  --fork-from <run_dir> \
  --after-attempt <attempt_id> \
  --into <new_run_dir> \
  --extend-wall-hours 24 \
  --extend-attempts 10
```

## Step 6 — Acceptance Checklist Before Merging Back

Before applying the fetched artifact back to your own repository, verify all
five fields in `result.json`:

1. **Outcome & selection**: check `verdict` and `acceptance.selected_by`
   (`"agent"` vs `"host_handover"`).
2. **Held-out beat baseline**: compare `held_out.selected.metrics` against
   `held_out.baselines` on the `sealed` split, not just the `practice` gate
   score.
3. **Judge identity**: verify `held_out.selected.judge_identity.sha256` matches
   the frozen judge digest you expect.
4. **Judge dispersion**: inspect `held_out.selected.judge_dispersion.<metric>`
   (`n`, `mean`, `std`, `min`, `max`, `consistent`). Confirm the improvement
   over baseline clearly exceeds judge `std`.
5. **Integrity**: confirm `candidate.digest_matches` is `true` and inspect
   `practice_carryover` for any leakage warning.

## Optional: Binding & Using Logical Devices (`device.*`)

If your task exposes external environments, simulators, sensors, or read-only
data sources as **Logical Devices** (see `docs/LOGICAL_DEVICES.md`), bind them
explicitly via the optional top-level `logical_devices` array in your run
configuration:

- **Component providers** (e.g. `osworld`, `mubench`) expose one member and
  allow omitting `member`.
- **Collection providers** (e.g. `spatialrt` with `nav3d` / `isaaclab` /
  `robocasa_vla`) require an explicit `member` per binding; never rely on
  wildcard access.
- Inside an active run, interact with bound devices through AgentGate:
  1. `device.list` — discover devices authorized for your role.
  2. `device.describe` — read projected capability schemas, limits,
     `descriptor_revision`, and whether a capability is `managed` or `leased`.
  3. `device.call` — invoke `managed` capabilities with
     `expected_descriptor_revision` and a unique `request_id` per intent
     (for two-phase collectors like OSWorld `desktop.collect`, use distinct
     `request_id`s for `phase="submit"` and `phase="execute"`).
  4. `device.state` — inspect restricted device state or reconcile an
     in-flight/interrupted `operation_id`.
- For `leased` capabilities (such as SpatialRT `sim.collect`), follow the
  `invocation.operations` guidance returned by `device.describe` and use the
  standard `lease.request` / `lease.exec` / `lease.release` flow rather than
  `device.call`.
