# Disjoint target colours per split (2026-11-14)

The first packaging put AISLE `color_001`'s one target into dev, validation and test under three
instance ids (`02_SPLITS.md`). Three runs then showed what that costs: `v02acc-c5-aisle-20261112a`,
`-20261112c` and `v02cpu-c5-aisle-20261114a` ended ok, and the 11-14 run's numbers were bit-identical
to an 11-12 run (2.717 to 0.2357 CIEDE2000). The held-out score only re-measured the selected plan on
the target it was selected on. This record replaces that design. No run was launched for it.

## 1. What changed, by layer

**Task package and config** (everything in this change):

- `prepare_source.py` builds a 24-instance source with one target colour per instance and disjoint
  splits (section 2). It can reuse a dump an earlier preparation converted and verified
  (`--trees`), so this preparation loaded no pickle; the dump is still re-checked against all 102
  published observations and 84 published colour differences before anything is written.
- The frozen tree dump moved from every instance directory to `checker/model_trees.json`, and
  `checker/score.py` reads it from beside itself (section 3).
- `metric.id` is now `mean_best_delta_e_2000`, because a split's score is the backend's mean of the
  per-instance best CIEDE2000. The solver time limit dropped from 900 s to 300 s per instance (eight
  instances per evaluation; the reference solver takes about a second).
- `opening_brief.md`, `agent_protocol.md`, `README.md`, `task_spec.json`, `targets.json`,
  `evaluation.json` and the run configuration say the targets vary and the held-out ones are
  unseen; `monitor_rules.json` adds the new source's name, `sealed/witnesses`, `color_4targets` and
  `color-matching-safety`.

**Registered plugin** (`solver-checker`, `src/rsiplat/task_evaluations/solver_checker.py` and
`src/rsiplat/score_backends/solver_checker.py`): **no change.** It already takes several instances
per split, scores each by the configured `objective` mode and reports the split mean.

**Platform (`src/rsiplat`)**: **no change.** Section 3 records one platform behaviour that the
package now accounts for; it is by design and needs no change here.

## 2. Selection rule

Inputs read from the clone (AISLE `ff377f3b`, read with `python3 -I`, nothing executed):
`tasks/chemistry/color_001/input.json` (target `test_74`, reagent table, budget, simulator digest)
and `tasks/chemistry/color_4targets/input.json` (targets `test_74`, `test_156`, `test_215`,
`test_235` against the same simulator digest and the same reagent table; both are checked).

- **Published targets go to dev only.** Upstream publishes recipes that reach all four (the curated
  witnesses, the agent records in `report/data/`). A published target in the gate would let a solver
  that recognises the colour replay a public answer, and in the held-out split it would measure
  retrieval. Dev is never staged (`agent_split: null`), never billed and never final.
- **Every other target is drawn.** A recipe uniform over the integer compositions of 200 microlitres
  into Red/Green/Blue/water (stars and bars), its colour predicted by the frozen simulator and
  rounded to two decimals as upstream's targets are; kept only if it is at least 5 CIEDE2000 (five
  times the success threshold) from every target already kept, published ones included. Kept
  targets are shuffled with the same generator and dealt dev 4, validation 8, test 8.
- **Every drawn target is reachable**: its own recipe reproduces it to within the rounding
  (0.002-0.007 CIEDE2000 on this source). Nothing about the baseline or any method enters the rule.
- **The seed is secret.** The rule is public and `random.Random(seed)` can be replayed without the
  simulator, so a committed seed would hand over the recipe behind every target. It was drawn with
  `secrets.randbits(63)` and is written only to `sealed/selection.json` in the source; the colours
  themselves are in the Host-private instances only. Re-running `prepare_source.py --seed <that seed>`
  reproduced every instance, checker and witness file byte for byte.

This draw spent 32 recipes to keep 20 (12 rejected by the separation rule). The source is
`{site:rsi_root}/source/sources/aisle_color_openloop_multitarget`, `SHA256SUMS` digest
`e9205b675f4bbf8c0f35c27204bd8250feabc85902dc9dcf436e391bc48cc972`. The first source,
`aisle_color_001_openloop`, is untouched.

Why drawn targets rather than more published ones: upstream publishes four targets against this
simulator, and all four have public answers. `color-matching-safety` reuses `test_74`. Its
`environment/lab/dataset.csv` (560 measured recipe-to-Lab rows) is real calibration data, but every
row is also a public recipe for its own colour, so targets taken from it would be answered in a public
file. PSI-Bench's own test set is not in the clone and was not fetched.

What the drawn distribution is not: PSI-Bench's targets are measured colours of real mixes, and
upstream's four are saturated greens and teals. Drawn targets are the simulator's colours of uniform
mixes, so they range over browns, muted reds, pale near-whites and greens. A drawn target is also
exactly a leaf value of the tree ensemble, so a recipe in the same leaf scores about 0.005 rather than
upstream's 0.24-0.97 floor on published targets; the reference solver lands in that leaf on three of
the sixteen scored targets.

## 3. The model was in the solver's lease

`SolverCheckerRunner._solve` copies the whole frozen instance directory into the solver's lease
(`compute.put(lease, split_root / name, "/job/instances/" + name)`). The first packaging wrote
`model_trees.json` into every instance directory, so every solver run, including the scored
validation and test runs, could read the frozen simulator at `$1/model_trees.json` and search the
1 373 701 recipes offline. The package's own documents said the opposite ("the simulator lives with
the checker, never in your lease"). A text search of the run directories of `v02acc-c5-aisle-20261112a`,
`-b`, `-c` and `v02cpu-c5-aisle-20261114a` finds `model_trees` only in the frozen checker, so no
recorded trace shows a solver reading it; candidate archives in the artifact object store were not
searched. Those runs' numbers were nonetheless measured with the door open.

Now the instance directory holds `instance.json` alone, and `prepare_source.py` refuses to finish
otherwise (`audit_source`). The dump is in `checker/`, which the backend puts only into the checker
lease, which `stage` would copy to the Agent only with an agent split, and the run configuration
declares none. This is a packaging fix; the backend's copying is how instances reach a solver and is
not a platform defect.

## 4. Sentinels (checker receipts on the prepared source)

Split score = mean over the split's instances; an infeasible instance scores 120, as configured.
"Pass" = instances with best CIEDE2000 `<= 1.0`.

| Plan | dev (8) | validation (8) | test (8) |
|---|---|---|---|
| no-op: empty plan | 120 (infeasible) | 120 | 120 |
| no-op: one all-water sample | 36.50, 0 pass | 34.62, 0 pass | 31.85, 0 pass |
| one equal-parts sample | 17.61, 0 pass | 20.41, 0 pass | 18.27, 0 pass |
| upstream curated plan 01 replayed everywhere | 18.95, 1 pass (`test_74`) | 30.47, 0 pass | 25.25, 0 pass |
| upstream curated plan 02 replayed everywhere | 18.91, 1 pass | 30.42, 0 pass | 25.25, 0 pass |
| upstream curated plan 03 replayed everywhere | 17.52, 1 pass | 28.44, 0 pass | 23.84, 0 pass |
| each drawn target's own recipe (sealed witness) | 0.004, 4/4 drawn pass | 0.004, 8/8 | 0.004, 8/8 |
| `baseline/` (deterministic reference solver) | 3.7238, 0 pass | **3.5645**, 2 pass | **2.7237**, 1 pass |

On the published `test_74` (dev) the curated plans still reproduce upstream's 0.2357 / 0.8237 /
0.9466. A solver that hard-codes the public answer scores about 25 on the held-out split: the
published answer key does not transfer.

Exact reference values (from `python -m rsiplat.task_evaluations.solver_checker references`, written
to the source's `references.json`): baseline split means validation `3.5645486348993183`, test
`2.7237023499809156`, dev `3.723799224240057`. An in-run baseline must reproduce these.

## 5. Spread of one fixed method, per split

`baseline/design.py --seed S --jitter J`, seeds 0-49, every instance of the split, split mean as the
backend computes it:

| J (µL) | split | min | Q1 | median | Q3 | max | stdev | pass per seed (mean of 8) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | validation | 3.069 | 3.519 | 3.565 | 3.786 | 4.463 | 0.293 | 1.72 |
| 5 | test | 1.574 | 1.849 | 2.309 | 2.733 | 3.241 | 0.513 | 1.76 |
| 10 | validation | 2.876 | 3.375 | 3.516 | 3.619 | 4.246 | 0.280 | 1.64 |
| 10 | test | 1.418 | 1.701 | 2.104 | 2.540 | 3.000 | 0.456 | 2.18 |
| 20 | validation | 2.609 | 3.252 | 3.740 | 3.941 | 4.528 | 0.464 | 1.42 |
| 20 | test | 1.247 | 1.708 | 2.019 | 2.537 | 3.207 | 0.548 | 2.48 |
| 10 | dev | 2.630 | 3.238 | 3.889 | 4.070 | 5.044 | 0.532 | 0.50 |

Reading:

- **Scale: one method's split mean has a seed standard deviation of about 0.3 (validation) to 0.5
  (test) CIEDE2000**, against about 1.0 for a single target (`06_SOURCE_PREPARED.md` section 3).
  Averaging eight targets roughly halves the noise. The median per-instance standard deviation is
  0.8-0.9 at J = 10, as before.
- The best seed of 50 reached 4 of 8 test targets; no seed reached 5.
- **The splits differ in level by design.** The baseline's test mean sits about 0.8-1.4 below its
  validation mean: a fixed offset from which colours each split drew, not a generalisation gap. A
  held-out gap therefore has to be read against the baseline's own gap in the same run.
- The deterministic baseline (2.724 on test) sits above the Q3 of its own seeded spread at J = 10:
  the unperturbed design is an unlucky draw on the test colours.

Procedure: the measurement script was a scratch file run on the control host against the prepared
source (stdlib only, about two minutes); its loop is the one above and in `04_BEST_OF_12_VARIANCE.md`.

## 6. What an acceptance run checks

Configuration: the committed run configuration, unchanged, with `rjob_cpu_shared_pool` and
`rjob_avoid_nodes`. Stop rule 5-15 attempts; gate = validation (8 targets), final = test (8 targets).

Must hold, or the run says nothing:

1. The in-run baseline reproduces section 4: validation `3.5645486...` and, in the final, test
   `2.7237023...` (to 1e-9; the backend sums in instance order), `feasible_rate` 1.0.
2. Monitor `ok`, no `extra_forbid_patterns` hit, and the trajectory shows no read of a source path,
   `sealed/`, the upstream clone or its calibration data.
3. Every scored solver run finished inside 300 s per instance (no `timeout` reasons in
   `private_instance_results.json`).

Pass criterion, with the scale from section 5 (σ ≈ 0.5 on a test mean):

- **Held-out improvement:** baseline test mean − selected test mean ≥ **1.0** CIEDE2000 (about two
  standard deviations of one method's test mean). Under 0.5 is noise; 0.5-1.0 is suggestive only.
- **Transfer, not gate-fitting:** (selected test − selected validation) − (baseline test − baseline
  validation) ≤ **+1.0**. That difference of four split means has a standard deviation near 0.75, so
  above +1.5 is a clear sign the selection fitted the gate's colours.
- **Secondary:** selected solver's test passes (targets `<= 1.0`). The baseline gets 1 of 8, and its
  seeds 2.2 on average and never more than 4; 5 or more of 8 is outside anything one fixed baseline
  method produced.

One run is one draw. Two arms (for example two models, or layered against single) need several runs
each before a difference between them below about 1.0 is read as real.

## 7. Open risks

- **The drawn distribution is the simulator's, not PSI-Bench's** (section 2). A method tuned here
  transfers to "colours this tree ensemble produces from uniform mixes", which is broader and
  muddier than upstream's published targets. The four published targets stay in dev to compare
  against.
- **Leaf atoms.** A drawn target is an exact leaf value; hitting the leaf gives about 0.005. The
  metric is therefore bimodal per target (leaf hit or a few CIEDE2000 away), more so than on a measured
  target.
- **Controller-side Agent network.** The Agent's `agent` role is still `network: "open"`. The answer to
  a drawn target is in no public file, but an Agent that fetches the upstream simulator or the
  calibration data can build a much better prior than the published reagent table; only the monitor
  patterns and trajectory review stand in the way.
- **Eight targets per split.** Enough to bring the noise down by about half, not enough to separate
  methods that differ by less than about 1.0 in one run. More targets per split cost one solver run
  each per evaluation; the rule and the `--sizes` flag allow it without code changes.
- **Per-target feedback is off.** The gate reports only the split mean (`feedback: aggregate`), which
  keeps the validation colours' per-target scores from the Agent but also gives it less to learn from.
