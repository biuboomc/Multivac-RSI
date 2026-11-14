# Source prepared, conversion verified, spread measured (2026-11-12)

> **2026-11-14:** this record describes the first, single-target source. Its spread numbers are for
> one target; the multi-target source, its sentinels and its per-split spread are in
> `07_MULTITARGET.md`, which also records that this source put the model in the solver's lease.

This record closes items 1, 2 and 4 of `05_UNVERIFIED.md` and the measurement half of item 3.
Preparation was run with the user's approval to execute upstream's pickle load. No recipe from
upstream's answer-key files is quoted here.

## 1. Exact preparation

Upstream clone, checked out at the commit `01_UPSTREAM_RESEARCH.md` read (upstream `main` had moved
on to `c8ec58d8` by then; the pinned commit was used, not the tip):

    git clone https://github.com/MasterAI-EAM/ai-scientists-last-exam <upstream>/aisle
    git -C <upstream>/aisle checkout ff377f3b92966383d262c957740f797bec5a6add
    sha256sum <upstream>/aisle/tasks/chemistry/color_001/environment/assets/lightgbm_lab_model.joblib
    # a52a7bb3c6af4f1807a285ef891ff7aff8021f1dd4df56af35fe9fc16ce24819 = input.json's sim.asset_sha256

Loader environment: a private Python 3.12 venv holding upstream's simulator pins exactly
(`numpy==2.5.4 lightgbm==4.7.0 scikit-learn==1.9.1 joblib==1.6.0`; colour-science is not needed).

    <venv>/bin/python -I examples/task_packages/aisle_color_001_openloop/prepare_source.py \
        --repo <upstream>/aisle --out {site:rsi_root}/source/sources/aisle_color_001_openloop
    PYTHONPATH=src python3 -m rsiplat.task_evaluations.solver_checker references \
        --config examples/run_configs/aisle_color_001_openloop_configured.json \
        --source {site:rsi_root}/source/sources/aisle_color_001_openloop \
        --solver examples/task_packages/aisle_color_001_openloop/baseline --work <empty dir> > references.json
    PYTHONPATH=src python3 -m rsiplat.task_evaluations.solver_checker finalize \
        {site:rsi_root}/source/sources/aisle_color_001_openloop --references references.json

Results:

| Item | Value |
|---|---|
| asset sha256 | `a52a7bb3...24819` (matches upstream's declaration) |
| JSON tree dump sha256 | `cb858ea29868b20f4a287925cefbb1ac907adf9d8a91ef588776d3a6d37ad742` |
| published recipe-to-Lab observations reproduced | **102 of 102 to 1e-9** |
| published CIEDE2000 values reproduced | 84 of 84 to 1e-6 |
| references (baseline-solver, all three ids) | 2.717418033564351 |
| `SHA256SUMS` digest (now pinned in the run config) | `105275a60165b9953356d706d184e439bac67bf03b61788a4c230e0bff44c66d` |

So the stdlib tree walk in `checker/score.py` is now **observed** to agree with the real LightGBM
bundle on every observation upstream publishes, not only asserted from the dump schema.

## 2. Pass / fail receipts on the prepared `dev` instance

All through the packaged checker (`checker/score.py <instance> <plan>`):

| Plan | feasible | best ΔE00 | success (≤1.0) | upstream reward |
|---|---|---:|---|---:|
| upstream `solution/curated_01.jsonl` replayed (2 recipes) | yes | 0.23573 | **yes** | 0.98333 |
| upstream `curated_02.jsonl` | yes | 0.82368 | **yes** | 0.98333 |
| upstream `curated_03.jsonl` | yes | 0.94657 | **yes** | 0.98333 |
| no-op: empty plan | **no** (`no_accepted_experiment`) | -- | -- | -- |
| no-op: one all-water sample | yes | 42.471 | **no** | 0.0 |
| `baseline/` (deterministic reference solver) | yes | 2.71742 | **no** | 0.0 |

The three curated replays reproduce upstream's own `solution/check.json` (best 0.2357 / 0.8237 /
0.9466, reward 0.98333 each). An empty plan is infeasible and is scored `infeasible_score` (120) by
the run configuration. **The reference solver does not pass the threshold**: an open-loop
linear-mixing plan leaves real headroom on this target (item 12 of `05_UNVERIFIED.md`: the task is
not saturated by the baseline).

## 3. Repeat spread of best-of-twelve (the scale for every later comparison)

`baseline/design.py` now takes `--seed S --jitter J`: each of the twelve chosen recipes is perturbed
by `J` single-microlitre moves between random components (total kept at 200). Without `--seed` the
output is byte-identical to before. 50 seeds per jitter, `dev` instance:

| jitter J (µL) | min | Q1 | median | Q3 | max | stdev | distinct values | pass rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 2.218 | 2.717 | 3.829 | 4.680 | 5.151 | 0.975 | 6 | 0/50 |
| 10 | 2.218 | 3.000 | 4.053 | 5.151 | 5.476 | 1.012 | 13 | 0/50 |
| 20 | 2.218 | 3.094 | 4.053 | 5.151 | 5.528 | 0.992 | 15 | 0/50 |

Reading:

- **Scale: one fixed method's best-of-twelve has a standard deviation of about 1.0 ΔE00 and an IQR of
  about 2 ΔE00** under perturbations of 5-20 µL. A difference between two single runs smaller than
  ~2 ΔE00 is not evidence of a method difference.
- The deterministic baseline's 2.717 sits at the method's lower quartile: the unperturbed design is
  luckier than the typical draw around it.
- The values are atoms (6-15 distinct among 50), as the tree surface predicts.
- No seed reaches 1.0, so the threshold-crossing rate of this method is 0/150 (95% upper bound
  about 2%). A candidate that crosses 1.0 is therefore a real change, not seed luck around the
  baseline -- that, not the raw ΔE00 difference, is the comparison with power.

## 4. What is still not established

- The checker run inside the evaluator image (`{site:agent_runner_image}`) rather than on the
  control host: established only by a real run (see the run record that follows this commit).
- Items 5, 8, 9, 10 and 11 of `05_UNVERIFIED.md` are unchanged; item 8 (public answer, open-network
  controller-side Agent) still holds and trajectory review is still the only check.

## 5. Real runs (both from snapshot `ed342126`, deepseek-v4.1-flash on dsh, CPU only)

Launched with `scripts/launch_example.py ... aisle_color_001_openloop_configured <run id> --patch
rjob_cpu_shared_pool` plus a scratch fragment capping `budget.wall_s` at 14400. Stop rule: 5-15
attempts. Scores are `best_delta_e_2000`, lower is better; scale from section 3 (stdev ~1.0, IQR ~2).

| Run | monitor `ok` | in-run reference (validation) | attempts | best in-run | held-out (test) selected vs baseline |
|---|---|---:|---:|---:|---|
| `v02acc-c5-aisle-20261112a` | **true** (`stop=selected`) | 2.71742 | 15 | 2.0919 (att 13-15) | **2.0919 vs 2.7174**, both above 1.0 |
| `v02acc-c5-aisle-20261112b` | **false** (`task_finalization_failed`) | 2.71742 | 14 | **0.2357** (att 14, passes 1.0) | not measured: the baseline's final evaluation hit `rjob timed out` (infrastructure, retryable) while the control host sat at load ~130 |

- The in-image checker reproduced the prepared reference 2.717418033564351 exactly in both runs.
- Run a's held-out gain (0.63 ΔE00) is inside one method's repeat spread (stdev ~1.0): not evidence.
- Run b's 0.2357 is upstream's best leaf. Its native trace (551 records) contains no upstream URL,
  file name, `curl`/`wget`/`git clone` or web tool use; the Agent reached it with a "water 25-35
  lattice" plan after reading attempt scores 1.39 and 1.03, i.e. by closing the loop across
  attempts. This is the first evidence that the open-loop task has reachable, graded headroom below
  the threshold, and also shows two runs of one configuration landing 1.9 ΔE00 apart.
