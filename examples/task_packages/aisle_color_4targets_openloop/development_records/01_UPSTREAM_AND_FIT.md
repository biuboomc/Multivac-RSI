# What upstream says, and how this package fits it (2026-11-15)

Clone: `https://github.com/MasterAI-EAM/ai-scientists-last-exam`, commit
`ff377f3b92966383d262c957740f797bec5a6add`; `git diff --stat ff377f3b c8ec58d8 -- tasks/chemistry` (the
tip on 2026-11-15) is empty. Read as data with `python3 -I` from outside the clone; nothing executed.

## 1. The task, in the parts that bind

`tasks/chemistry/color_4targets/` (task version 1.0.0):

- `input.json` (byte-equal to `tests/input.json` and `environment/input.json`, checked): four targets
  `test_74`, `test_156`, `test_215`, `test_235`, each `success_threshold = 1.0`; `budget =
  {max_attempts: 20, total_volume_ul: 200}`; the same reagent table as `color_001` (no water row); the
  same simulator digest `a52a7bb3...24819` as `color_001`.
- `environment/server.py`: one **plate** per experiment, `recipes` a list of exactly four recipes, well
  `i` fixed to target `i`; a recipe names exactly the four components, `type(v) is int`, `0 <= v <= 200`,
  sum 200; reasoning a string of at most 4000 characters, no other payload key. **Every plate, accepted or
  rejected, consumes one unit of budget**; a plate with any invalid recipe is rejected whole and measures
  nothing; after the budget the service answers 409.
- `tests/score.py` + `tests/rubric.json`: per target, the unrounded minimum CIEDE2000 over that target's
  well across accepted plates; `A = 1` iff `<= 1.0`; `F = (B + 1 - t) / B` with `B = 20` and `t` the
  1-based accepted-plate index of first success; target reward `(80 A + 20 F) / 100` if `A`, else 0;
  reward = mean over the four targets. The verifier recomputes every CIEDE2000 with its own stdlib copy.
- `solution/reference_plates.json`: two plates; `solution/solution_explanation.md` states "oracle
  0.9975" and records nine frontier runs, all 4/4 (0.89-0.98), and a GP-BO baseline (0.958 with a
  base-colour prior, 0.144 without).
- `report/data/agent_*.json`: three complete color_4targets agent runs (deepseek-v4.1-flash, hy4,
  kimi-k3), each with every submitted plate, every well's Lab and the verifier's diagnostics.

## 2. What was checked before anything was written

The simulator is the colour package's tree dump (`aisle_color_001_openloop`, dump
`cb858ea2...ad742`), reused with `--trees`: the two tasks ship byte-identical bundles, so no pickle was
loaded. Checked by `prepare_source.py`:

| Check | Result |
|---|---|
| published recipe-to-Lab observations (agent records, single-target record, curated witnesses) | **102 / 102 to 1e-9** |
| the three published agent runs replayed plate by plate through the packaged grading | **all three reproduce their recorded diagnostics**: reward 0.955 / 0.89 / 0.955, 4/4 solved, accepted/rejected plates, per-target best CIEDE2000 (1e-6) and first-success plate |
| upstream's reference plates | reward **0.9975**, as stated |

The plate-level grading (rejection of a whole plate, accepted-plate index for `t`, mean of gated target
rewards) is therefore observed to equal upstream's verifier on every published run, not only read.

## 3. Platform fit: open loop

As for `color_001`: the solver-checker plugin runs a solver once per instance, so the solver writes all
its plates first and the checker plays the service on them and grades the result as `tests/score.py`
does. A plan of more than twenty plates is refused whole (the colour package's choice: truncating would
pay a plan for padding; upstream's service would have refused those plates with 409).

`objective` is the mean over the four targets of each target's best CIEDE2000 (lower is better).
Upstream's gated reward is reported as `upstream_reward` with `targets_solved` and per-target detail,
not optimised: it is 0 for every target above the threshold and gives an improvement loop no gradient.

## 4. Known gameable surface

The four published targets have public winning recipes, so their layout is in dev only. The simulator
and the agent records are public; an Agent with web access could fetch them. Monitor patterns name the
upstream task path, `model_trees.json`, the bundle, `reference_plates.json`, the curated files and the
agent records; trajectory review is the only check, as in the colour package.
