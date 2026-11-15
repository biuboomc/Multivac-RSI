# What is not established

> **2026-11-12:** items 1, 2 and 4 are closed and item 3 is measured; see `06_SOURCE_PREPARED.md`.
> The list below is kept as written when the package was committed.
> **2026-11-14:** item 8's "fix is a target that is not published" is done for the gate and the
> held-out split; see `07_MULTITARGET.md`.

Everything here is a gap in this package as committed, named so that nobody has to find it by being
surprised. Nothing in this list is "probably fine".

## Not run at all

1. **`prepare_source.py` has never been executed.** No source tree exists, so there are no
   `instances/`, no `splits.json`, no `references.json` and no `SHA256SUMS`. The run configuration
   names `{site:rsi_root}/source/sources/aisle_color_001_openloop` and pins `SHA256SUMS` by a
   placeholder digest of 64 zeros, which the plugin will reject until the source is prepared and the
   real digest is written in. Preparing it needs `joblib`, `scikit-learn` and `lightgbm` importable
   and a clone of the upstream repository; the brief for this work forbade running upstream code, and
   `joblib.load` on the bundle unpickles it, so this step was deliberately left undone.
2. **The LightGBM tree walk in `checker/score.py` has never been run against the real model.** The
   dump schema it parses -- `tree_info[].tree_structure` with `split_feature`, `threshold`,
   `decision_type`, `left_child`, `right_child`, `leaf_value`, and `num_class` /
   `num_tree_per_iteration` / `average_output` / `objective` at the top -- is LightGBM's documented
   `Booster.dump_model()` output and the traversal rule (`value <= threshold` goes left; a regression
   booster's prediction is the sum of its trees' leaf values, shrinkage already folded into them) is
   the standard one. **It is asserted from the schema, not observed.** The code refuses rather than
   guesses where it could be wrong: a `decision_type` other than `"<="`, any `num_cat != 0`,
   `average_output`, a multiclass dump or a non-`regression` objective all raise. And
   `prepare_source.py` reproduces every published recipe-to-Lab observation to 1e-9 before writing
   anything, so a wrong parse fails loudly at preparation time rather than producing plausible wrong
   scores. But until that runs, treat the tree walk as unverified.
3. **No run was launched**, by instruction. So: no measured baseline value, no reference objective,
   no evidence that `best_delta_e_2000` has usable headroom on this target under an open-loop twelve
   point design, and no repeat spread (`04_BEST_OF_12_VARIANCE.md`). The reference solver's plan was
   smoke-run locally and produces twelve valid recipes whose linear-mixing prior predicts CIEDE2000
   between 1.20 and 5.48, but what the **frozen model** returns for those twelve recipes is unknown.
   It could be that none of them is under 1.0, or that one happens to land in the 0.236 leaf. Both
   would change how this task should be read, and neither is known.
4. **The `references` and `finalize` steps have not run.** `metric.score = "objective"` means
   reference values are not used in scoring, but `SolverCheckerEvaluation.prepare` still requires
   `references.json` to cover every Host split instance with a number, so the source is incomplete
   until they do.

## Established by reading, not by running

5. **Harbor's harness interface.** `01_UPSTREAM_RESEARCH.md` section 6 describes three routes for
   making our platform the agent. The `oracle` and OpenAI-compatible-endpoint routes are documented in
   the AISLE repository and are solid. The "registered Harbor agent" route is inferred from how our
   own `HarborWeightsEvaluation` passes `agent: {"name" | "import_path", "model_name", "kwargs"}`
   through and from `wetlab/TIMEOUTS.md` naming `harbor/agents/terminus_2/terminus_2.py`. **Harbor
   0.25.0's source was not read**: it is not vendored in the clone and not installed on the control
   host. The exact base class, required methods and return type of a Harbor agent are therefore not
   established.
6. **Whether the agent-runner image can run the checker.** `checker/score.py` and
   `baseline/design.py` import only `argparse`, `hashlib`, `importlib`, `json`, `math`, `os`, `shutil`
   and `sys`, so `python3` is the whole requirement, and the run configuration uses
   `{site:agent_runner_image}` rather than building a solver image. That the image has `python3` is
   near-certain (it runs the platform runtime) but was not probed.
7. **`fixtures/ciede2000_reference_pairs.json` was checked; the recipes behind it were not
   committed.** The 84 committed pairs reproduce to 1.42e-14 (`01_UPSTREAM_RESEARCH.md` section 7).
   That is a verified fact. It verifies the colour-difference formula only, not the simulator.

## Known weaknesses that are not gaps in the work but in the task

8. **The answer is public and a network-reachable Agent can look it up.** This is upstream's own
   stated worry and it applies more sharply here. The target `test_74`, the frozen simulator asset and
   recipes reaching CIEDE2000 0.236 on it are all in a public Apache-2.0 repository --
   `solution/curated_0*.jsonl` literally contains `{a recipe this file deliberately does not quote}`
   with its measured Lab and 0.236. The Agent's own `worker` lease is `network: "none"` and its
   command denylist blocks `curl`, `wget` and `git clone`, and `monitor_rules.json` names the upstream
   paths, the asset filename and the repository owner as forbidden patterns. **None of that is
   enforcement.** The controller-side `agent` role is `network: "open"` like every other landed CPU
   solver task, so a run whose Agent reaches the web can retrieve the answer, and monitor patterns plus
   trajectory review are the only check. No clean measurement of experiment-design ability is possible
   on a published target. The fix is a target that is not published, which is option 2 of
   `02_SPLITS.md`.
9. **This package committed the answer key in an earlier draft.** `fixtures/aisle_observations.json`
   held 102 recipe-to-Lab rows, including the 0.236 recipes. It was removed before commit and
   `prepare_source.py` now reads those rows out of the clone and writes them nowhere. Recorded because
   the mistake is easy to repeat: a conversion check wants exactly the data that is the answer key, and
   the version with recipes stripped is as good a check of the formula and no good at all as a hint.
10. **Open loop is not AISLE.** Stated fully in `03_PLATFORM_FIT.md`. A number from this task is not
    comparable with a `color_001` leaderboard or report number, and no result from it should be
    described as an AISLE `color_001` result.
11. **Upstream calls this task a development sample.** `task.toml` has
    `difficulty = "development-sample"` and `scientific_acceptance = "pending"`, and `input.json` has
    `status = "development_sample"` and `sim.scientific_validation = "pending"`. Upstream does not
    claim the simulator is scientifically validated against wet-lab measurement, and its own report
    says so: "Simulation is not a physical experiment: LightGBM produces piecewise-constant steps.
    Real wet-lab responses are continuous and noisy; transfer of these findings requires separate
    validation."
12. **Headroom is unmeasured and may be thin even in the open loop.** Upstream's seven closed-loop
    validation runs all succeeded within 3-9 samples and six of seven hit the same value, which on the
    closed-loop task means a near-ceiling. Whether the open-loop version has graded headroom is
    exactly the question item 3 cannot answer. If it turns out that a linear-mixing prior plus eleven
    spread points reliably hits the 0.236 leaf, this task is saturated in the same way
    `rsiplat-layer-framing` records for p006 and p008 and cannot measure a method difference either.
    That has to be measured before the task is used for anything.

## Things in the briefing for this work that the repository contradicted

13. "Harnesses are `terminus-2` and OpenClaw." Harbor 0.25.0 registers 46 agents, 44 of them model
    harnesses, per `wetlab/TIMEOUTS.md`. `terminus-2` and `openclaw` are the two AISLE has adapted for
    its blocking wet-lab mode. `color_001`'s own validation runs used `codex` and `claude-code`, and
    its `Dockerfile` bakes in `nodejs npm ripgrep procps` specifically for those two.
14. "The repo front page only names `tasks/chemistry/` and the `color_001` example." The README also
    links a `wetlab/` framework with its own task, and the task tree holds four chemistry tasks.
15. The frozen LightGBM model was flagged as "the single most important question: if it is downloaded,
    the predicted colour is not reproducible". It is not downloaded. It ships as a tracked 505716-byte
    Git blob whose sha256 upstream declares in `input.json`, `tests/input.json` and
    `solution/check.json`. The same is true of `pka-estimation`'s 45 UV-vis spectra. The reproducibility
    problem that remains is a different one: loading the bundle needs five pinned PyPI packages, which
    is why this package converts it.
