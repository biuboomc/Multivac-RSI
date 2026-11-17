# AISLE color_001, open loop

The first task from **AISLE (AI Scientists' Last Exam)**,
<https://github.com/MasterAI-EAM/ai-scientists-last-exam> (Apache-2.0), packaged for this platform.

Upstream `tasks/chemistry/color_001` v3.0.0 asks an agent to match one CIELAB target colour by mixing
`Red`, `Green`, `Blue` and `water` into 200 microlitre samples, at most twelve of them, where each
sample's colour is predicted by a frozen PSI-Bench LightGBM model. Upstream scores the **lowest
CIEDE2000** over the accepted samples, gated at `<= 1.0`, with a 20% weight on how early the threshold
was first reached.

## What this package is, and what it is not

| | Upstream color_001 | This package |
|---|---|---|
| Candidate | an agent-model pair driven by Harbor | a solver program |
| Loop | closed: propose one recipe, read its colour difference, choose the next | **open: all twelve recipes are written before any is measured** |
| Simulator | a budgeted HTTP service in a sibling container, reachable from the agent | a frozen tree dump held by the checker, never in the solver's lease |
| Budget enforcement | the service counts proposals; network isolation keeps the agent off the weights | the checker holds the only copy, so twelve is structural |
| Targets | one (`test_74`) | many: dev, validation and test hold **disjoint** target colours (see below) |
| Primary score | AISLE's gated 80/20 reward in [0, 1], higher better | `mean_best_delta_e_2000`: per target the lowest CIEDE2000, averaged over the split, **minimize**; AISLE's reward computed per target alongside |
| Splits | none declared | dev 8 / validation 8 / test 8 instances, one target each |

The open loop is a real deviation, not a simplification: it removes the sequential-decision content
that AISLE is about. `development_records/03_PLATFORM_FIT.md` records why the shipped evaluation
plugins force it and what a platform change would have to provide to restore the closed loop.

## Session environment and time budget

`task_spec.json` declares both under `extra`. Upstream's agent image installs no
pip packages for this task and its reference is standard library only, so the session stays
on `{site:agent_runner_image}` and nothing is built. A session's deadline is 3600 s against
upstream's 900 s, unchanged here. The runner still lacks the apt tools upstream bakes in
(`git`, `curl`, `tmux`, `ripgrep`, `procps`, nodejs/npm), which is open for all four
packages.

`docs/AISLE_UPSTREAM_FIDELITY.md` is the honest list: what is faithful, what deviates,
and why.

## Files

| Path | What it is |
|---|---|
| `manifest.json`, `task_spec.json`, `evaluation.json`, `targets.json`, `monitor_rules.json` | the package contract |
| `opening_brief.md`, `agent_protocol.md` | what the Agent reads |
| `prepare_source.py` | builds the solver-checker source from a clone of AISLE: converts the frozen joblib bundle to a plain JSON tree dump (or reuses a verified one), self-tests it, draws the target colours and deals them to disjoint splits |
| `checker/score.py` | the fixed checker: validates a plan, measures it with the frozen dump that sits beside it, reports the instance's best CIEDE2000. Standard library only |
| `baseline/run.sh`, `baseline/design.py` | the `baseline-solver` reference: a linear-mixing prior plus a spread hedge |
| `fixtures/ciede2000_reference_pairs.json` | 84 published Lab-to-CIEDE2000 pairs, **with every recipe removed**, pinning the colour-difference formula against upstream's colour-science output |
| `development_records/` | how each fact here was established, and what was not |

Run configuration: `examples/run_configs/aisle_color_001_openloop_configured.json`.
Tests: `tests/test_aisle_color_001_openloop.py`.

## Scoring direction

`mean_best_delta_e_2000` is a mean of colour differences. **Lower is better.** `evaluation.json` declares
`"direction": "minimize"` and the run configuration declares `metric.objective = "minimize"` with
`metric.score = "objective"`, so the absolute colour difference is the score and nothing is normalised
against a record. Nothing in this package infers the direction from anything.

## The splits hold disjoint target colours

The first version of this package wrote AISLE `color_001`'s one target into all three splits, so the
held-out number only re-measured the selected plan (two runs a day apart were bit-identical, 2.717 to
0.2357). Since 2026-11-14 the source holds 24 instances, one target colour each:

| Split | Instances | Targets |
|---|---:|---|
| `dev` (never staged, never billed, never final) | 8 | upstream's four published targets (`test_74`, `test_156`, `test_215`, `test_235`) plus four drawn ones |
| `validation` (the billed gate) | 8 | drawn |
| `test` (held out, scored once at selection) | 8 | drawn |

A drawn target is the frozen simulator's colour for a recipe uniform over all valid recipes, rounded to
two decimals, kept only if it is at least 5 CIEDE2000 from every target already kept. Every drawn
target is reachable by construction. Upstream's published targets have published winning recipes, so
they never reach the gate or the held-out split. The draw seed is secret (a seeded generator can be
replayed without the simulator), and the drawn colours and their recipes live only in the Host-private
source. `development_records/07_MULTITARGET.md` has the rule, the sentinels and the measured spread.

## Read any number here as an extremum, not an average

The budget is a hard twelve and the reported score is the **best** of up to twelve measurements. The
distribution of a minimum of twelve draws is much wider than the distribution of their mean: most of
the probability mass of a mean concentrates as the sample grows, while a minimum keeps chasing the
lower tail, so its spread is dominated by how heavy that tail is rather than by how good the method is
on average. Two designs with the same placement quality can therefore report best-of-twelve values
that differ by more than the gap any real improvement would produce.

Upstream's own validation record is the measurement of this: seven clean runs of color_001 across
three frontier model and harness combinations, every one of them a success, reported best values of
0.997 once and 0.236 six times, with rewards from 0.8833 to 0.9667. That is a factor of four in the
primary metric among runs that all passed. The same number, 0.236, recurs because the simulator is a
tree ensemble whose leaves are flat: several distinct recipes fall in the same leaf and return the
identical Lab triple, so the metric is not continuous near its optimum either.

**So the first measurement anyone makes on this task is the repeat spread of best-of-twelve under one
fixed method, before any two methods are compared.** This packaging makes that slightly subtle: the
checker is deterministic and a deterministic solver reports the same number every time, which looks
like zero variance and is not -- it is one draw from the method's distribution, reported without an
error bar. The spread has to be induced deliberately, by seeding the solver and running it across
seeds. `development_records/04_BEST_OF_12_VARIANCE.md` gives the procedure and the sample sizes.

## Provenance and licence

Upstream is Apache-2.0, pinned at commit `ff377f3b92966383d262c957740f797bec5a6add` --
`task_spec.json` recorded only `task_version` 3.0.0 until 2026-11-17, which is a weaker pin
than a revision; that version is upstream's own, read at that revision. The simulator asset is
`sha256:a52a7bb3c6af4f1807a285ef891ff7aff8021f1dd4df56af35fe9fc16ce24819`, which is the digest
upstream's own `input.json` declares and the digest of the file committed in the upstream repository --
it ships in the repository and is not downloaded at run time. `checker/score.py`'s CIEDE2000 is adapted
from upstream's `tasks/chemistry/color_001/tests/score.py` with attribution in the module docstring.

**No recipe-to-colour row is committed here, deliberately.** That map is the answer key: upstream
publishes about a hundred of those rows in `report/data/` and `solution/curated_0*.jsonl`, including
recipes that reach CIEDE2000 0.236 on this target. `prepare_source.py` reads them out of the clone to
check its own conversion and writes none of them anywhere, and the committed fixture is the same
records with every recipe stripped, which still pins the colour-difference formula and discloses
nothing. An earlier draft of this package committed the full rows; that would have put the answer key
in the repository the Agent's runtime is installed from.

## Harness self-improvement (`aisle_color_001_self_harness.json`)

The same task runs as a harness self-improvement: the candidate is an Agent
harness, each instance is answered by one DSH session under it on the run's own
Driver (`agent_session_brief.md` plus the instance's `instance.json`), and the
checker here scores the session's JSON plan through the `checked-plan-harness`
evaluation. The Agent reads `agent_protocol_harness.md`. That run uses the
source with a `practice` split (`prepare_source.py --add-practice`): gate
feedback is per instance on practice, the final comparison is on validation and
test is reported beside it. Promotion needs the mean best distance to fall by at least 1.0.
