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
| Primary score | AISLE's gated 80/20 reward in [0, 1], higher better | `best_delta_e_2000`, **minimize**; AISLE's reward reported alongside |
| Splits | none declared | three ids over **one** target (see below) |

The open loop is a real deviation, not a simplification: it removes the sequential-decision content
that AISLE is about. `development_records/03_PLATFORM_FIT.md` records why the shipped evaluation
plugins force it and what a platform change would have to provide to restore the closed loop.

## Files

| Path | What it is |
|---|---|
| `manifest.json`, `task_spec.json`, `evaluation.json`, `targets.json`, `monitor_rules.json` | the package contract |
| `opening_brief.md`, `agent_protocol.md` | what the Agent reads |
| `prepare_source.py` | builds the solver-checker source from a clone of AISLE; converts the frozen joblib bundle to a plain JSON tree dump and self-tests the conversion |
| `checker/score.py` | the fixed checker: validates a plan, measures it with the frozen dump, reports `best_delta_e_2000`. Standard library only |
| `baseline/run.sh`, `baseline/design.py` | the `baseline-solver` reference: a linear-mixing prior plus a spread hedge |
| `fixtures/ciede2000_reference_pairs.json` | 84 published Lab-to-CIEDE2000 pairs, **with every recipe removed**, pinning the colour-difference formula against upstream's colour-science output |
| `development_records/` | how each fact here was established, and what was not |

Run configuration: `examples/run_configs/aisle_color_001_openloop_configured.json`.
Tests: `tests/test_aisle_color_001_openloop.py`.

## Scoring direction

`best_delta_e_2000` is a colour difference. **Lower is better.** `evaluation.json` declares
`"direction": "minimize"` and the run configuration declares `metric.objective = "minimize"` with
`metric.score = "objective"`, so the absolute colour difference is the score and nothing is normalised
against a record. Nothing in this package infers the direction from anything.

## The splits are three ids over one target

Upstream declares no train/validation/test split, and ships exactly **one** target for this task
(`test_74`). There is no instance set to partition. Following the precedent of
`examples/task_packages/fewshots_p006_labs_100`, `prepare_source.py` writes the same target into three
instance directories, `aisle-color-001-d` (dev), `-f` (validation, the billed gate) and `-t` (test).
They are disjoint as *instance ids* and the plugin's freeze and digest machinery treats them as three
instances, but they are **not** disjoint as data. The held-out number answers "did the selected plan
reach the threshold", never "does this method generalise". `development_records/02_SPLITS.md` says what
a real split would take.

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

Upstream is Apache-2.0. The simulator asset is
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
