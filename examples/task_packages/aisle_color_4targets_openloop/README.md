# AISLE color_4targets, open loop

The four-target plate task from **AISLE (AI Scientists' Last Exam)**,
<https://github.com/MasterAI-EAM/ai-scientists-last-exam> (Apache-2.0), `tasks/chemistry/color_4targets`,
packaged for the solver-checker plugin the way `aisle_color_001_openloop` packages `color_001`. This is
upstream's plate task; the colour package's 24-target source (`aisle_color_openloop_multitarget`) is a
single-target task run over many colours and is not it.

| | Upstream | This package |
|---|---|---|
| Candidate | an agent-model pair driven by Harbor | a solver program |
| Loop | closed: one 4-well plate, read its colours, choose again | **open**: all plates first; the checker plays the service on them |
| Budget | 20 plates; an invalid recipe rejects the whole plate, which still costs one | the same |
| Simulator | frozen PSI-Bench LightGBM bundle `a52a7bb3...` | the colour package's tree dump of that bundle |
| Score | mean over four targets of gated 80/20 rewards | `mean_best_delta_e_2000` (mean of per-target best CIEDE2000), **minimize**; `upstream_reward` and `targets_solved` alongside |
| Targets | one layout (`test_74`, `test_156`, `test_215`, `test_235`) | dev: that layout + 2 drawn; validation 6 and test 6 drawn layouts, disjoint colours |

The packaged grading reproduces the recorded verifier diagnostics of all three agent runs upstream
publishes and the stated oracle reward of its reference plates (`development_records/01_UPSTREAM_AND_FIT.md`).

## Session environment and time budget

`task_spec.json` declares both under `extra`. Upstream's agent image installs no
pip packages for this task and its reference is standard library only, so the session stays
on `{site:agent_runner_image}` and nothing is built. A session's deadline is 3600 s, the one
task where ours and upstream's coincide. The runner still lacks the apt tools upstream bakes
in (`git`, `curl`, `tmux`, `ripgrep`, `procps`, nodejs/npm), which is open for all four
packages.

`docs/AISLE_UPSTREAM_FIDELITY.md` is the honest list: what is faithful, what deviates,
and why.

## Files

| Path | What it is |
|---|---|
| `manifest.json`, `task_spec.json`, `evaluation.json`, `targets.json`, `monitor_rules.json` | the package contract |
| `opening_brief.md`, `agent_protocol.md` | what the Agent reads |
| `prepare_source.py` | builds the source from a clone (reusing the colour dump or converting the bundle) and checks it against upstream's records |
| `checker/score.py` | the fixed checker; standard library only |
| `baseline/` | the `baseline-solver` reference: the colour package's design, once per well |
| `development_records/` | upstream facts, platform fit, preparation receipts, sentinels and spread |

Run configuration: `examples/run_configs/aisle_color_4targets_openloop_configured.json`.
Tests: `tests/test_aisle_color_4targets_openloop.py`.

## Harness self-improvement (`aisle_color_4targets_self_harness.json`)

The same task runs as a harness self-improvement: the candidate is an Agent
harness, each instance is answered by one DSH session under it on the run's own
Driver (`agent_session_brief.md` plus the instance's `instance.json`), and the
checker here scores the session's JSON plan through the `checked-plan-harness`
evaluation. The Agent reads `agent_protocol_harness.md`. That run uses the
source with a `practice` split (`prepare_source.py --add-practice`): gate
feedback is per instance on practice, the final comparison is on validation and
test is reported beside it. Promotion needs the mean best distance to fall by at least 0.6.
