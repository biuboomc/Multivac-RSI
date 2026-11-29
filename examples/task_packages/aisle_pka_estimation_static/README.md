# AISLE pka-estimation, static

The pKa task from **AISLE (AI Scientists' Last Exam)**,
<https://github.com/MasterAI-EAM/ai-scientists-last-exam> (Apache-2.0), packaged as the first consumer of the
platform's **image observations** (`src/multivac_rsi/observations.py`).

Upstream `tasks/chemistry/pka-estimation` asks an agent to estimate the pKa of an unknown acid-base indicator
from UV-vis absorption spectra that come back as PNG plots, choosing buffers and indicator volumes under a
ten-action budget. Upstream scores the largest absolute error after sorted pairing, passing at 0.20.

| | Upstream | This package |
|---|---|---|
| Candidate | an agent-model pair driven by Harbor | a solver program |
| Loop | closed: choose a buffer and volume, read the spectrum image, choose again | **static: all nine spectra of one volume at once** |
| Observations | one PNG per `measure` action, returned to the agent | the dev split's PNGs, declared as an image channel the platform indexes for the Agent |
| Score | pass/fail at 0.20 | `max_abs_pka_error`, **minimize**; `passed` reported alongside |
| Splits | none | volumes: dev 1+2 uL, validation 4+5 uL, test 3 uL -- **one indicator** |

## Session environment and time budget

`task_spec.json` declares both under `extra`. The evaluated session, the
candidate solver and the checker leases run `{site:aisle_pka_image}`, which holds upstream's
own stack at upstream's versions -- `numpy==2.2.6`, `scipy==1.15.3`, `pillow==11.2.1`,
`matplotlib==3.10.3` -- built from `docker/aisle_tasks/pka.Dockerfile`. Before 2026-11-17
every lease ran the plain agent runner, where upstream's own reference solution cannot even
import: it reads the plots with PIL and numpy. **That image is not built yet**, so a launch
stops at the unbound site value rather than running bare. A session's deadline is 3600 s
against upstream's 28800 s, unchanged here.

The run budget's `wall_s` is a ceiling (`budget_ceilings`): 518400 s (6 d), raised from
345600 s on 2026-11-28 under the user's standing decision "排队不计时先用扩大大量的预算解决"
(queue time does not stop the clock, so meet it with a much larger budget). 30 attempts
measure about 92 h before any queue time on the harness arm (`pkasmoke08-20261123zb`, about
2.3 h per attempt). A weights-arm attempt also trains, so for the weights arm 92 h is a floor,
not an estimate. `tests/test_pka_layer2_clocks.py` pins the number.

`gpu_s` is a ceiling too: 709200 s, raised from 540000 s on 2026-11-29; the user's word,
verbatim: "调高". A weights lower run holds its serving card for up to its 514800 s wall and
trains on top of that, and a lease is charged only when it ends, so 540000 would have been
exceeded at release. 709200 is that serving wall plus the 194400 s the weights arm had for
training before (540000 - 345600). The same test file pins it.

`docs/AISLE_UPSTREAM_FIDELITY.md` is the honest list: what is faithful, what deviates,
and why.

## Files

| Path | What it is |
|---|---|
| `manifest.json`, `task_spec.json`, `evaluation.json`, `targets.json`, `monitor_rules.json` | the package contract |
| `observations.json` | the image channel: `dev/instances/*/spectra/*.png`, PNG only, at most 18 images, 512 KiB each, 9 MP each |
| `opening_brief.md`, `agent_protocol.md` | what the Agent reads |
| `prepare_source.py` | builds the source from a clone: copies spectra by bytes, reads the reference from the verifier's text; runs no upstream code |
| `checker/score.py` | the fixed checker; standard library only |
| `baseline/` | the `prior-only` reference: answers the median buffer pH without reading an image |
| `development_records/` | the split facts and the platform fit |

Run configuration: `examples/run_configs/aisle_pka_estimation_static_configured.json`.
Tests: `tests/test_aisle_pka_estimation_static.py`.

## The reference is checker-only

Each validation and test instance holds its `reference.json`, which the checker
reads. Both configurations declare it `checker_only`, so the solver lease (and
the Agent's dev copy) receives the instance without it; only the checker lease
gets the whole instance. Before 2026-11-16 the backend put the whole instance
into the solver lease.

## One indicator

Upstream ships 45 spectra of **one** indicator (nine buffers by five volumes) and one reference value. The
splits here are disjoint as images and the run seals the held-out folders by content, but every split has the
same pKa, so the held-out number measures reading unseen spectra at another signal level, not generalising to
another indicator. `development_records/01_SPLITS.md` says what a real split needs. The indicator is named
upstream; it is not named here.

## Harness self-improvement (`aisle_pka_estimation_self_harness.json`)

The same task runs as a harness self-improvement: the candidate is an Agent
harness, each instance is answered by one DSH session under it on the run's own
Driver (`agent_session_brief.md` plus the instance's `instance.json`, and the instance's spectra as the inline observation channel `session_spectra`), and the
checker here scores the session's JSON plan through the `checked-plan-harness`
evaluation. The Agent reads `agent_protocol_harness.md`. That run uses the
source with a `practice` split (`prepare_source.py --add-practice`): gate
feedback is per instance on practice, the final comparison is on validation and
test is reported beside it. Practice instances are the dev spectra in two buffer subsets per volume, with the reference: the images are disjoint from validation and test, the indicator is the same, so a practice score is also a distance to the held-out answer. The solver-program configuration leaves the optional `session_spectra` channel out.

### Practice feedback is validity only

Because a practice error is an error against the held-out pKa, the harness run
declares `feedback_detail: "validity"` on its evaluation. The Agent's per-task
rows then carry `feasible`, the checker's reason when an answer is invalid and
the time, and its aggregate feedback only `feasible_rate`;
`max_abs_pka_error` and `passed` are marked non-public for the Agent and are
dropped from its projection. The Host still measures and records every number
for every evaluation, and promotion is still decided on validation by
`max_abs_pka_error`. Two consequences, stated so they are not mistaken for
defects: the Agent improves the harness without a practice score to climb, and
a `count_mismatch` reason does tell it that a plan had the wrong number of pKa
values (validity, not distance). The solver-program configuration
(`aisle_pka_estimation_static_configured.json`) is unchanged: its gate feedback
is the aggregate error on validation.
