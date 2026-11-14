# AISLE pka-estimation, static

The pKa task from **AISLE (AI Scientists' Last Exam)**,
<https://github.com/MasterAI-EAM/ai-scientists-last-exam> (Apache-2.0), packaged as the first consumer of the
platform's **image observations** (`src/rsiplat/observations.py`).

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

## One indicator

Upstream ships 45 spectra of **one** indicator (nine buffers by five volumes) and one reference value. The
splits here are disjoint as images and the run seals the held-out folders by content, but every split has the
same pKa, so the held-out number measures reading unseen spectra at another signal level, not generalising to
another indicator. `development_records/01_SPLITS.md` says what a real split needs. The indicator is named
upstream; it is not named here.
