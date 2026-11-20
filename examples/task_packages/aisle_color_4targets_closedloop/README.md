# AISLE color_4targets, closed loop

The four-target plate task from **AISLE (AI Scientists' Last Exam)**,
<https://github.com/MasterAI-EAM/ai-scientists-last-exam> (Apache-2.0), `tasks/chemistry/color_4targets`,
played the way upstream plays it: a session talks to a simulator service plate by plate, reads each
plate's colours, and chooses the next one. It is the acceptance case for decomposing an external harness
into platform parts (`docs/AISLE_4TARGETS_CLOSED_LOOP_DESIGN.md`).

| | Upstream | Open-loop package | This package |
|---|---|---|---|
| Loop | closed, through `COLOR_SIM_URL` | open: one plan of all plates | **closed**, through `COLOR_SIM_URL` |
| Service | `environment/server.py` with LightGBM | the checker plays it | upstream's `server.py`, its predictor and colour difference swapped for the open-loop package's verified standard-library ones |
| Session tool | `color_tool.py` | none | upstream's `color_tool.py`, byte for byte |
| Grading | `tests/score.py` on the sealed ledger | the packaged checker | upstream's `tests/score.py` on the sealed ledger, byte for byte |
| Layouts | one published layout | dev 3, practice 6, validation 6, test 6 | the open-loop layouts and splits, unchanged |

## Status

`manifest.json` declares `package_kind: "draft"`: the format is not required of it yet
(`docs/TASK_PACKAGE_FORMAT.md`). Built so far: the source and the simulator's equivalence proof. The
service wrapper, the session brief, the evaluation plugin `checked-ledger-harness` and the run
configuration follow (design §9); the package becomes a `task` and carries the whole format then.

## Files

| Path | What it is |
|---|---|
| `manifest.json` | declares the package a draft, and what is still to come |
| `equivalence.py` | proves the service's tree walk equals upstream's LightGBM bundle; writes `equivalence.json` |
| `prepare_source.py` | builds the closed-loop source from the open-loop source and a clone |
| `development_records/` | what was run and what came out |

Tests: `tests/test_aisle_color_4targets_closedloop.py`.
