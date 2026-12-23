# Task Package Format

A task package defines the entirety of "what this task is." Platform code is identical across all
tasks, so differences between tasks can exist only as data—which means every task package must
share the exact same shape, or else "understand one, understand them all" ceases to hold.

This format is enforced by `tests/test_task_package_format.py`, not merely by convention.

## Package Kinds

Every `manifest.json` declares `package_kind`:

| Value | Meaning | Required files |
| --- | --- | --- |
| `task` | A research task | All eight files listed below |
| `control` | Platform-internal mechanisms (`rsi_layer` layer wrapper, `demo_control` smoke test) without their own benchmark | `task_spec.json`, `manifest.json`, `monitor_rules.json`, `opening_brief.md` |
| `draft` | Explicitly declared unfinished (`library_arc_cpu`); format not yet enforced | — |

Why this field exists: previously, a layer wrapper, a control smoke package, and a "task missing
half its files" looked indistinguishable on disk.

## The Eight Required Files for `task`

| File | Contents | Consumer |
| --- | --- | --- |
| `task_spec.json` | The task itself: objective, budgets, per-role network/GPU policy, images, hidden paths | `TaskSpec.load` |
| `manifest.json` | Pointers: where each file above lives and which score backend to use | `load_task_package` |
| `evaluation.json` | Evaluation configuration: benchmark, baseline, targets, and optimization direction per metric | Evaluation backend |
| `targets.json` | Evaluation scope: `mode` + `fixed_ids` | Evaluation backend |
| `monitor_rules.json` | Monitor rules | `load_monitor_rules` |
| `opening_brief.md` | Task description shown to the Agent at startup | `agent.brief` in run config |
| `agent_protocol.md` | Operational protocol for the Agent (what to submit, how final selection works) | `agent.brief` in run config |
| `README.md` | Human-facing documentation: what the package is, adaptation boundaries, known limitations | Humans |

Also permitted in the package root:

- `prepare_source.py`—shared source-preparation script used by solver/checker task families;
- `improvement_objects.json`—what a single round of this task modifies (a declaration list for
  module `multivac_rsi.improvement_object`), pointed to by `improvement_objects` in
  `manifest.json`, with `task_setup.options.improvement_objects` in the run config binding each
  object to its root directory;
- `agent_*.md`—protocol variants (`agent_infer.md`, `agent_protocol_harness.md`,
  `agent_protocol_weights_chain.md`, `agent_protocol_access_smoke.md`, `agent_access.md`,
  `agent_protocol_probe.md`), selected explicitly by name in the run config's `agent.brief`;
- Any **explicitly referenced** file (`solver.py` listed in `readable_files`, `starter_train.py`
  referenced in a run config, `best_known.json` invoked by a command in the package's
  `README.md`). Leaving an unreferenced file in the package root is forbidden—nobody can use it,
  and nobody dares delete it.

Permitted subdirectories: `eval/`, `checker/`, `baseline/`, `development_records/`.

## `development_records/`

Historical working notes: receipts, pilot logs, adaptation diaries, and status pages. **The
platform does not read any file in this directory**—no `task_spec.json`, `readable_files` entry in
`manifest.json`, or evaluation config points to them. When left in the package root, they appeared
to readers to be part of the live task contract, so they were moved here.

Four packages contain 23 such notes in total: `ai4ai_dpo_preference_alignment` (7),
`godel_gpqa_drop` (8), `posttrainbench_aime2025` (4), and `rsibench_gpqa_diamond` (4).

## Monitor Rules May Only Contain Keys Read by the Loader

`load_monitor_rules` reads the following keys and rejects everything else (fail closed):

```
schema_version  forbid_patterns / forbidden_patterns  distill_patterns
extra_forbid_patterns / extend_forbid_patterns
forbid_eval_path_leak  forbid_distill_stronger  required_submission_fields
```

This rule closes a real gap: `posttrainbench_aime2025`, `godel_gpqa_drop`, and
`anthropic_aar_sycophancy` each carried a `rules` list that the loader **never read**, making
those entries inert throughout their entire lifetime (including runs already completed) while
misleading anyone reading the file into believing they were active policy. All six entries had
`"action": "audit"`, so nothing was erroneously permitted; `forbid_eval_path_leak` defaults to
`true`, so the evaluation-path leakage they aimed to catch was already enforced. None of the six
could be translated into an executable loader pattern, so they were **removed** rather than
guessed at, with the original text preserved in each package's
`development_records/MONITOR_RULES_REMOVED.md`. Turning them into real policy is a decision about
what Monitor enforces, not a format cleanup.

## Tasks Executed to Date (2026-10-30)

71 runs under the site `runs_root`, spanning 15 task packages (plus 10 additional runs whose
configurations are no longer readable).

| Task package | runs | Scored | Layered | Driving harness |
| --- | ---: | ---: | ---: | --- |
| `rsibench_aime26_harbor` | 27 | 9 | 9 | claude-code, codex, dsh |
| `rsibench_gpqa_diamond` | 9 | 6 | 4 | dsh |
| `iea37_wind_layout` | 4 | 2 | 4 | claude-code, dsh |
| `miplib2017_primal` | 3 | 3 | 3 | claude-code, dsh |
| `roadef2026_segment_routing` | 3 | 3 | 3 | claude-code, dsh |
| `posttrainbench_aime2025` | 3 | 3 | 0 | dsh |
| `godel_gpqa_drop` | 3 | 3 | 0 | dsh |
| `epfl_lut6_synthesis` | 2 | 1 | 2 | claude-code |
| `fewshots_p008_aes_sbox_circuit` | 1 | 1 | 1 | claude-code |
| `fewshots_p006_labs_100` | 1 | 1 | 1 | dsh |
| `fewshots_p005_cap_set_8d` | 1 | 1 | 1 | dsh |
| `fewshots_p003_ramsey_r46` | 1 | 1 | 1 | claude-code |
| `roadef2020_rte_maintenance` | 1 | 1 | 1 | claude-code |
| `anthropic_aar_sycophancy` | 1 | 1 | 0 | dsh |
| `ai4ai_dpo_preference_alignment` | 1 | 1 | 0 | dsh |

Unrun `task` packages that already conform to the full format:
`fewshots_p001/p002/p004/p007/p009/p010`.

This table is a point-in-time snapshot of site data rather than a repository invariant; run
`python -m multivac_rsi.runs --list` at any time for the current table.

## Images: Packages Declare Digests Only; Registries Live in Run Configs

When a package declares an image, it writes **repository name plus digest** only
(`rsiplat-agent-runner@sha256:…`), omitting registry hostnames, project namespaces, and account
names—those belong to deployment. The pullable image reference is supplied by the run config via
`{site:registry}` / `{site:user_images}` / `{site:project_images}`, overriding package
declarations per role under `task_setup.options.overrides.lease_images`. Overrides are **merged**,
undergo the exact same validation as package values, and enter the frozen run authority.

Image identity is the digest, making the name inside the package purely a label:
`matches_configured_image` compares by `@sha256:`, so lease requests carrying site-qualified full
references still match the role image declared in the package.

Two legacy fields that once embedded registry addresses have been removed:
`extra.agent_runner_image` had zero readers anywhere in the platform (worker images come from
`agent.worker.image` in the run config), and `extra.eval_image` was read solely by
`rsibench-gpqa-weights`, which now receives it as an explicit evaluation option in the run config
and fails fast with a clear message if omitted.

Site-specific values never enter the repository, enforced by
`tests/test_site_values_stay_local.py`: it reads the machine's local **git-ignored** site profile
and searches every git-tracked file for its values, skipping cleanly on machines with no local
site profile (where there is nothing to leak). The test itself therefore needs zero hardcoded site
knowledge.
