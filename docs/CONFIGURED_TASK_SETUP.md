# Configured Task Setup

Date: 2026-10-14. Goal: run all five tasks through a single shared implementation so that tasks differ only by their registered backends and declarative configurations, eliminating per-task startup lifecycle code in `Multivac-RSI`.

## Motivation

Previously, five separate `task_setup` plugins—`rsibench-gpqa`, `godel-gpqa-drop`, `posttrain-aime`, `aar-sycophancy`, and `ai4ai-dpo`—each duplicated the same seven-stage lifecycle:

1. Verify pinned upstream inputs (git commits and file digests);
2. Freeze Host-private assets (evaluation scripts, datasets, and protocols);
3. Stage agent-visible materials (opening brief, inventory, `run_intent`, and starter files);
4. Seed the workspace once the worker is ready (base models, starter kits, solvers) and configure writable directories;
5. Create the evaluation Broker, register evaluation Adapters, and bind references;
6. Execute the fixed `final` evaluation protocol once the agent selects a candidate;
7. (AAR / AI4AI) Reattach on resume after restart.

`ConfiguredTaskSetup` (entry point `configured`) implements this lifecycle once. Differences across tasks are expressed through two mechanisms:

- **Declarative configuration**: `sources`, `agent`, `workspace`, `references`, and `final` under `task_setup.options`;
- **Registered evaluation plugins**: selected by name from the `multivac_rsi.task_evaluations` entry-point group, responsible solely for the scientific evaluation protocol of that benchmark (pinned evaluation inputs, fingerprinting, Adapter registration, and an optional custom `final` hook). Training and inference continue to use the existing top-level `training` / `inference` configuration blocks and their registered Adapters.

Every entry in the group declares its **role** directly on the registration line via an entry-point extra (vocabulary defined in `multivac_rsi.task_evaluation.ROLES`), so reading `pyproject.toml` reveals what an entry does without opening its module first:

- `[scorer]`: performs actual scoring. Registers the benchmark's evaluation Adapter and evaluation backend, and its return value defines the round's metrics. Eight of the nine entries belong to this category.
- `[selection]`: performs no scoring. Only `layer` uses this role, and it is preserved deliberately—every multi-layer configuration has always specified `evaluation.plugin = "layer"`, so that name must continue to resolve; it contains no layering logic itself, merely forwarding the stack declaration to the registered algorithm object (`multivac_rsi.loop_operations.layer`) and registering an evaluation target that rejects all scoring requests, because the stack's only real evaluations occur in the bottom base-task rounds of the `Unified Loop`.

`load_task_evaluation` rejects any plugin whose declared role mismatches its runtime behavior, checked against the platform's existing `selection_free` attribute (read by `ConfiguredTaskSetup.finalize` and `run_config`). Roles do not encode feedback granularity: per-task feedback is a backend capability negotiated from constructor options at bind time (`evaluation_backend.EvaluationCapabilities.feedback_modes`), not a static property of a plugin name.

Agent-facing instructional prose has been moved out of Python string literals into each task package's `agent_protocol.md`.

## Configuration Structure

```json
"task_setup": {"plugin": "configured", "options": {
  "evaluation": {"plugin": "<multivac_rsi.task_evaluations name>", "options": {...}},
  "sources": {"<name>": {"path": "...", "git_commit": "...", "files": {"relative/path": "sha256"}}},
  "research_services": ["training"],
  "agent": {"brief": ["package:agent_protocol.md"],
            "inventory": {...},
            "files": {"path/in/stage": "package:|source:|private:..."}},
  "workspace": {"seed": [{"from": "...", "to": "workspace/relative/path", "mode": "666",
                          "generation": "base", "verify": "training_model"}],
                "writable": ["data", {"path": "self", "mode": "755"}]},
  "references": {"<reference_id>": {"from": "workspace:self/base", "as": "final_model"}},
  "final": {"candidates": ["<reference_id>", "selected"], "target": {"split": "test"},
            "report": {...}}
}}
```

All path references must carry an explicit root prefix; absolute paths and `..` traversal segments are forbidden:

| Prefix | Meaning |
| --- | --- |
| `package:` | File inside the selected task package |
| `source:<name>[/relative_path]` | Pinned input declared and verified under `sources` |
| `workspace:` | Agent workspace allocated on the worker (`references` only) |
| `private:` | Host-private file frozen by the plugin under `run_dir/control/task` |

- `verify: training_model` requires the seed source path to match `training.model.path` and verifies that the copied digest equals `training.model.sha256`.
- `generation` seeds are registered as model generations via `Host.copy_base_model_into`.
- `references.*.as` freezes a Host-owned copy first (directories are deduplicated through the shared object store) before binding.
- When `final` is omitted, finalization simply verifies that the agent has selected a completed candidate; when `final` is configured, candidates are evaluated in sequence; when the evaluation plugin implements `final()`, finalization delegates completely to the plugin (AAR capability gate, AI4AI Formal retraining).
- `final.report_targets`: `{"<name>": {<evaluation target overrides, e.g. "split": "test">}}`. After the `final` protocol finishes measuring primary `metrics`, it evaluates the exact same candidate set on each report target in an independent Host-only session and records the outcomes under `report_metrics.<name>` (with receipts under `report_targets/<name>/final_evaluation`). Selection and promotion read only `metrics`—report targets never influence any decision—and a failure on a report target records an error under that label without failing an already completed `final` evaluation.

### Evaluation Timing Allowances

Two timing constants originally calibrated against `epfl6` and hardcoded in source are now defaults that can be overridden per run or per task package (`src/multivac_rsi/evaluation_timing.py`). Resolution order: `task_setup.options.overrides.<name>` in the run configuration (which `configured` task setup merges into `TaskSpec.extra`), `extra.<name>` in the task package's task spec, and finally the built-in default. Both values must be positive durations in seconds; non-positive values are rejected during configuration validation.

| Name | Default | Where used | Origin of default |
| --- | --- | --- | --- |
| `script_evaluation_allowance_s` | 3600 | Extra lease duration reserved on the `script` operation's environment lease for each evaluation (`max_evaluations`) the script may request (`multivac_rsi.script_lease`) | One EPFL probe evaluation in `v02lay-s67` took roughly 22 minutes |
| `evaluation_overhead_s` | 120 | Per-evaluation lease startup and checker overhead added beyond solve time when inbound estimates the wall-clock reserve required for final evaluation (`multivac_rsi.inbound.final_evaluation_need_s`) | `epfl6` averaged ~35 s per lease, two leases per shard, plus under one minute for the checker |

Tasks whose evaluations run slower than `epfl6` should declare larger defaults in their task package; use `overrides` when a single run needs a different value.

## Evaluation Plugin Interface

Defined in `src/multivac_rsi/task_evaluation.py`. Every plugin must implement `prepare(context)` (returning fields merged into `run_intent.evaluation`) and `bind(context, registry, workspace)`. Optional hooks: `configure_compute`, `validate_backend`, `adapt_package`, `freeze`, `stage`, `restore`, `reference_bound`, `candidate_digest`, `final`, and `close`.
Only plugins declaring `supports_resume = True` permit `restore`; `restore` rebinds only the retained workspace and Host-private protocol without restaging research assets, and requires the evaluation fingerprint to match the original run.

| Plugin | Task | Summary |
| --- | --- | --- |
| `rsibench-gpqa-weights` | RSIBench GPQA | Private `seed23` profile; scores model weights served via vLLM |
| `godel-solver` | Gödel GPQA+DROP | Offline solver lease + Host-side model calls; `final` evaluates both `initial` and `selected` |
| `posttrain-aime-official` | PostTrainBench AIME | Freezes `evaluate.py`, templates, and Inspect cache; `final` evaluates `selected` only |
| `aar-sycophancy-native` | AAR sycophancy | Audited training actions + native evaluation + judge; `final` enforces capability gate |
| `ai4ai-dpo-formal` | AI4AI DPO | Proxy source-patch evaluation; `final` runs fixed Formal retraining |

## Pre-Agent Baseline and Run Nodes

Setting `task_setup.options.baseline_before_agent: true` evaluates the configured baseline reference (`run_intent.evaluation.baseline.reference_id`) after worker binding and before the agent starts; on failure it retries up to `BASELINE_RETRIES` (2) times and aborts startup if still incomplete, or stops waiting if the run's wall-clock budget expires. Defaults to `false`, keeping baseline evaluation deferred until the agent's first submission.

When an evaluation plugin declares `supports_reference_adoption = True` (and optionally implements `reference_adopted(reference_id, directory)`), the run can record a startup node at this point; subsequent runs can branch from that node and adopt the completed reference evaluation without re-running it. Currently supported by the Harbor plugin. See `docs/RUN_NODES.md`.

## Equivalence Verification

Running a dry-run `prepare_package` against real production assets (without submitting cluster jobs) confirmed that the evaluation fingerprints for AAR, AI4AI, and GPQA match the concurrently running legacy-plugin jobs (`r2-*-20261014`) bit-for-bit, proving that their evaluation protocols are unchanged. The Gödel and AIME fingerprints changed intentionally because the plugin source manifest now hashes the new plugin module files and records the pinned upstream git commit inside the protocol.

## Migration Status

- All five tasks have `examples/run_configs/*_configured.json` configurations; legacy examples and legacy task-setup plugins remain in place until real validation runs on the configured path are signed off (nothing is deleted automatically).
- Next step: rerun all five benchmarks through the `configured` example configurations and compare outcomes against the legacy path.
