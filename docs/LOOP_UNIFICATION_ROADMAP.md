# Loop Unification Roadmap

This document maps the three loop-execution mechanisms that currently exist in `multivac_rsi` and specifies a concrete, non-breaking phased migration onto a single six-position `LoopStructure` + `ProcessCycle` substrate.

## 1. Current State: Three Separate Loop Mechanisms

Today, cyclic improvement in `multivac_rsi` is implemented by three distinct coordinators with separate state models, artifact directories, and resume semantics:

| Mechanism | Primary Code Boundary | What It Drives | Artifact Layout | Current Resume Behavior |
| --- | --- | --- | --- | --- |
| **1. Configured & Mixed Loop** | `src/multivac_rsi/loop_host.py:run_configured_loop`, `src/multivac_rsi/loop_runner.py:LoopRunner`, `src/multivac_rsi/loop_session.py:MixedLoop` | Six-position `LoopStructure` (`CYCLE_ORDER`) executing plugins, compiled `AlgorithmLibraryAdapter` ops, inline `newloop`s, `Performer.HUMAN` desks, and mixed-mode `SessionPositions` | `<run_dir>/loop/{checkpoint.json, summary.json, steps.jsonl, laps.jsonl, structures/, opdefs/, versions/}` | Supported via `loop/checkpoint.json` (`CHECKPOINT_SCHEMA_VERSION`) + `StructureChain.current()` + `SessionPositions(opening_sent=...)` |
| **2. Multi-Layer Stack Coordinator** | `src/multivac_rsi/task_evaluations/layer.py` + `src/multivac_rsi/loop_operations/layer.py:LayerCoordinator`, `src/multivac_rsi/layer_link.py`, `src/multivac_rsi/child_runs.py` | Upper layer Agent improving the lower layer's harness/loop at round boundaries (`layer.await`, `layer.turn_end`, `layer.commit`, `layer.commit_loop`, `layer.commit_patch`) | `<run_dir>/control/layer/{activations.jsonl, history.json, ...}`, `<run_dir>/control/layer/objects/` (`VersionLedger`, alongside `<run_dir>/objects/`), `<run_dir>/lower/` | Re-spawns/attaches via `LayerCoordinator` and `layer_link` boundary hold; separate `control/layer/` log schema |
| **3. Self-Iteration Generation Chain** | `src/multivac_rsi/run_config.py:_run_owned_chain` / `_run_generations`, `src/multivac_rsi/self_iteration.py` | Outer generation-by-generation promotion loop (`driver_weights` or `harness`), launching one full `_run_from_config` per generation with `on_not_promoted` (`stop` / `continue_from_incumbent`) | `<run_dir>/control/self_iteration/chain.json`, `<run_dir>/generations/gen<k>/` | Refuses `resume` at chain level (`run_config.py:run_from_config`); operators must pass `--parent-run <run_id>/generations/gen<k>` |

### Why Unification Is Needed

1. **Duplicate cycle/boundary plumbing**: `loop_host.py:await_the_layer_above` and `LayerCoordinator` both implement round-boundary gating, structure mutation, and rollback; `_run_generations` implements an outer `observe -> change -> experiment -> observe` cycle in imperative Python (`run_config.py`) instead of a declarative `ProcessCycle`.
2. **Fragmented observability**: `run_facts.py` and `activity/` read `loop/steps.jsonl` for configured loops, `control/layer/activations.jsonl` for layers, and `control/self_iteration/chain.json` for generations.
3. **Incompatible `--resume` paths**: Configured/mixed loops now checkpoint at lap boundaries (`loop/checkpoint.json`), while `LayerCoordinator` and `_run_owned_chain` maintain separate state files.

## 2. Target Unified Architecture

Every cyclic mechanism maps onto two existing primitives in `src/multivac_rsi/loop_structure.py` and `src/multivac_rsi/loop_runner.py`:

- **Declarative cycle**: `LoopStructure` over `CYCLE_ORDER` (`observe`, `observe->change`, `change`, `change->experiment`, `experiment`, `experiment->observe`), with total 6-position declarations (`require_total`), `Operation.fanout` concurrent branches, and `newloop` recursion (`Placement.INLINE` or `Placement.PROCESS`).
- **Cross-process cycle execution**: `ProcessCycle` (`loop_runner.py`) with `start(adopt=...)`, `lap(call)`, and `finish(record)` registered under `services[PROCESS_CYCLES]`, so an outer `LoopRunner` treats a child OS process (a lower layer or a generation slot) identically to an inline step.
- **Unified artifact layout (`<run_dir>/loop/`)**:
  - `loop/checkpoint.json` — atomic lap/generation/layer checkpoint (`next_round`, `carried`, `state`, `laps`, `structure_digest`, `process_cycles` child handles).
  - `loop/steps.jsonl` & `loop/laps.jsonl` — canonical execution trace (`Step.id` with nested `<outer_step_id>/round/N/...` and `/branch/k` coordinates).
  - `loop/structures/` (`StructureChain`) — versioned `LoopStructure` lineage for every level.
  - `loop/versions/` (`VersionLedger`) — content-addressed object versions (`ObjectKind.HARNESS`, `WEIGHTS`, `OPERATOR`, `LOOP`, `DECISION`).
  - `loop/summary.json` — canonical completion summary.

## 3. Phased Migration Plan

### Phase 1: Substrate Alignment (Completed / In-Progress in P0-C & P1-C)
- **P0-C**: `AlgorithmLibraryAdapter` registry, task-level option inheritance, `Performer.PLATFORM` separation.
- **P1-C**:
  - `Operation.fanout > 1` parallel branch execution (`Step.sibling` -> `/branch/k`) with thread-safe `VersionLedger`, `_MeteredLLM`, `part_edit`, and deterministic `after_step` gate evaluation.
  - Atomic `loop/checkpoint.json` with lossless typed state codec and `--resume` for configured and mixed loops.

### Phase 2: Unify `LayerCoordinator` onto `ProcessCycle` + `loop/`
1. Implement `ChildRunProcessCycle(ProcessCycle)` wrapping `child_runs.py` + `layer_link.py` so `loop_operations/layer.py` compiles a multi-layer stack directly into a `LoopStructure` with `placement=Placement.PROCESS` `newloop` operations (`loop_operations.layer.declare` already produces this structure).
2. Route `task_evaluations/layer.py` execution through `run_configured_loop` with `services[PROCESS_CYCLES]` rather than a bespoke coordinator loop in `LayerCoordinator`:
   - `observe` / `observe->change` / `change` / `change->experiment` run the upper layer's `Performer.AGENT` or `Performer.PLUGIN` operations (including `fanout > 1` multi-proposal layers).
   - `experiment` (or `placement=process` `newloop`) invokes `ChildRunProcessCycle.lap(...)` for the lower run's round/episode.
   - `experiment->observe` commits `ObjectKind.HARNESS` / `ObjectKind.LOOP` and `ObjectKind.DECISION` into `VersionLedger`.
3. Persist `ChildRunProcessCycle` child run handles inside `loop/checkpoint.json` (`services["state"]`), unifying layer resume with configured-loop resume while emitting a backwards-compatible projection to `control/layer/` during the deprecation window.

### Phase 3: Express `self_iteration` as a Declarative Outer `ProcessCycle`
1. Model `self_iteration` (`generations > 1`) as a two-level `LoopStructure`:
   - **Outer cycle**:
     - `observe`: read `incumbent` and prior generation metrics.
     - `change`: resolve next generation config overlay / `{self_*}` placeholders (`self_iteration.resolve_generation`).
     - `experiment`: `newloop_operation(..., placement=Placement.PROCESS)` backed by `GenerationProcessCycle(ProcessCycle)`, which runs `_run_from_config` in `generations/gen<k>/`.
     - `experiment->observe`: evaluate promotion gate (`never` / `after_final` / `always`, `min_delta`, `constraints`, `on_not_promoted`) and update `incumbent` in `services["state"]`.
2. Migrate `_run_owned_chain` / `_run_generations` (`run_config.py`) to construct this outer `LoopStructure` and invoke `run_configured_loop`, replacing bespoke loop control and `chain.json` mutation with `loop/checkpoint.json` + `VersionLedger` (retaining `control/self_iteration/chain.json` as a synchronized read-only view for existing tools).
3. Enable `--resume` for interrupted multi-generation chains directly from the outer `loop/checkpoint.json` (`next_round` = next generation index, `state` = `incumbent` lineage).

### Phase 4: Consolidate `MixedLoop` & `agent_owned` Under One Runner Loop
1. Replace the separate `run_position_session` + `run_owned_session` handoff in `runner/main.py` with a unified gate loop that treats free-research (`agent_owned`) as the remaining `nobody` / `Performer.AGENT` positions after configured laps settle.
2. Retire legacy `control/layer/activations.jsonl` and `control/self_iteration/chain.json` writers once `run_facts.py` and `activity/` read exclusively from `loop/`.

## 4. Non-Breaking Migration Invariants

To keep all live acceptance configurations (`examples/run_configs/*.json`, `layered_*`, `self_iteration` chains, `rsihub`, `gepa`, `flashrsi`) working without config rewrites during Phases 2-4:

1. **Config schema preservation**: Existing `layers`, `base_config`, `base_patch`, `self_iteration`, and `loop` keys in `RunConfig` continue to parse identically; unification happens in the compiled `LoopStructure` and host runner, never by breaking accepted JSON keys.
2. **Dual-write / read compatibility**: During Phases 2-3, `run_facts.py` and `activity/` continue supporting existing `control/layer/` and `control/self_iteration/` artifacts for historical runs, while new unified runs emit `loop/` artifacts plus compatibility summaries where external tools expect them.
3. **Budget & monitor authority**: Every `ProcessCycle` step remains bound to the Host's `Budget` (`BudgetSpec`), `EvalBroker` (`Requester.HOST`), and `Monitor` anti-cheat / held-out guards; no `ProcessCycle` may bypass `EvalBroker` billing or `PluginAllowlist`.
4. **Fail-closed resume invariants**: Every phase transition preserves `loop/checkpoint.json` atomic writes, lossless typed state encoding (`encode_loop_state`), and `structure_digest` verification against `StructureChain.current()`.
