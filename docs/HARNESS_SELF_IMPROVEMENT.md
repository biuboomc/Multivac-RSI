# Harness Self-Referential Iteration and Updates

Goal: enable the Agent not only to modify task algorithms, but also to treat the **behavioral surface of its own open-source harness** (configuration, plugins, prompts, skills, tool compositions) as an improvement target that can be iterated and rolled back within enforced boundaries.
**Iterability != rebuilding container images**: harness engines can remain pre-installed and relatively static inside the image while iteration takes place on the harness surface inside the workspace.

This aligns with core architectural principles: open improvement targets, no platform-mandated internal Agent scaffolding, strict separation between image building and runtime execution, and recursive reuse of the same kernel.

## 1. Layering: What Is Mutable vs. Immutable

```text
+---------------------------------------------------------------+
| Host / Policy / HEVAL / Secrets / Budgets                     |
|     <- Immutable by the Agent                                 |
+---------------------------------------------------------------+
| multivac_rsi contracts (AgentHarness Protocol, leases,        |
| information boundaries)                                       |
|     <- Evolves with platform releases; Agent cannot modify    |
|        Host code directly                                     |
+---------------------------------------------------------------+
| Runtime base image layer (OS, Python, optional prebuilt CLIs) |
|     <- Bootstrap only; major versions published as digests    |
|        by humans / CI                                         |
+---------------------------------------------------------------+
| Mutable Harness surface (lives in workspace / artifact store, |
| not in read-only image layers)                                |
|  - Config / profile / Cordis plugin composition               |
|  - Skills / tools / prompts                                   |
|  - Adapter glue (thin wrapper invoking dsh/codex)             |
|  - Optional: harness source checkout or patches               |
|     <- Primary arena for Agent self-modification;             |
|        supports snapshot / rollback                           |
+---------------------------------------------------------------+
```

**Do not** expect an Agent to mutate `/usr` in place inside a running container and hope the change survives into the next lease—ephemeral container state vanishes as soon as the lease is destroyed.
Self-referential updates must land in **persistent artifacts** (Archive / object storage / a new image digest).

## 2. Three Update Channels (Composable in Parallel)

### A. Configuration and Plugin Surface (Fastest, Safest, Default Starting Point)

- The harness boots from a workspace layout: `harness/<id>/` under `RSI_WORKDIR` (profiles, plugins, skills).
- Modifying these files directly alters the Agent's runtime behavior without touching platform contracts.
- Host `archive.submit` packages the directory as an artifact; the next round's `WorkContainer` restores it via `put`.
- `RSI_HARNESS` still selects the `dsh`/`codex` engine; **the engine binary stays fixed while the behavioral surface iterates**.

Applicable to: system prompts, tool toggles, plugin compositions, coding conventions, and sub-agent topologies.

### B. Adapter Glue (Optional; Understand Before Exposing to the Agent)

**What "adapter glue" is:**
Open-source harnesses (`dsh` / `codex`) each expose their own CLI or SDK; Python package `multivac_rsi` recognizes only the unified `AgentHarness` interface (`start` / `stop` / `run_turn` / `capabilities`).
The thin layer of code translating that unified interface into concrete `dsh` or `codex` invocations is the adapter glue.

It is neither the harness engine itself nor the RSI kernel—just wiring:

```text
RSI / Host  ──▶  AgentHarness contract  ──▶  Glue (dsh|codex)  ──▶  Open-source engine
```

For example, `run_turn(prompt)` translates inside the glue into `codex exec ...` or `DeepSeekHarness.run(...)` and packs the outcome back into `HarnessTurnResult`.

Default recommendation: keep adapter glue platform-maintained and version-stable while directing Agent self-iteration toward **Channel A (configuration and plugin surface)**.
Expose the glue in a workspace overlay for patching only when you explicitly want the Agent to modify *how* the engine is invoked.

### C. Major Engine Upgrades (Optional, **Not** a Prerequisite for Iterability)

Architectural conclusion: **harness iterability does not depend on image rebuilds.** Routine self-modification uses Channel A (and Channel B when needed).

Only when operators upgrade underlying engine binaries (major Codex/DSH versions or system libraries) do they run an isolated `image-builder` pipeline to publish a new digest. That is a release channel, not the Agent's per-round self-iteration loop.

## 3. Mounting Self-Iteration in the Target Catalog

Register the harness as compatibility-layer targets, for example:

| target id | kind | Observable | Mutable | Operations |
|---|---|---|---|---|
| `harness.profile` | config | Yes | Yes | read/write/diff |
| `harness.plugins` | tree | Yes | Yes | add/remove/patch |
| `harness.adapter` | code | Yes | Optional | patch/test |
| `harness.engine` | image/runtime | Yes | No by default | Changes only when humans publish a new image; outside the primary self-iteration loop |
| `harness.process` (meta) | rsi-process | Yes | Outer RSI | Improves *how* the harness is modified |

Under `TargetMode.OPEN`, the Agent chooses freely; operators can use `FIXED` to lock `harness.engine` while permitting `harness.profile`.

## 4. Recommended Workflow (Single Self-Modification Round)

```text
1. initialize: discover harness.* targets + record current digest/version in state
2. execute: modify profile/plugins or submit a Dockerfile patch
3. test/observe: internal smoke check (fixed test cases + built-in harness smoke)
4. reflect: update next-round plan (still on the workspace harness surface)
5. Host: external evaluation; if passed, archive the harness surface
6. Next round WorkContainer restores the archived harness surface; engine image stays unchanged
```

Rollback: `archive.rollback(node)` restores the archived harness configuration and plugin surface.

## 5. Relationship to Dual-Engine Single Images

Current design: a single runner image can ship **both `dsh` and `codex` engines**.
During self-referential iteration:

- **Engine binaries**: pre-installed in the image and upgraded occasionally by humans; **not** a per-round iteration mechanism.
- **Behavior and configuration**: fast-changing via Channel A; multiple engines can share improved skills and conventions or maintain separate subtrees under `harness/dsh` and `harness/codex`.
- Engine selection remains controlled by `RSI_HARNESS`; the self-modification target is a workspace file tree rather than hardcoding an engine into the kernel.

## 6. Recursive Levels (Optional)

| Level | Subject |
|---|---|
| L0 | Task algorithm / model |
| L1 | Harness configuration and plugin surface |
| L2 | The process of modifying the harness itself (meta-RSI) |

Root HEVAL and resource policies always remain under human control; higher levels can never grant themselves HEVAL access or host sockets.

## 7. Recommended Rollout Sequence

1. **Implement Channel A first**: standardize the `harness/` workspace layout in `WorkContainer` with archive snapshot/restore so both `dsh` and `codex` read configuration from that tree.
2. Mount `harness.profile` / `harness.plugins` in the target catalog as the primary self-iteration path.
3. Maintain stable `dsh`/`codex` **adapter glue** on the platform side (immutable by the Agent by default).
4. Enable L1/L2 recursive subjects when needed, reserving image rebuilds strictly for human-driven major engine releases.

## 8. Explicit Non-Goals

- Allowing the Agent to modify Host policy tables, secrets, or HEVAL problem sets.
- Tying per-round self-iteration to container image rebuilds or `docker commit`.
- In-place overwrites without internal smoke tests or archive snapshots, leaving changes unrollbackable.
- Closed-source harness kernels (incompatible with open-source requirements).

## 9. Primary Path: `self_iteration` in Run Config

Self-iteration is selected via the top-level `self_iteration` section of a run config on the primary module `multivac_rsi.run_config` path, with no separate smoke or stub channel. Exactly one of two iteration subjects may be chosen:

| `subject` | Iteration target | How generations execute |
|---|---|---|
| `driver_weights` | Model weights driving this Agent | A managed vLLM Driver (`driver_service: managed-vllm`) loads the current generation's model at startup and attaches it to the harness; the Agent trains that model, and the selected checkpoint can become the next generation's Driver |
| `harness` | Behavioral artifact of the Agent | `initial.harness.scope` distinguishes `outer_rsi_agent` from `target_agent`. The former is installed by the platform as an `AGENTS.md + skills/*.md` profile for DSH/Codex/Claude Code; the latter is consumed by the task evaluator, where `runtime` is an evaluator capability ID rather than a new RSI subject |
| `harness` | Behavioral artifact of the Agent | `initial.harness.scope` distinguishes `outer_rsi_agent` from `target_agent`. The former is installed by the platform as an `AGENTS.md + skills/*.md` profile for DSH/Codex/Claude Code; the latter is consumed by the task evaluator, where `runtime` is solely an evaluator capability ID (e.g., `openclaw`, `codex`, `claude-code`), not a new RSI subject |

```json
"self_iteration": {
  "subject": "harness",
  "initial": {"driver": {"base_url": "http://203.0.113.10:3888/v1", "model": "glm-5.3-flash"},
              "harness": "../self_iteration/gpqa_harness_gen0"},
  "parent": null,
  "promotion": {"mode": "after_final", "reference": "generation_harness", "metric": "accuracy", "min_delta": 0.0},
  "generations": 3,
  "on_not_promoted": "stop"
}
```

* `initial`: generation-0 Driver and optional harness. Choose one of two Driver forms: `model` (path + directory digest, loaded by a managed Driver service; mandatory for `driver_weights`) or `driver` (`base_url` + `model` of an external OpenAI-compatible endpoint, without `driver_service`). Placeholders `{self_model}`, `{self_model_sha256}`, `{self_driver_base_url}`, `{self_driver_model}`, `{self_harness}`, `{self_harness_scope}`, and `{self_harness_runtime}` expand across other sections of the run config (including `agent.driver`) to the current generation's inputs; the Agent's Driver must be the current generation's Driver.
  A legacy string `harness: "..."` is shorthand for `outer_rsi_agent` / `dsh`. A target-Agent harness must be written explicitly as `{"path": "...", "scope": "target_agent", "runtime": "<evaluator runtime>"}`. The platform records and verifies generational digests for this artifact, while its directory layout, container image, mounts, and startup command are validated by the selected benchmark's evaluator; for example, OSWorld's target runtime is `osworld`.
  A legacy string `harness: "..."` is shorthand for `outer_rsi_agent` / `dsh`. A target-Agent harness must be written explicitly as `{"path": "...", "scope": "target_agent", "runtime": "<evaluator runtime>"}`. The platform neither enumerates nor interprets target-runtime layouts; the chosen task evaluator must validate its artifact format, container image, mounts, and startup command, and should bind `{self_harness_runtime}` to its own `target_runtime` option.
* `generations`: maximum number of automatic generations within a single run (default `1`). When greater than `1`, the controller executes sequential generations under `<run_dir>/generations/gen<k>`, each running a complete Agent session with its own final evaluation and promotion check; generation `k+1` reloads the same configuration with generation `k` set as `parent`, deploying the promoted checkpoint on the managed Driver (the previous generation's deployment lease is released when that generation ends) or carrying forward the promoted harness. Only an `outer_rsi_agent` harness is installed into the new Agent's profile; a `target_agent` harness is handed to the task evaluator (`outer_rsi_agent` populates the new Agent's profile; `target_agent` is consumed by the task evaluator). By default, iteration stops as soon as a generation is not promoted or the limit is reached, recording per-generation outcomes and the stop reason in `<run_dir>/control/self_iteration/chain.json`. Multi-generation runs require an active promotion policy (`never` cannot span multiple generations) and do not support `--resume`.
* `on_not_promoted`: controls how the chain proceeds when a generation is not promoted. `stop` (default) halts immediately (`stop: not_promoted`); `continue_from_incumbent` continues by starting the next slot from the incumbent (the most recently promoted generation, or the initial seed generation if none has been promoted yet)—never from a rejected candidate—until `generations` slots are exhausted (`stop: max_generations`). Valid only with `after_final` promotion and `generations` > 1 (rejected when `mode` is `always` or `generations` == 1). Under this policy, `generations/gen<k>` represents a budget slot while generational lineage indices (`generation.index` and `depth` in `lineage.json`) advance only upon promotion: a retry shares the same generation index and parent as the rejected slot it replaces, promotion continues to compare against the incumbent (the `validation` target in `final`), and report targets remain excluded from promotion decisions. Each slot in `chain.json` records `parent`, `generation_index`, `promoted`, and `gain`, plus `continued_from_incumbent` on rejected slots where the chain continued; top-level `incumbent` identifies the best promoted generation so far. Promoted artifacts are reused in place without copying.
* `parent`: run directory of the preceding generation. Its `control/self_iteration/promotion.json` determines the current generation's input: if promoted, the promoted artifact is used (incrementing generation index by 1); otherwise the previous generation's input is inherited (`origin: inherited`). Promoted artifacts are re-verified against recorded digests and startup is rejected if tampered with. Multi-generation runs set `parent` automatically; to continue from a specific generation of a finished run, pass `--parent-run <run_id>[/generations/gen<k>]` to the launcher.
* `promotion.mode`: `never` records lineage only; `after_final` compares `metric` between `selected` and `reference` after the sealed final evaluation and pins the selected candidate to `<run_dir>/self_iteration/generation/<model|harness>` whenever the gain strictly exceeds `min_delta`; `always` promotes any completed, selected candidate (useful for validating generational plumbing) while still recording gain whenever `reference`/`metric` are configured.
* `promotion.direction`: `maximize` (default) or `minimize`. Recorded `gain` is always normalized so positive means better, allowing lower-is-better metrics (such as color delta) to express thresholds naturally via `min_delta`.
* `promotion.constraints`: declared selection constraints of the form `[{"metric", "direction", "max_worse"}]`. On every constrained metric, the selected candidate must not degrade relative to `reference` by more than `max_worse` (default `0`), or promotion is denied regardless of primary-metric gain; `promotion.json` logs each constraint's observed values and pass/fail status. For example, a safety task may optimize `safe_pass_count` as its primary metric while constraining `violation_count` not to increase. Missing constraint metrics in final evaluation raise an error rather than silently passing.
* `final.repeats`: evaluates every label in the final protocol **k** times (default `1`, identical to historical behavior). Each repeat is an independent sealed measurement with its own receipt directory (`<label>` for repeat 1, `<label>.repeat-<i>` for repeat `i`) and its own attempt ID, never overwriting or adopting results across repeats. Promotion decisions still read a single scalar per metric—**the mean across all k repeats**—while individual repeat values and dispersion are recorded alongside in `task_finalization.metric_repeats` and `metric_spread` (`mean`/`min`/`max`/`range`/`n`) so reports can present `mean +/- range`. Repeats apply **exclusively to the final protocol**; practice gating is unchanged. Distinguishing genuine harness improvements from evaluation noise is impossible from a single measurement, which is the entire motivation for repeats—hence dispersion sits beside the mean rather than inside it. If even one of the `k` repeats fails to complete, the declared protocol is unmet: finalization records `ok: false` while preserving all completed repeat receipts. When two labels name the exact same candidate **within the same repeat index**, it is still evaluated once (`same_candidate_as`); distinct repeat indices remain distinct measurements, and anti-cheat duplicate detection keys on `(label, repeat_index)`.
* Interaction between `promotion.require` and `final.repeats`: **required floors are checked against every repeat individually**. A floor asks not whether coverage was adequate on average, but whether *this specific measurement* was adequate—`(1.0 + 1.0 + 0.5) / 3 = 0.83` clears a `0.75` threshold on average even though the `0.5` repeat failed to measure enough tasks. Consequently, if **any single repeat** on either arm falls below a required floor, that round is ruled **invalid** (not promoted) rather than "worse"; `reason` identifies which repeat failed, and `require` in `promotion.json` records `checked_repeats`.
* `promotion.require`: absolute qualification floors determining **whether a round is valid to compare at all**, formatted as `[{"metric", "min"}]`. Whereas constraints ask "how much worse is the candidate than the reference?", floors ask "did this round measure enough signal to support a valid comparison?": **both** `selected` and `reference` arms must meet every floor, and if either arm falls short, promotion is denied with `reason` set to `arm below required floor: <arm> <metric> <value> below <floor>`—explicitly distinguished from `did not exceed`, because an under-measured round is not an inferior candidate and must not be read as a lost comparison. `promotion.json` records both arms' values and satisfaction status for each floor under `require`. For example, CUA evaluations require `scored_task_rate >= 0.75` so a round where half the tasks failed to score does not have its penalized mean misinterpreted as capability. Declaring `require` requires declaring `reference` as well (since floors inspect both arms), and missing floor metrics in final evaluation raise an error. When `require` is omitted, behavior is identical to prior releases.

Runtime records: `control/self_iteration/lineage.json` (current generation, parent, depth) and `promotion.json` (decision and rationale); trajectory logs emit `self_iteration_generation`, `self_iteration_driver_attached`, and `self_iteration_promotion`. A managed Driver must verify that it loaded the current generation's weights (`served_model().weight_dir` check) and mark both `served` and `harness attached` in `GenerationRegistry`.

Driver wiring for harness evaluation sessions: use plugin option `service` when backed by a managed model, or specify `driver` and `driver_transport` (`budgeted_proxy`) in plugin options for external endpoints. Each evaluation spins up a budget-metered proxy on the Host; evaluation sessions receive only ephemeral proxy credentials that expire as soon as the evaluation closes (delivered via file, never via `argv`), ensuring upstream API keys never leave the Host.

Examples: `examples/run_configs/self_weights_gpqa.json` (research configuration), `self_weights_gpqa_chain.json` (chain verification with pre-staged single-round data and `always` promotion), `self_harness_gpqa.json` (external Driver), as well as OSWorld's `self_osworld_harness_smoke.json` (inner target-Agent harness) and `self_outer_osworld_harness_smoke.json` (outer DSH harness); see `examples/self_iteration/README.md` for details.

### Fixed Boundary of Target Harnesses

A single benchmark run fixes one target harness condition: evaluating behavioral artifacts for a single runtime across the same task set, VM/container image, model protocol, budget, and scoring rules. Allowing candidates to switch runtimes mid-run turns the comparison into "target-Agent architecture search," which requires freezing the complete environment of every candidate runtime rather than treating score deltas as ordinary harness improvements. The OSWorld package currently fixes `target_agent/osworld`: its inner RSI modifies the target Agent's visual policy, whereas its outer RSI modifies how DSH guides a fresh downstream builder to produce that visual policy. Both are forms of harness RSI rather than separate workspace RSI subjects.
Additional examples include `self_harness_gpqa.json` (external Driver) and `self_openclaw_wildclawbench_smoke.json` (OpenClaw target-Agent harness); see `examples/self_iteration/README.md`.

### Switchable Boundary of Target Harnesses

A single WildClawBench run fixes one **target harness condition**: launching OpenClaw, Codex CLI, Claude Code, or Hermes Agent through its corresponding container image and adapter under identical tasks and scoring protocols. Doing so compares distinct Agent scaffoldings on the same task suite; allowing candidates to swap runtimes freely within a single run constitutes "target-Agent architecture search," requiring each runtime's container image, model protocol, budget, and scoring conditions to be frozen together rather than treating results as simple incremental comparisons on a single harness workspace.

In the current repository, the `wildclawbench_openclaw` package implements and validates only the OpenClaw adapter and explicitly rejects `target_runtime != openclaw`. Upstream WildClawBench also publishes Codex CLI, Claude Code, and Hermes Agent images; integrating them should add dedicated task-evaluator adapters (or explicit runtime branches within a shared adapter) rather than disguising an OpenClaw workspace as another runtime. The platform layer preserves runtime identity and generational digests without turning OpenClaw into a separate RSI dimension.

### Same-Session Harness Surface Pickup

`CliHarnessGlue.run_turn` re-enumerates `harness/<id>/` from disk on every turn, so edits made by the Agent to that tree during a session take effect on the very next turn without restarting the adapter. If an engine binary is missing, the turn immediately reports `<engine> engine is not installed` rather than returning a surface-only diagnostic reply. Unit tests use the test double in `tests/harness_double.py`, which is not part of the production package.

### Default Execution = Harness Session

`build_executor` and `KernelCycleImprover` default to `HarnessExecutor` and require an explicit harness selection (via parameter or `RSI_HARNESS`). `RSI_AGENT_GATE` is injected into the harness session so the Agent runs `multivac-rsi lease|wait|connect|release` directly, with platform skills seeded into the `dsh` / `codex` / `opencode` / `pi` surfaces. `ConnectCliExecutor` is used only when `RSI_EXECUTE_MODE=connect-cli`. See `docs/RSI_CORE.md` (Execute section) and `docs/AGENT_CLI.md`.
