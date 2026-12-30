# Multilayer RSI (Layered Stack)

A multilayer stack runs over a **single trajectory** of a base task, with exactly one Agent per layer:

```
L3 run (Agent) ─┐
L2 run (Agent) ─┤ Each layer is the sole child run of the layer above (children/<id>/run)
L1 run (Agent) ─┤ Lk improves L(k-1)'s harness (AGENTS.md + skills/*.md)
L0 run (Agent: GPQA data generation -> train MiniCPM -> submit evaluation)
```

* **Only L0 is evaluated.** One round at L0 equals one evaluated submission (`eval.submit_attempt` /
  `train.submit` / `train.evaluate`), with scores taken from `submit` events in L0's
  `monitor_trajectory.jsonl`. Upper layers have no evaluation of their own; their evaluation target
  rejects all requests.
* **The unit of observation is one L0 round.** When L0 completes a round, its runner pauses (holds)
  at the end of that turn and propagates the round boundary up the stack. Activated layers then act
  **top-down**: each activated layer inspects L0's scores and trajectory since its own previous
  modification, updates the next lower layer's harness or passes, and releases the layer below. L0
  begins its next round carrying L1's decision. Unactivated layers release immediately.
* **Noise attribution is left to upper-layer Agents.** The platform performs no statistical
  significance filtering; the briefing presents per-round scores and per-layer history, leaving
  credit assignment to the Agent.
* During a hold, L0's gateway refuses requests to start a new round (error code `layer_review`);
  observation operations such as `eval.wait` proceed normally.

### Did an L2 edit help?

With the default `accepted="base"`, suppose L2 edits L1's `AGENTS.md` and the next L0 score goes up. That score belongs to L0. By default, `propagate_up` also changes the harness used by L2 and higher layers.

To isolate the effect on L1, set `propagate_up` to `false` in both runs and start from the same L0 harness and history. Give the original and revised L1 the same budget to make further edits, have L2 and higher layers pass on subsequent rounds, and compare the resulting L0 harnesses on fresh cases. A single trajectory cannot supply both runs.

This is the distinction between editing an artifact and editing the procedure that revises it ([Multivac-RSI, Section 5](https://arxiv.org/pdf/2612.39353#page=15)). [Wang et al., Section 6.3](https://wkqdzkd.github.io/Awesome-Reliable-Self-Evolving-Agents/Diving_into_Reliable_Self-Evolving_Agents_A_Survey.pdf#page=45) discuss the controls for this comparison.

## Layering Is Not a Platform Component

Layering is **a registered algorithm object** in `multivac_rsi.loop_operations`
(`src/multivac_rsi/loop_operations/layer.py`), selected, resolved, invoked, and accounted for in the
exact same way as operations bundled in a task package. `layers.py` has been retired: its standalone
coordinator, dedicated entry-point group, and no-op evaluation entry did not describe a platform
capability—they described one particular method for improving something, which is precisely what an
algorithm is. `multivac_rsi.loop_structure` already defines what a layer is: **an operation spanning
an entire loop iteration whose interior is another loop (`newloop`)**, so it requires no dedicated
platform machinery. `declare()` simply renders that statement into a `LoopStructure`: an upper layer
`Lk` is a `newloop` filling `change` (spanning both `change` and `experiment`—from the upper layer's
perspective, running the lower layer *is* the modification and experiment), paired with an operation
on the `experiment` -> `observe` transition (where the round boundary connects).

All that remains in the platform core is `src/multivac_rsi/layer_link.py`, for a single reason:
**each layer in a layer stack runs as its own OS process.** `L(k-1)` is a child run with its own
Agent, its own Unified Gate (`Agent Gate`), and its own evaluation session; `Lk`'s runner cannot step
into `L(k-1)`'s loop positions because another Agent is actively stepping through them in another
process. Consequently, **declaration recurses, whereas execution does not flatten into a single
pass**: on `Lk`'s side, the innermost loop is an empty structure whose iteration executes nothing—by
design rather than as a stub. What `Lk` actually receives are the lower layer's rounds and outcome
(`lower_rounds`, `lower_result`), declared in the structure's `available` set because they are names
already in hand when the iteration begins. `layer_link` implements that cross-process bridge itself:
holding and releasing boundaries over the child control socket, installing harnesses into the
workspace bound to the lower Agent, and brokering SSH access into the lower layer's leases. Those are
device and lease concerns, not algorithmic ones.

## The Mechanism Works; Performance Gains Are Unproven

Live runs confirm that the layer stack launches as declared, activates top-down at round boundaries,
and rewrites the lower layer's harness so that the subsequent round reads the updated version.
**Whether layering yields a performance gain is a separate question, and it has not been proven**:
across the entire platform, only one task has undergone a paired comparison (with four valid seeds in
total), where layering's advantage over its paired control was roughly one-fifth of single-arm
seed-to-seed noise—and on that task, the arm that won on the gate lost on the held-out split. For the
exact numbers, algorithms, and verification procedure, see item 1 of the
[r1 Release Notes](RELEASE_NOTES.md). The remainder of this page documents the mechanism; do not read
it as a claim of empirical efficacy.

## Activation (Configurable per Layer)

`layers[k-1].activation` determines at which round boundaries `Lk` acts:

| Plugin | Options | Meaning |
|---|---|---|
| `schedule` (default) | `first_round` (`1`), `every` (`1`), `max_activations` | Act every `every` rounds starting at `first_round` |
| `stalled` | `patience`, `first_round`, `min_gap` | Act when the most recent `patience` rounds have not exceeded the prior best score |

Custom conditions: register a class under the entry-point group `multivac_rsi.layer_activations`
implementing `active(state) -> bool`, where `state` contains `round`, `rounds` (per-round scores),
`activations`, and `last_activation_round`. This entry-point group is **the layer algorithm's own**
extension point, not a platform-level one: the platform's `pyproject.toml` has never declared it and
still does not. The layer algorithm itself is an algorithm object registered under
`multivac_rsi.loop_operations` (`multivac_rsi.loop_operations.layer`), and the fields in `layers[k-1]`
are simply the options it carries in its declaration—`declare()` is the single translation boundary
between configuration and `LoopStructure`.

Additional per-layer limits include `max_turns_per_activation` (default `40`; exceeding it triggers an
automatic `pass`) and `activation_timeout_s` (default `21600` seconds).

## Decisions, Versioning, and Rollback

Every upper-layer Agent activation concludes with one decision command:

| Command | Effect |
|---|---|
| `multivac-rsi layer commit -m ...` | Install `layer/aNNN/lower_harness/` into the next lower layer as a new version |
| `multivac-rsi layer commit-loop -m ... --loop <file>` | When the lower layer is a **configured loop**, install a new loop structure into it (`--loop-from-inventory <key>` selects an existing structure from `.rsi/inventory.json`) |
| `multivac-rsi layer pass -m ...` | Keep the next lower layer's current harness unchanged |
| `multivac-rsi layer revert vNNN -m ...` | Re-install an earlier version as a new version |

Each layer's harness deliveries to the layer below form an append-only version sequence (`v000` is the
initial version), recorded under `<run_dir>/control/layer/versions/` and mirrored into the workspace
at `layer/versions/`. Versions are installed only while the next lower layer is held; failed
installations are never recorded in the version log. The full text of the newly installed harness is
delivered alongside the release notification to the lower-layer Agent (because DSH does not re-read
`AGENTS.md` mid-session).

Observation commands: `multivac-rsi layer status|history|trajectory|trace|files|read` (pass `--layer N`
to inspect deeper layers), and—when permitted—`multivac-rsi layer ssh <lease> -- <cmd>` to enter a
lease owned by the next lower layer (brokered through the lower layer's control socket so private keys
never enter the workspace). Once the base task finishes, each upper layer receives one final top-down
retrospective activation to write `layer/RETROSPECTIVE.md` and `pass`.

## Upward Propagation (`propagate_up`)

When enabled (the default), any modification `Lk` commits to `L(k-1)` (where `L(k-1)` is itself an
upper layer) simultaneously becomes the harness for `Lk` and all layers above it: all upper layers
share a single common harness. L0's task harness never propagates upward. In its next briefing, each
upper layer sees which layer modified its harness and at which round. When disabled, each layer's
harness remains independent.

## Configuration (`layer` Is Registered under Task Evaluations, yet Evaluates Nothing)

Every layer-stack configuration has historically set `evaluation.plugin = "layer"`, so that name must
continue to resolve. Its registered role in `multivac_rsi.task_evaluations` is `selection`—**it never
scores anything**: instead, it delegates the stack declaration to the registered algorithm object
(`multivac_rsi.loop_operations.layer`) and registers an evaluation target that rejects every request,
because the base task's rounds are the sole evaluation for the entire stack. The role is declared
directly on the entry point itself so that readers do not mistake `layer` for a scorer.

```json
"evaluation": {"plugin": "layer", "options": {
  "base_config": "{config_dir}/layered_gpqa_base.json",
  "base_patch": ["{config_dir}/../config_fragments/framework_images_vllm_minicpm.json",
                 "{config_dir}/../config_fragments/inference_vllm_minicpm.json",
                 "{config_dir}/../config_fragments/gpqa_access_infer_setup.json",
                 {"task_setup": {"options": {"overrides": {"stop": {"mode": "attempts", "min_attempts": 20, "max_attempts": 20}}}}}],
  "layer_harness": "{config_dir}/../multilayer/layer/harness",
  "layers": [
    {"activation": {"plugin": "schedule", "options": {"first_round": 1, "every": 1}}},
    {"activation": {"plugin": "schedule", "options": {"first_round": 2, "every": 2}}},
    {"activation": {"plugin": "schedule", "options": {"first_round": 3, "every": 3}}}
  ],
  "propagate_up": true, "lower_ssh": true, "final_review": true,
  "budget": {"wall_s": 604800, "gpu_s": 250000, "lease_count": 300},
  "limits": {"timeout_s": 691200, "stop_grace_s": 900}
}}
```

`accepted` declares **which layer defines the acceptance criterion—and that layer is numbered `L0`**:
`"base"` (the default) designates the base task run, whereas `"top"` designates the topmost layer.
When `accepted` is `"top"`, layer numbering shifts uniformly so that the topmost layer is `L0`, the
run immediately below it is **`L-1`**, the next is `L-2`, and so on. Stack height itself does not
change—`index` (`= len(layers)`) remains the absolute layer index, and the `layers` array is still
indexed by absolute position (errors from `lower_object` report absolute indices); only the zero point
shifts, along with the **names** anchored to that zero point: how briefings refer to lower layers,
decision and object IDs, `author`, and `produced_by`. Under the default `accepted="base"`,
`level == index`, so existing configurations and ledger identity strings remain byte-for-byte
unchanged.

The two zero points exist because they deliver fundamentally different artifacts. A stack with
`accepted="base"` delivers the base task's held-out metric, with upper layers serving as machinery to
produce it; the acceptance verdict is therefore the lower run's sealed `task_finalization.ok`
(recursing to the innermost run for nested stacks). A stack with `accepted="top"` delivers **that top
layer's own artifact**—the harness or loop structure it committed—so the verdict is simply whether the
run immediately below it reached a terminal state; whatever that lower run sealed is recorded under
`lower` and `base` for reference, without determining acceptance. That is the meaning of the negative
index: `L-1` is an instrument of the measurement, not the object being measured.

`layers` lists upper layers in ascending order starting from `L1`; the top run itself is
`L{len(layers)}`. Its immediate child run uses **the same configuration** with one fewer entry
(the controller reloads with its own overlay and truncates `layers`), continuing recursively until
`L1` launches `base_config`. `base_patch` is an ordered list of merge patches applied to the base
configuration; each element is either an inline JSON object or the absolute path to a patch file (such
as an access preset; see [RUN_ACCESS_POLICY.md](RUN_ACCESS_POLICY.md)), read and recorded at launch.
`layer_harness` specifies the initial harness for all upper layers; L0's initial harness comes from
`agent.harness_profile` in `base_config`. `budget` carves out the resource allocation passed to the
next lower layer, and `limits` sets the timeout and stop-grace period for that lower run. Any fields
omitted from `budget` inherit defaults from the lower layer's task package, so increasing the round
count requires scaling `lease_count` proportionally: GPQA consumes roughly 4 leases per round
(training, evaluation, and inference probing), so the task-package default of `50` suffices for only
about 12 rounds. When a lease request is refused, failed training or inference service responses carry
`compute_refused` (e.g., `budget`) alongside the refusal reason.

When the driver model endpoint is temporarily unavailable (for example, an overloaded gateway
returning HTTP 503), the session backs off and retries according to `RSI_DRIVER_RETRIES` and
`RSI_DRIVER_RETRY_BACKOFF_CAP_S`, resetting the retry counter after any successful turn. The example
configuration sets 60 retries with a 300-second per-wait cap, tolerating roughly 2.5 hours of
continuous outage; the defaults (10 retries, 60-second cap) cover only about 5 minutes. When a worker
polling evaluation progress (`eval.status`) loses its connection to the Host or times out before
receiving a reply, it retries up to `RSI_GATE_STATUS_RETRIES` times (default `0`; set to `20` in the
example), waiting `RSI_GATE_STATUS_BACKOFF_S` (default `5` seconds) multiplied by the attempt number,
capped at `60` seconds per attempt; because `eval.status` is purely read-only, retries mutate no
state, and explicit Host rejections are never retried. The launcher binds `base_config` as an inline
configuration while leaving placeholders such as `{run_dir}` for the L0 run to expand on its own.

## Examples

| Configuration | Description |
|---|---|
| `layered_gpqa_base.json` | L0: GPQA weights task (data generation, MiniCPM training, evaluation) |
| `layered_gpqa.json` | Four-layer stack (`L0` + `L1..L3`); L0 uses the three GPQA access fragments over 20 rounds; L1 acts every round, L2 every 2 rounds, L3 every 3 rounds |
| `layered2_loop_epfl_lut6_synthesis.json` | Two-layer stack (`L0` + `L1`); L0 runs a configured Unified Loop on EPFL LUT-6, and L1 can replace that loop's structure each round; CPU-only |
| `layered2_loop_epfl_lut6_synthesis_accepted_top.json` | The same two-layer stack with `accepted: "top"`: the upper layer is `L0`, the loop run below it is **`L-1`**, and acceptance evaluates the upper layer's own deliverable |

Upper layers share the meta task package `examples/task_packages/rsi_layer`, with their initial
harness located at `examples/multilayer/layer/harness`.

```bash
python scripts/launch_example.py layered_gpqa <run_id>   # uses the local machine's site configuration by default
```

Run artifacts: per-layer `control/layer/{history.json,activations.jsonl,versions/}` and workspace
`layer/{history.json,aNNN/,versions/,NOTES.md,RETROSPECTIVE.md}`; the next lower layer resides under
`children/<id>/run`.
