# Run Nodes: Resuming from Recorded Nodes of Prior Runs

Date: 2026-10-22. Code: `src/multivac_rsi/run_nodes.py`.

## Goal

A new run does not need to repeat preparation from scratch: if an earlier run has already executed the same configuration, the new run can continue from a node recorded by that prior run. The requirement is outcome equivalence: after the node, a run resumed from a node observes the exact same state as a run executed straight through from the beginning (reference evaluation results, accounted usage, and elapsed wall-clock time).

Arbitrary pause-and-resume at any point in time is not supported. Recording occurs only at a small number of well-defined checkpoints where everything downstream depends on is already sealed evidence.

## Phase A: The `startup` Node

Position: the worker is bound, the `baseline_before_agent` reference evaluation has completed, and the Agent has not yet started. This is the first checkpoint immediately following the most expensive preparation steps in a run (for example, the AIME26 baseline: serving a model and executing a full Harbor evaluation).

Recorded contents (`<run_dir>/control/nodes/startup/`):

| File | Contents |
| --- | --- |
| `node.json` | Identity (configuration, task authority, evaluation fingerprint, Agent starting materials, platform snapshot), reference attempt and candidate digests, phase wall-clock duration, usage rows accounted within the phase, evidence file digests, and parent node; sealed as a whole with a SHA-256 digest |
| `references/<rid>/backend_state.json`, `receipt.json` | Backend state and receipt for each completed reference evaluation |

A node is not recorded—and only a `run_node_skipped` entry is written to the trajectory while the run itself continues normally—under any of the following conditions:

- The evaluation plugin cannot adopt references (`evaluation_cannot_adopt`);
- No completed reference evaluation exists (`no_completed_reference`);
- Leases other than the Agent worker remain held (`leases_held`);
- Available volume space is below `storage.min_free_bytes` (`storage_floor`);
- Unfinished token requests remain open (`open_token_requests`);
- Node evidence exceeds `nodes.max_node_bytes` (`node_bytes_cap`).

## Starting from a Node (`fork`)

The new run replays the deterministic parts of startup (staging Agent materials, binding the worker, freezing the reference) and adopts the expensive parts recorded in the node:

1. Adopts the completed reference evaluation: the attempt ID, metrics, and receipt match the original run, so Agent queries against the reference receive the exact same responses as in a straight-through run;
2. Inherits usage accounted during the phase (leases, LLM calls, child runs), writing `inherited:` references into the new run's ledger so that remaining budget matches a straight-through run;
3. Inherits phase wall-clock time: the budget start timestamp, evaluation broker elapsed time, and Agent session deadline are all advanced by the node's phase duration.

Before adoption, every item below is verified; any mismatch rejects adoption before allocating any compute resources:

- Node seal and evidence file digests;
- The source run is neither the current run itself nor a self-iteration / child run;
- Normalized configurations match (only `run_dir`, `agent.session_id`, `worker.runtime_source_root`, `nodes`, `fork`, and `storage` may differ, with occurrences of the run directory and run ID inside values treated as placeholders); furthermore, the source run's configuration must not have changed after the node was recorded;
- Platform snapshots match (identical snapshot path for the same commit), unless `fork.allow_platform_change` is enabled;
- Task authority fingerprints match;
- Agent starting material (`agent_stage`) digests match;
- Reference frozen-candidate digests match, evaluation targets match, and receipts pass evaluation backend validation.

A forked run also records its own `startup` node (with `parent` pointing to the source node, carrying forward inherited usage and phase duration), allowing subsequent runs to fork from a fork.

## Configuration

```json
"task_setup": {"options": {"baseline_before_agent": true}},
"nodes": {"record": ["startup"], "keep": {"startup": true, "latest": 2}, "max_node_bytes": 2147483648},
"fork": {"source_run": "../rsibench-aime26-a", "node": "startup", "allow_platform_change": false}
```

- `nodes` and `fork` apply only to `compute_worker` runs; `fork` requires task startup to support `before_agent` and the evaluation plugin to declare `supports_reference_adoption` (currently: Harbor).
- `examples/config_fragments/startup_node.json` enables `baseline_before_agent` and records the `startup` node. Both the source run and the fork must apply this fragment (since configurations must match).
- `nodes.keep`: retains the `startup` node plus the `latest` most recent other nodes; pinned nodes are never pruned (`python -m multivac_rsi.storage pin RUN --node startup`).

Launch commands:

```bash
# Source run: record the startup node
python scripts/launch_example.py \
    rsibench_aime26_configured RUN_A --patch startup_node
# New run: start from RUN_A's startup node
python scripts/launch_example.py \
    rsibench_aime26_configured RUN_B --patch startup_node --from-node RUN_A
```

## Behavioral Changes

Agent session duration for `agent_cpu` is measured starting from worker `READY`: post-`READY` startup work (including the `baseline_before_agent` evaluation, or the phase duration inherited via `fork`) counts toward `agent.timeout_s`. Both `RSI_SESSION_DEADLINE_AT` and the session `exec` timeout use the same remaining value.

## Not Yet Implemented

- Phase B: Agent turn-boundary nodes (requires packaging worker-local state and enforcing a token-request quiescence point);
- Size cap on worker-local state archives (needed only in Phase B);
- Live-environment launch validation (requires GPU and sandbox quota; pending confirmation before execution).
