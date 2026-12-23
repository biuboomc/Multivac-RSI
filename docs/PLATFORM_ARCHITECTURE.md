# Platform Architecture

This page defines the division of responsibilities in `r1` of Multivac-RSI: who owns what, where boundaries are drawn, and what enters via registration versus configuration.
For the entry points of the three registration classes, see [Three Registration Classes](REGISTRATIONS.md); for the six positions of the `Unified Loop`, see
[Improvement Loop Positions](IMPROVEMENT_LOOP_STEPS.md); for what remains unproven, see
[r1 Release Notes](RELEASE_NOTES.md).

## In Short

**The Agent owns the research; the Host owns the boundaries.** The Agent decides what to modify, what compute to request, when to evaluate,
what to try in the next round, and which candidate to submit as its final choice. The Host provides no research planner and never picks candidates on the Agent's behalf; instead, it enforces
role permissions, budgets and deadlines, lease policies, pinned evaluation protocols, credential isolation, and trajectory auditing.

**Three registration classes; everything else is configuration.** Onboarding a compute substrate is a device registration, adapting an external library is a library registration,
and providing an algorithmic object that occupies a loop position is an algorithm registration. Everything else a user writes — task packages,
run configs, and machine-local site configs — is configuration.

## What This Diagram Shows

The diagram separates three things that are frequently conflated: **the model driving the Agent (Driver)**, **the Agent's runtime
(Harness)**, and **the target model being trained and evaluated**. All three are configured independently.

```mermaid
flowchart LR
    U["Human objective"] --> P["Task package<br/>data · checker · split · stopping policy · feedback granularity"]
    RCFG["Run config<br/>plugin selection · budget · Agent · loop structure"] --> H
    SCFG["Site config (one per machine, outside all checkouts)<br/>directories · gateways · registries · credential files"] --> H
    P --> H

    subgraph CONTROL["Host Control Plane: immutable to the Agent"]
        H["Host<br/>initializes once and freezes task authority"]
        B["Budget + Ledger<br/>budgets · leases · recovery"]
        G["PolicyGateway + Secrets<br/>role permissions · credential injection"]
        M["Monitor + TrajectoryJournal<br/>method admission · evidence · trajectories"]
        AG["AgentGate (Unified Gate)<br/>sole entry point for Agent processes"]
        EB["EvalBroker<br/>private evaluation data stays on Host"]
        GR["GenerationRegistry<br/>target generation state"]
        H --> B
        H --> G
        H --> M
        H --> AG
        H --> EB
        H --> GR
        G --> AG
        M -.audits gate / submit / rounds.-> AG
        M -.verifies methods and evidence.-> EB
    end

    subgraph AGENT["Agent Execution Plane: iterable workspace"]
        D["Driver<br/>any OpenAI/Responses/Anthropic-compatible service, or a platform-managed local model"]
        R["Harness engine<br/>claude-code · codex · dsh · opencode · pi"]
        C["AgentContext<br/>task view · leases · training · inference · feedback"]
        W["Agent workspace<br/>samples · solver · training config · candidate refs"]
        D --> R
        R --> C
        C --> W
        W --> R
    end

    AG --> C
    C -.permitted aggregate / per_task / none feedback.-> EB
    C -->|requests TRAIN / INFER / DEPLOY| AG

    subgraph LOOP["Unified Loop: three blocks, six positions; unpopulated positions belong to the Agent"]
        OB["observe fill"]
        O2C["observe→change"]
        CH["change fill<br/>produces a candidate without presuming improvement"]
        C2E["change→experiment"]
        EX["experiment fill<br/>framework evaluates the candidate itself"]
        E2O["experiment→observe<br/>closes the cycle"]
        OB --> O2C --> CH --> C2E --> EX --> E2O --> OB
    end
    W --> OB
    C --> CH
    CH --> AG

    subgraph TARGET["Target Model Compute Plane: task package owns semantics, Host owns boundaries"]
        L1["TRAIN lease"]
        L2["INFER / SOLVER lease"]
        L3["DEPLOY lease"]
        A["Immutable candidate<br/>SHA-256 · provenance"]
        T["target generation<br/>the model being trained, not the Agent's Driver"]
        L1 --> A --> L3 --> T
        L2 --> A
    end
    AG --> L1
    AG --> L2
    AG --> L3

    subgraph DEV["Compute Devices (SCP-Lab profile)"]
        DV["Only one device class: compute_backend<br/>local · docker · rjob · device-registered backends"]
    end
    L1 --> DV
    L2 --> DV
    L3 --> DV

    subgraph EVAL["Host-Only Evaluation Plane"]
        EV["Zero, one, or multiple evaluation profiles<br/>hidden data stays on Host"]
        PR["Feedback projection<br/>projects only the granularity permitted by task declaration"]
        EV --> PR
    end
    T --> EV
    A --> EV
    EV --> EB --> PR --> OB

    subgraph OUTSIDE["The One Position Outside the Platform"]
        HD["Human-executed position<br/>emits request · waits until deadline · records returned/declined/unreturned"]
    end
    E2O -.when executed by a human.-> HD
    HD -.provenance-tagged result.-> OB

    subgraph STOP["Stopping Enforced by Host"]
        Q{"rounds / wall time / score / budget"}
        Z["Pinned final evaluation · reclaim leases · write report"]
        Q -->|stop| Z
    end
    B -.enforces budget and deadlines.-> Q
    E2O --> Q
    Z --> H
```

## Boundary Details

### Host Side

- **AgentGate** (`Unified Gate`) is the sole channel through which an Agent process can interact with the platform. Every request traverses
  `AgentGate → PolicyGateway` and reaches a compute device only after it has been authorized, metered, and recorded in the ledger.
- **PolicyGateway** is the single policy decision point. It compares the resolved policy against the capabilities truthfully declared by the backend;
  if a requirement cannot be satisfied, it **rejects** the request and never silently degrades.
- **EvalBroker** holds private evaluation data on the Host side and projects results back to the Agent at the granularity declared by the task:
  `aggregate` (a single scalar summary), `per_task` (one row per instance), or `none`
  (`multivac_rsi.eval_config.FEEDBACKS`).
- **Monitor and TrajectoryJournal** observe everything happening across the control plane in read-only fashion without ever writing hidden gold labels or per-item answers into
  the Agent's workspace.
- **Budget / Ledger** enforces budgets and deadlines while supporting checkpoint resumption and branching from recorded nodes.

### Compute Devices

Each compute backend is modeled as a device, wrapped as an SCP-Lab device with a uniform device descriptor,
state machine, execution log, and error codes; execution records are written to `<run_dir>/compute_device.jsonl`.
**Today there is only one device class** (`compute_backend`, `src/multivac_rsi/compute/scp_profile.py`);
by design, this layer can also describe laboratory instruments, robotic arms, or simulators, but a second device class has never been integrated
and that generality has not been validated by any run.

### The Loop

The `Unified Loop` comprises three blocks (`observe` / `change` / `experiment`) and six definable positions (three block fills and three inter-block transitions).
The middle block is named **change** rather than `improve`: what it produces is a **candidate**, and whether that candidate constitutes an improvement is unknown until
`experiment` completes.

**Freedom is the absence of an operation.** When a position has no registered operation, the runner schedules no step there and leaves that position to
the Agent; leaving all six positions empty is today's default behavior, not a special mode to be toggled on. **`newloop` is
recursion**: a `newloop` operation runs another full cycle whose object of observation is the trajectory and outcome of the inner loop below it.

`experiment` is a `FRAMEWORK_OWNED_POSITION`: when no operation sits there, candidate evaluation is performed by the framework itself.
This leaves two documented gaps (that evaluation is not attributed to any executor actor, and its step ID collides with the overridden
position); see item 4 in [Known Issues](KNOWN_ISSUES.md).

### Layering Is Not a Platform Tier

Layering is a registered algorithmic object under `multivac_rsi.loop_operations`, not a structural component of the platform architecture;
`layers.py` has been retired. The only file in the architecture that exists specifically for layering is
`src/multivac_rsi/layer_link.py`, because **each layer in a layer stack runs as its own OS process**: declarations recurse,
execution does not flatten into a single process, and something must bridge that cross-process boundary. See [Multilayer RSI](MULTILAYER_RSI.md).

### Driver, Harness, and Target Model Are Three Distinct Things

- **Driver** is solely responsible for generating the Agent's actions. It may be any service speaking Chat Completions, Responses, or
  Anthropic Messages, or a local model deployed and managed by the platform — the contract for the latter
  (`src/multivac_rsi/driver_services/contract.py`) is independent of any serving library, and adding another serving backend takes
  one additional entry in `multivac_rsi.driver_services`. Driver requests pass through the control-side metering proxy so token usage is charged against the run budget.
- **Harness engine** manages sessions, tools, workspaces, and multi-turn context; it is not the model being trained. Engine names are
  uniquely declared in `BUILTIN_ENGINES` inside `src/multivac_rsi/harness_engine.py`,
  and the entry-point group `multivac_rsi.harness_engines` is strictly additive — for the rationale, see
  [Three Registration Classes](REGISTRATIONS.md#why-harness-engines-are-declared-in-code-while-the-entry-point-group-is-additive).
- **Target model** flows through `TRAIN → candidate freeze → DEPLOY → evaluation`, and its `serve_url` never automatically
  becomes the Agent's Driver.

### The One Position Outside the Platform

A position in the loop may be executed by a **human**: the platform writes the request as a JSON file into a directory readable by a human operator or external system,
waits until a configurable deadline, and records the outcome as `returned`, `declined`, or
`unreturned` (`src/multivac_rsi/human_step.py`). An experiment deployed in the physical world takes this
form — the platform decides neither when it returns nor whether what it reports is truthful, and its cost is paid in the real world
rather than in GPU-seconds. Returned figures carry an explicit provenance tag so they can never be confused with measurements sealed by the platform itself.
For the end-to-end path where a human uses Multivac-RSI as their own harness, see
[Driving the Loop from a Single Instruction](DSH_INSTRUCTION_PATH.md).

**The three executor values are not exhaustive**: when the platform evaluates a candidate itself, the actor is neither `agent`, nor `plugin`,
nor `human` — no enum value exists for it. This is the flip side of the `experiment` gap noted above, and it remains open.
