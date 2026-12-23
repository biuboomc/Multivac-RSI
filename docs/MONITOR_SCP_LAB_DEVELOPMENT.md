# Monitor and the SCP-Lab Compute Specialization: Current Development Goals

> Subsequent user scope adjustment: the current iteration delivers only the Monitor console and external evaluation curves. The SCP-Lab compute protocol refactoring has been assigned to another developer; the protocol sections below remain here strictly for cross-workstream coordination rather than active implementation in this iteration. Monitor reads observational artifacts independently and does not require modifying compute interfaces first. For current console capabilities and startup instructions, see [Monitor Console Guide](MONITOR_CONSOLE.md).

User directive on 2026-10-16: take GitHub `main` as the development baseline, focus subsequent development on Monitor, and unify the public compute backend protocol as a domain specialization of SCP-Lab. This document supersedes the 2026-10-13 survey recommendation to "only add an optional SCP-Lab adapter."

## Baseline and Boundaries

- Baseline commit: GitHub `main` at `bcee53b9a97e57b0082f4427f393d7e451e796c1`.
- Active branch: `dev/monitor-console-20261016`.
- Local uncommitted daemon code, identity-launch changes, conformance tests, and the user's `uv.lock` remain preserved in place; they are neither accepted capabilities on GitHub `main` nor automatically folded into this Monitor iteration.
- Recent CI failures on GitHub `main` still need resolution—particularly mismatches between recovery receipts and budget accounting evidence. New capabilities must ship with independent verification checks; historical live runs cannot substitute for regression testing on new code.
- The agent owns research planning, code/artifact modification, reruns, candidate selection, and stopping decisions; Monitor observes and audits, while backends execute authorized operations. Shared platform layers never branch on task, model, library, or cluster names.

## Monitor Acceptance Goals

1. Complete raw trajectories and summaries exist as distinct views. Raw trajectories preserve the exact messages, tool requests/results, and execution/evaluation evidence emitted by the Harness without being overwritten by summaries; internal model reasoning not exposed by the Harness is never fabricated.
2. Raw archival records are separated from structured events. Structured events carry stable identities and provenance references linking `run`, `worker`, research layer, session/resume episode, `attempt`, `operation`, `candidate`, `evaluation`, and `artifact`; missing fields remain explicitly unknown.
3. Summaries are regenerable with configurable fields, granularity, and summarizer implementations; every summary retains references back to its underlying raw events, and model-generated prose never replaces authoritative execution state.
4. Read-only query and incremental tailing APIs are frontend-agnostic, supporting single-run drill-down, multi-run overview, and round-by-round comparison. UIs consume these read APIs so frontend placement and rendering implementations remain swappable.
5. In-progress runs expose live progress, outcomes, failures, and resource states, distinguishing queued, running, observation-failed, outcome-unknown, terminal, and resource-released states explicitly.
6. Subsequent phases add trajectory replay scopes, consumer cursors, and parent-child research-layer linkage so N-layer Multivac-RSI runs can consume bounded raw slices or summaries. Replaying trajectories never triggers duplicate training or evaluation requests; real N-layer closed-loop runs are accepted separately.
7. Redacted external export is deferred as a non-priority for now. Raw artifact access, UI presentation, and permissions granted to research agents remain strictly separated; private evaluations continue to follow fixed protocols, and credentials are never actively written into research trajectories.
8. External evaluation scores serve as the primary monitored signal: plotted across candidate rounds alongside fixed baselines and best-completed-candidate watermarks, linked directly to candidate identity, protocol fingerprint, sample count, and raw evaluation receipts. Metric names, units, optimization direction, and chart selection come from configuration; distinct metrics, splits, proxy scores, and Formal evaluations are never conflated onto a single curve. Incomplete, failed, or unknown evaluations are never zero-filled, and lines never bridge across missing points; training loss stays separate from external evaluation curves. Confidence intervals or repeated-trial distributions are rendered when present in evaluation receipts without fabricating uncertainty bars from single-point estimates. Charts are human observational projections and never automatically alter agent research decisions or fixed final-evaluation rules.

Existing Monitor journals, native session retention, and gate audit logs do not by themselves satisfy the full raw-view or unified-query requirements above. Where existing native exports already apply redaction, their redacted status must be labeled truthfully rather than renamed "lossless raw originals." Contracts for raw retention, control-plane archival, and resume checkpoints are reviewed separately.

## Compute as a Domain Specialization of SCP-Lab

The protocol baseline is `device-access v0.1` from https://github.com/InternRobotics/SCP-Lab. Unification targets external data schemas and lifecycle contracts—it does not require running production compute workloads through SCP-Lab's in-memory reference runtime.

| SCP-Lab Construct | Compute-Domain Meaning | Preserved Compute-Domain Semantics |
|---|---|---|
| `DeviceDescriptor` & `Capability` | Available operations and input/output contracts of a compute service or resource instance | Resource shape, container image, network/filesystem boundaries, cancellation/resumption support, completion criteria |
| `DeviceState` | Availability, occupancy, and observed health of a configured resource instance | Queue status, resource readiness, observation source/timestamp, unknown state |
| `ExecutionRequest` | Explicit capability selection and submission of a frozen operation | Request identity, idempotency key, plan/artifact references, interface version, permission and budget bindings |
| `ExecutionRecord` | Submitted parameters, effective parameters, version, lifecycle state, output, and evidence for an operation | Underlying job/replica/command linkage, immutable artifacts, resource metering, and release receipts |
| `CompletionEvidence` | Verifiable evidence substantiating a completion claim | Training, evaluation, or resource reclamation is never declared complete solely on the basis of exit code `0` |

Resource allocation, queue wait, active execution, and resource release are distinct lifecycle states. SCP-Lab's baseline single-unreleased-operation-per-device occupancy rule cannot directly model multi-tenant cluster pools; the relationship among resource instances, resource leases, and individual operations within a lease must be modeled explicitly. Queueing, concurrency quotas, GPU-second metering, reattaching to surviving resources, split-brain controller prevention, and cross-process idempotency belong in a versioned compute extension rather than being stuffed into opaque result dictionaries under a claim of unification.

Levels `L1`–`L5` express external control granularity, not RSI recursion depth. Exposed operational scope follows declared public capabilities rather than mechanically forcing every compute backend to implement all five levels. Scheduler credentials, raw `rjob` commands, and private evaluation environments remain sealed off from research agents.

Existing `rjob`, `local`, and sibling backends plug into the unified contract as underlying drivers so the platform does not maintain two competing user-facing compute protocols long term. Persistence and recovery capabilities absent upstream are implemented and negotiated honestly by Multivac-RSI without turning on bogus `tracked` or `retained` flags.

## Implementation Sequence and Acceptance

| Stage | Deliverables | Acceptance Criteria |
|---|---|---|
| 1. Events and Raw Originals | Raw artifact source inventory, structured event correlation, ingestion of existing retained logs, explicit missing-data states | Lossless vs. projected views clearly distinguishable; missing records never fabricated; single operations never double-counted |
| 2. Query API and Summaries | Dual raw/summary views, pagination and incremental tailing, summary-to-raw provenance links | Consumable by swappable UIs; handles appends, log rotation, corrupt records, and missing files; zero invocation of active research operations |
| 3. Compute Protocol Specialization | SCP-Lab contract mapping, versioned compute extension schema, unified public entry point and underlying driver bindings | Backends switchable via config; admission != readiness/completion; `unknown` state never blindly redispatched; cancellation and release backed by receipts |
| 4. Live Integration | Compute operation lifecycle states streamed into Monitor; shared correlation across training, inference, and evaluation | Concurrency, disconnect, and recovery verified first on CPU and controlled backends before running five expensive benchmark campaigns |
| 5. UI and Multi-Layer Consumption | Real-time overview and drill-down in user-designated UI; bounded trajectory-replay consumer | Multi-run and multi-worker visibility verified; UI remains swappable; live N-layer scientific sign-off recorded separately |

Resolve only the CI failures directly blocking the current Monitor changes first, without implicitly expanding prerequisites to fixing every historical CI issue, rerunning all five benchmarks, or shipping a full production daemon deployment.
