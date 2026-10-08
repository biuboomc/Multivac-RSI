# Evaluation Backend Lifecycle Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement the already-authorized evaluation work sequentially, with tests for each interface boundary.

**Goal:** Make evaluation libraries plug in through a versioned backend contract with capabilities, asynchronous handles, status/wait, receipts and usage; wire that contract into configured task startup and Agent tools.

**Architecture:** Library adapters retain scoring and parsing. A shared lifecycle backend owns execution identity and result state. Existing synchronous adapters get a compatibility bridge whose unsupported cancellation/live-resume capabilities are explicitly false; native asynchronous plugins may implement them. Broker freezes candidates before submission and projects feedback only after a completed receipt. Host performs protocol execution while Agent chooses the research action.

**Tech Stack:** Python 3.10+, JSON, concurrent.futures/threading for the synchronous bridge, existing AdapterRegistry/EvalBroker/AgentGate and pytest.

**Spec:** `2026-10-08-platform-work-goals-and-plan.md`, current user priority, `docs/CONFIGURED_EVALUATION_ADAPTERS.md`.

## Constraints

- No library/benchmark/model/cluster logic in the shared loop.
- Never claim running-job cancellation or live reattachment merely because a method exists.
- Evaluation handle, target identity and receipt must remain correlated; pending is not completed.
- Agent chooses next edits, requests and final candidate. Host may freeze, run configured evaluators, enforce budgets and publish declared feedback.
- Preserve per-metric semantics and public/private projection.
- Do not expand environment isolation or recursive RSI before mainline validation.

## Task 1: Versioned backend and asynchronous compatibility bridge

Files: create `src/rsiplat/evaluation_backend.py`, create `tests/test_evaluation_backend.py`, extend `src/rsiplat/adapters.py`.

Interfaces:

```python
class EvaluationBackend:
    def capabilities(self) -> EvaluationCapabilities: ...
    def evaluate(self, candidate, target, *, run_dir: Path) -> EvaluationHandle: ...
    def status(self, handle: EvaluationHandle) -> EvaluationStatus: ...
    def wait(self, handle: EvaluationHandle, *, timeout_s: float | None = None) -> EvaluationStatus: ...
    def cancel(self, handle: EvaluationHandle) -> EvaluationStatus: ...
    def resume(self, handle: EvaluationHandle) -> EvaluationHandle: ...
    def receipt(self, handle: EvaluationHandle) -> EvaluationReceipt | None: ...
    def usage(self, handle: EvaluationHandle) -> Mapping[str, object]: ...
```

- [ ] Test a real subprocess evaluator held by a release file: evaluate returns promptly, status reports running, wait timeout preserves the original handle, release completes and yields a receipt.
- [ ] Test independent candidate handles/results, terminal evaluator failure, unsupported cancel/live-resume, and successful restoration of a persisted completed receipt without rescoring.
- [ ] Implement `EvaluationCapabilities`, `EvaluationHandle`, `EvaluationStatus` and sync-adapter bridge with explicit version and support flags.
- [ ] Store stable handle/result metadata under Host run storage; reject wrong identities and unsupported versions before execution.
- [ ] Register a separate `evaluation_backend` contract so third-party native plugins can replace the bridge.

Verification: `python -m pytest tests/test_evaluation_backend.py tests/test_adapters.py`.

## Task 2: Configuration assembly and Broker/Gate lifecycle

Files: `evaluation_runtime.py`, `eval_broker.py`, `agent_gate.py`, `agent_cli.py`, new lifecycle integration tests.

- [ ] Register backend factories for existing command/lm-eval adapters, and accept user-native backend registrations.
- [ ] Validate candidate kind, modality, feedback and required lifecycle capabilities before allocating execution.
- [ ] Add asynchronous submit and attempt-status/wait/cancel tools; pending returns a handle, does not increase completed counts or mark feedback consumed.
- [ ] Finalize a completed receipt exactly once through the existing projection/history/Monitor path; failed attempts remain identifiable and cannot be selected.
- [ ] Keep the existing synchronous Agent submission behavior by waiting through the same backend interface.

Verification: real command → configured backend → Broker → Gate → CLI tests, including pending, completion, failure and final selection.

## Task 3: Unified task startup and real library validation

Files: new configured runtime assembly/entry point, `host.py`, evaluator adapters, documented runnable examples and an evidence script.

- [ ] Bind configured task, driver/harness, compute, evaluator backend and Monitor through one Host startup path.
- [ ] Fix actual lm-eval invocation/result discovery, verify version/dependencies and run a small real library evaluation in an isolated dependency environment.
- [ ] Keep library smoke evidence separate from genuine Agent autonomy and formal benchmark reproduction.
- [ ] Use this path for a real model-driven feedback iteration before proceeding through the five reproduction tasks.

## Acceptance and handoff

- [ ] Component tests cover capabilities and actual lifecycle behavior, not only interface method presence.
- [ ] Configured backend replacement requires no shared-loop edits.
- [ ] Pending/failed/completed/selected are distinct and evidence links to the frozen candidate.
- [ ] Genuine library execution and genuine Agent-owned experiments are reported with concrete receipts; mock harnesses are not counted as them.

This plan is a work package within the full active platform goal. Unimplemented capabilities and remaining benchmark/recursive/user-onboarding requirements keep that goal active.
