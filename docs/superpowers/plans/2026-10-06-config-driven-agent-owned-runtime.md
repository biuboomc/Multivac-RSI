# Config-Driven Agent-Owned Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task with verification checkpoints.

**Goal:** Make task startup configuration-driven and route explicitly `agent_owned` tasks through an Agent-authored continuation loop while preserving the existing Host-orchestrated compatibility path.

**Architecture:** Add a safe `run_intent.v1` projection to Task Package startup state. The Host writes an immutable agent-visible projection, and `runner.main` selects the Agent-owned loop from that declared ownership. The Agent-owned loop sends only the initial prompt; subsequent prompts come from the Agent workspace protocol (`.rsi/agent_next.json`), while Host enforces attempts, wall-time, and safety caps.

**Tech Stack:** Python 3.10+, dataclasses, JSON task packages, pytest.

**Spec:** `docs/EXPECTED_STATE_AND_NEXT_PLAN.md` and the active platform goal.

## Global Constraints

- Do not encode GPQA, DPO, AIME, Gödel, AAR, MiniCPM, or a training framework in the generic loop.
- Host retains budgets, leases, secrets, Monitor, hidden evaluation, artifact freezing, feedback projection, recovery, and safety stop.
- Host must not generate a candidate, choose a method, or synthesize a semantic continuation prompt for an `agent_owned` task.
- Agent-visible files must not contain gold, hidden data, per-item hidden scores, secrets, evaluator paths, or Host-only scorer implementations.
- Do not start GPU/rjob/remote evaluator work for this slice.

---

### Task 1: Add the run-intent configuration contract

**Files:**
- Create: `src/rsiplat/run_intent.py`
- Create: `tests/test_run_intent.py`
- Modify: `src/rsiplat/task_package.py`
- Modify: `src/rsiplat/__init__.py`

**Interfaces:**
- `RunIntent.from_mapping(raw) -> RunIntent`
- `RunIntent.agent_projection() -> dict[str, object]`
- `RunIntent.to_dict() -> dict[str, object]`
- `load_run_intent(source) -> RunIntent`

- [x] Write tests for schema validation, safe projection, and immutable startup identity.
- [x] Run the new tests and observe failure because the contract is missing.
- [x] Implement the dataclass and loader with `rsiplat.run_intent.v1` validation.
- [x] Have `TaskPackage` synthesize a run intent from existing evaluation, stop, recursive, monitor, and adapter declarations when no explicit file is present.
- [x] Include only the safe projection in `TaskPackageAgentView` and reject Host-only markers.
- [x] Run the focused tests again.

### Task 2: Materialize startup state and route ownership

**Files:**
- Modify: `src/rsiplat/initialization.py`
- Modify: `src/rsiplat/runner/main.py`
- Modify: `src/rsiplat/runner/own_loop.py`
- Create: `tests/test_agent_owned_session.py`

**Interfaces:**
- `run_owned_session(..., stop: IterationStop | None = None) -> dict[str, object]`
- `write_run_intent(workdir, projection) -> Path`

- [x] Write tests proving only the initial prompt is Host-authored and later prompts come from `.rsi/agent_next.json`.
- [x] Run them and observe failure because the current iteration scheduler generates Host continuation prompts.
- [x] Materialize `.rsi/run_intent.json` from the safe projection without overwriting a different existing intent.
- [x] Route declared `agent_owned` tasks to `run_owned_session`; keep `run_iteration_session` for compatibility ownership modes.
- [x] Enforce attempts, wall-time, minimum attempts, explicit Agent stop, and a bounded turn safety cap without creating semantic prompts.
- [x] Run focused Agent-owned tests.

### Task 3: Regression validation

**Files:**
- Modify: `tests/test_iteration_session.py` only if compatibility behavior needs an explicit assertion.
- Modify: `tests/test_task_package.py` only if the new projection changes its expected safe fields.

- [x] Run schema, task-package projection, ownership, harness, recursive, and iteration-session tests.
- [x] Run the full local test suite with the repository's available Python runtime.
- [x] Inspect `git diff` and confirm no GPU/rjob/remote evaluator command was introduced.

The full local run reached `535 passed, 33 skipped`; three remaining failures are
Windows-environment limitations (GBK subprocess decoding, container harness
fixture behavior, and symlink privilege) and are independent of this slice.

### Task 4: Generic evaluation adapter seam

**Files:**
- Modify: `src/rsiplat/eval_broker.py`
- Modify: `src/rsiplat/monitor.py`
- Create: `tests/test_eval_broker_adapter.py`

- [x] Inject an `EvaluationAdapter` without adding benchmark-specific Broker branches.
- [x] Route prepare/score/project_feedback through the adapter and retain a receipt-derived aggregate.
- [x] Permit configuration-declared candidate kinds while keeping the legacy scorer fallback.
- [x] Verify the generic adapter path and DPO/legacy source freeze regressions.
