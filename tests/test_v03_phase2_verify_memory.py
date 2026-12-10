"""v03 Phase 2 tests: Host-executed proxy verification (#7a) and minimal MemoryStore (#9)."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

import pytest

from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.budget import Ledger
from multivac_rsi.compute.lease import ExecResult
from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.memory_store import MemoryAction, MemoryStore
from multivac_rsi.runner.harness import HarnessTurnResult
from multivac_rsi.runner.own_loop import run_owned_session
from multivac_rsi.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table
from multivac_rsi.verify import VerifyAction, VerifyService


class _FakeCompute:
    """Minimal Host-isolated compute double executing verifier outputs cleanly."""

    def __init__(self, artifacts: ArtifactStore):
        self.artifacts = artifacts
        self.files: dict[str, bytes] = {}
        self.leases_opened = 0

    @contextlib.contextmanager
    def lease(self, spec):
        self.leases_opened += 1
        yield f"lease-{self.leases_opened}"

    def put(self, lid, ref, dest):
        self.files[dest] = self.artifacts.read_text(ref).encode("utf-8")

    def exec(self, lid, argv, timeout_s=600):
        # Write synthetic proxy verification JSON output
        self.files["/job/scores.json"] = json.dumps({"items": {"i1": 0.4, "i2": 0.8}}).encode("utf-8")
        return ExecResult(exit_code=0, stdout="ok", stderr="", timed_out=False, duration_s=0.1)

    def get(self, lid, src):
        return self.artifacts.add_bytes(self.files[src], name="scores.json")


def test_phase2_verify_protocol_register_list_run_isolated(tmp_path: Path):
    work = tmp_path / "workspace"
    work.mkdir()
    (work / "my_verifier.py").write_text("print('proxy check')\n", encoding="utf-8")
    (work / "cand.py").write_text("x = 42\n", encoding="utf-8")

    artifacts = ArtifactStore(tmp_path / "artifacts")
    compute = _FakeCompute(artifacts)
    ledger = Ledger(tmp_path / "ledger.jsonl")
    task = TaskSpec(
        task_id="proxy-test",
        run_id="run-proxy",
        goal="test",
        domain="test",
        feedback=FeedbackGranularity.AGGREGATE,
        budget=BudgetSpec(wall_s=300, gpu_s=0, llm_tokens=0),
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        roles=dev_open_role_table(),
        default_image="python:3.11",
    )
    service = VerifyService(compute, artifacts, task, ledger)
    action = VerifyAction(service, work, artifacts)
    gate = AgentGateHandler(None)
    gate.set_verify_action(action)

    reg = gate.handle({"op": "verify.register", "code_path": "my_verifier.py", "timeout_s": 60})
    assert reg["ok"] is True
    vid = reg["result"]["verifier_id"]
    assert vid.startswith("ver-")

    ls = gate.handle({"op": "verify.list"})
    assert ls["ok"] is True
    assert len(ls["result"]["verifiers"]) == 1

    run = gate.handle({"op": "verify.run", "verifier_id": vid, "candidate_path": "cand.py"})
    assert run["ok"] is True, run
    assert run["result"]["ok"] is True
    assert run["result"]["aggregate"] == pytest.approx(0.6)
    assert run["result"]["per_item"] == {"i1": 0.4, "i2": 0.8}
    assert compute.leases_opened == 1


def test_phase2_memory_store_lifecycle_isolation_version_supersede_promote_and_fork(tmp_path: Path):
    db_path = tmp_path / "run" / "memory" / "store.db"
    valid_attempts = {"a001", "a002"}
    store = MemoryStore(db_path, evidence_checker=lambda ref: ref in valid_attempts)
    action = MemoryAction(store, run_id="run-1", default_branch="b0", default_layer="L1")
    gate = AgentGateHandler(None)
    gate.set_memory_action(action)

    # 1. Create + optimistic version check
    c1 = gate.handle({
        "op": "mem.upsert",
        "scope_type": "branch",
        "scope_id": "b0",
        "title": "AVX2 kernel alignment",
        "content": "Align buffers to 32 bytes for AVX2 loads.",
        "kind": "finding",
        "pinned": True,
        "evidence_refs": ["a001"],
    })
    assert c1["ok"] is True
    eid = c1["result"]["id"]
    assert c1["result"]["version"] == 1

    # Stale expected_version is refused
    bad_ver = gate.handle({
        "op": "mem.upsert",
        "id": eid,
        "scope_type": "branch",
        "scope_id": "b0",
        "content": "Stale edit",
        "expected_version": 99,
    })
    assert bad_ver["ok"] is False and bad_ver["error"]["code"] == "conflict"

    # Matching expected_version succeeds
    u1 = gate.handle({
        "op": "mem.upsert",
        "id": eid,
        "scope_type": "branch",
        "scope_id": "b0",
        "content": "Align buffers to 64 bytes for AVX2/cache-line loads. " + ("x" * 500),
        "evidence_refs": ["a001"],
        "expected_version": 1,
    })
    assert u1["ok"] is True and u1["result"]["version"] == 2

    # 2. Bounded read byte cap
    rd = gate.handle({"op": "mem.read", "id": eid, "max_bytes": 128})
    assert rd["ok"] is True
    assert rd["result"]["truncated"] is True
    assert len(rd["result"]["content"].encode("utf-8")) <= 128

    # 3. Evidence-checked promote to run-shared scope
    bad_pro = gate.handle({
        "op": "mem.promote",
        "id": eid,
        "to_scope_type": "run",
        "evidence_refs": ["hallucinated-999"],
    })
    assert bad_pro["ok"] is False and bad_pro["error"]["code"] == "policy"

    ok_pro = gate.handle({
        "op": "mem.promote",
        "id": eid,
        "to_scope_type": "run",
        "evidence_refs": ["a002"],
    })
    assert ok_pro["ok"] is True
    assert ok_pro["result"]["scope_type"] == "run"
    assert set(ok_pro["result"]["evidence_refs"]) == {"a001", "a002"}

    # 4. Copy-on-Write branch fork isolation (b0 -> b1)
    assert store.fork_branch("b0", "b1") == 1
    gate.handle({
        "op": "mem.upsert",
        "scope_type": "branch",
        "scope_id": "b1",
        "title": "b1-only hypothesis",
        "content": "Only for branch b1",
    })
    b0_list = gate.handle({"op": "mem.list", "scope_type": "branch", "scope_id": "b0"})["result"]
    b1_list = gate.handle({"op": "mem.list", "scope_type": "branch", "scope_id": "b1"})["result"]
    assert b0_list["count"] == 1
    assert b1_list["count"] == 2

    # 5. Supersede removes obsolete entry from active list while preserving audit log
    sup = gate.handle({"op": "mem.supersede", "id": eid, "reason": "replaced by vectorized C++ kernel"})
    assert sup["ok"] is True and sup["result"]["status"] == "superseded"
    b0_active = gate.handle({"op": "mem.list", "scope_type": "branch", "scope_id": "b0"})["result"]
    assert b0_active["count"] == 0
    b0_all = gate.handle({"op": "mem.list", "scope_type": "branch", "scope_id": "b0", "include_superseded": True})["result"]
    assert b0_all["count"] == 1

    # 6. Persistence across worker rebuild (fresh MemoryStore instance on same db_path)
    reopened = MemoryStore(db_path)
    run_entries = reopened.list(scope_type="run", scope_id="run-1")
    assert run_entries["count"] == 1
    assert len(reopened.audit_log()) >= 5


def test_phase2_own_loop_reinjects_memory_core_on_start_and_rotation(tmp_path: Path):
    """Any harness receives bounded persistent memory core on startup and after session rotation."""
    store = MemoryStore(tmp_path / "memory" / "store.db")
    store.upsert(
        scope_type="run",
        scope_id="r1",
        title="No OOM batch limit",
        content="Keep micro_batch_size <= 2 on 80GB GPU.",
        pinned=True,
        evidence_refs=["a001"],
    )
    prompts = []

    class AnyHarness:
        def prepare_fresh_session(self, session_id=None):
            pass

        def run_turn(self, prompt, session_id=None):
            prompts.append(prompt)
            if len(prompts) == 1:
                return HarnessTurnResult(
                    (),
                    status="error",
                    error="I can't help with this. Start a new session to continue.",
                )
            return HarnessTurnResult((), status="ok")

    run_owned_session(
        AnyHarness(),
        prompt="solve task",
        workdir=tmp_path,
        session_id="agent",
        max_turns=4,
        stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 1, "max_attempts": 5}),
        progress_reader=lambda: {"completed_attempts": 1},
        provider_refusal_retries=1,
        memory_core_reader=lambda: store.render_core_block(scopes=[("run", "r1")]),
    )
    assert len(prompts) == 2
    assert "[persistent memory index]" in prompts[0]
    assert "No OOM batch limit" in prompts[0]
    assert "[persistent memory index]" in prompts[1]
    assert "No OOM batch limit" in prompts[1]
