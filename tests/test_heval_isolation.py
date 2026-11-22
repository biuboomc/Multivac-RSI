"""HEVAL ⊥ agent: Host-only scorer; AGENT / AgentGate / Role.HEVAL rejected."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.agent_gate import AgentGateHandler
from multivac_rsi.compute.client import ComputeClient
from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, Requester, Role
from multivac_rsi.eval_contract import default_profile_path, load_eval_profile
from multivac_rsi.task_package import TaskPackageError, assert_no_host_leak
from multivac_rsi.heval import AGENT_VISIBLE_RESULT_FIELDS, AGENT_VISIBLE_TASK_FIELDS, BOUNDARY_NOTE, HevalAccessDenied, reject_agent_heval_call, require_host, sanitize_task_view
from multivac_rsi.targets import TargetCatalog, TargetMode, TargetScope


def test_require_host_rejects_agent():
    with pytest.raises(HevalAccessDenied, match="Requester.HOST"):
        require_host(Requester.AGENT, op="run_observe")
    require_host(Requester.HOST, op="run_observe")  # no raise






def test_reject_agent_heval_call_helper():
    with pytest.raises(HevalAccessDenied):
        reject_agent_heval_call(Requester.AGENT, op="scorer")




def test_agent_task_view_exposes_stems_not_gold():
    profile = load_eval_profile(default_profile_path())
    view = sanitize_task_view(profile, expose_stems=True)
    d = view.to_dict()
    assert set(d.keys()) <= AGENT_VISIBLE_TASK_FIELDS
    assert len(d["stems"]) == 2
    assert d["stems"][0]["id"] == "q1"
    assert "atomic number" in d["stems"][0]["question"].lower()
    for stem in d["stems"]:
        assert "answer" not in stem
        assert "gold" not in stem
    blob = json.dumps(d)
    assert "thymine" not in blob.lower()  # gold for q2 must not appear
    for stem in d["stems"]:
        assert list(stem.keys()) == ["id", "question"]
    assert "Host" in d["boundary"] or "heval" in d["boundary"].lower()


def test_agent_gate_rejects_role_heval(fake_backend, tmp_path):
    from multivac_rsi.host import Host
    from conftest import make_task

    task = make_task(strict=False)
    h = Host.create(
        task,
        fake_backend,
        tmp_path / "r",
        secrets={"AGENT_LLM_KEY": "k", "JUDGE_LLM_KEY": "j"},
    )
    try:
        client = ComputeClient(h.gateway, Requester.AGENT)
        handler = AgentGateHandler(client, gateway=h.gateway)
        resp = handler.handle({"op": "lease.request", "role": "heval", "image": "img", "timeout_s": 10})
        assert resp["ok"] is False
        assert resp["error"]["type"] == "LeaseRejected"
        assert "heval" in resp["error"]["message"].lower()
        assert h.backend.provisioned == []
    finally:
        h.close()


def test_agent_gate_rejects_heval_ops(fake_backend, tmp_path):
    from multivac_rsi.host import Host
    from conftest import make_task

    task = make_task(strict=False)
    h = Host.create(
        task,
        fake_backend,
        tmp_path / "r",
        secrets={"AGENT_LLM_KEY": "k", "JUDGE_LLM_KEY": "j"},
    )
    try:
        client = ComputeClient(h.gateway, Requester.AGENT)
        handler = AgentGateHandler(client, gateway=h.gateway)
        for op in ("heval.run_observe", "heval.final_submit", "eval.score", "heval"):
            resp = handler.handle({"op": op})
            assert resp["ok"] is False, op
            assert resp["error"]["type"] == "LeaseRejected"
            assert "heval" in resp["error"]["message"].lower() or "sealed" in resp["error"]["message"].lower()
    finally:
        h.close()


def test_agent_context_cannot_request_heval_role(fake_backend, tmp_path):
    from multivac_rsi.host import Host
    from conftest import make_task

    task = make_task(strict=False)
    h = Host.create(
        task,
        fake_backend,
        tmp_path / "r",
        secrets={"AGENT_LLM_KEY": "k", "JUDGE_LLM_KEY": "j"},
    )
    try:
        ctx = h.agent_context()
        with pytest.raises(LeaseRejected) as ei:
            ctx.compute.request(LeaseSpec(role=Role.HEVAL, image="img", timeout_s=10))
        assert ei.value.code == "policy"
        assert "heval" in ei.value.reason.lower()
    finally:
        h.close()






def test_agent_task_view_boundary_passes_no_host_leak():
    """HEVAL agent boundary must not contain host-only marker 'gold'."""
    profile = load_eval_profile(default_profile_path())
    view = sanitize_task_view(profile, expose_stems=True)
    blob = view.to_dict()
    assert_no_host_leak(blob, context="agent_task_view")
    assert_no_host_leak(blob.get("boundary") or "", context="boundary")
    # New wording: Host-only held answers (not the forbidden substring "gold").
    assert "gold" not in (blob.get("boundary") or "").lower()
    assert "Host-only" in (blob.get("boundary") or "")


def test_legacy_read_gold_answers_boundary_fails_leak_scan():
    """Old HEVAL disclaimer 'read gold answers' must fail assert_no_host_leak."""
    legacy = (
        "BOUNDARY: multivac_rsi.heval is Host/platform-only. AgentGate, AgentContext, "
        "and harness main loop cannot call the scorer, read gold answers, or "
        "request Role.HEVAL."
    )
    with pytest.raises(TaskPackageError, match="host-only marker 'gold'"):
        assert_no_host_leak(legacy, context="legacy boundary")
    with pytest.raises(TaskPackageError, match="host-only marker 'gold'"):
        assert_no_host_leak({"boundary": legacy}, context="legacy task view")
    # Replacement wording must pass.
    fixed = legacy.replace("read gold answers", "read Host-only held answers")
    assert_no_host_leak(fixed, context="fixed boundary")
    assert_no_host_leak({"boundary": fixed}, context="fixed task view")
