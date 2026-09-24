"""HEVAL ⊥ agent: Host-only scorer; AGENT / AgentGate / Role.HEVAL rejected."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsiplat.agent_gate import AgentGateHandler
from rsiplat.compute.client import ComputeClient
from rsiplat.compute.lease import LeaseRejected, LeaseSpec, Requester, Role
from rsiplat.eval_contract import default_profile_path, load_eval_profile
from rsiplat.task_package import TaskPackageError, assert_no_host_leak
from rsiplat.heval import (
    AGENT_VISIBLE_RESULT_FIELDS,
    AGENT_VISIBLE_TASK_FIELDS,
    BOUNDARY_NOTE,
    HevalAccessDenied,
    HevalService,
    project_agent_result,
    reject_agent_heval_call,
    require_host,
    sanitize_task_view,
)
from rsiplat.targets import TargetCatalog, TargetMode, TargetScope


def test_require_host_rejects_agent():
    with pytest.raises(HevalAccessDenied, match="Requester.HOST"):
        require_host(Requester.AGENT, op="run_observe")
    require_host(Requester.HOST, op="run_observe")  # no raise


def test_heval_service_init_rejects_agent_requester(tmp_path: Path):
    profile = load_eval_profile(default_profile_path())
    with pytest.raises(HevalAccessDenied):
        HevalService(profile=profile, run_dir=tmp_path / "h", requester=Requester.AGENT)
    with pytest.raises(HevalAccessDenied):
        HevalService.open(profile, tmp_path / "h2", requester=Requester.AGENT)


def test_heval_run_observe_rejects_agent_override(tmp_path: Path):
    """Even a Host-constructed service rejects per-call AGENT requester."""
    svc = HevalService.open(default_profile_path(), tmp_path / "run", requester=Requester.HOST)
    with pytest.raises(HevalAccessDenied, match="run_observe"):
        svc.run_observe("att-x", stub_correct=True, requester=Requester.AGENT)
    with pytest.raises(HevalAccessDenied, match="final_submit"):
        svc.final_submit("att-x", requester=Requester.AGENT)


def test_reject_agent_heval_call_helper():
    with pytest.raises(HevalAccessDenied):
        reject_agent_heval_call(Requester.AGENT, op="scorer")


def test_host_path_observe_scores_and_agent_whitelist(tmp_path: Path):
    svc = HevalService.open(default_profile_path(), tmp_path / "run")
    catalog = TargetCatalog()
    target = svc.register_target(catalog)
    assert target.id == "stub-gpqa-mini"
    visible = catalog.describe(TargetScope(TargetMode.FIXED, (target.id,)))
    assert visible and visible[0].id == target.id

    obs = svc.run_observe("att-1")  # stub: first gold → 0.5
    assert obs.aggregate == pytest.approx(0.5)
    assert obs.per_item["q1"] == 1.0
    # Host still sees gold in internal ObserveResult
    assert obs.item_scores[0].gold == "6"

    sel = svc.final_submit("att-1")
    agent_view = svc.agent_result(observe=obs, selection=sel)
    payload = agent_view.to_dict()
    assert set(payload.keys()) <= AGENT_VISIBLE_RESULT_FIELDS
    assert payload["attempt_id"] == "att-1"
    assert payload["score"] == pytest.approx(0.5)
    assert payload["aggregate"] == pytest.approx(0.5)
    assert payload["selected"] is True
    assert "gold" not in json.dumps(payload)
    assert "trajectory_path" not in payload
    assert "result_path" not in payload
    assert "item_scores" not in payload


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
    from rsiplat.host import Host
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
    from rsiplat.host import Host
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
    from rsiplat.host import Host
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


def test_host_heval_helper_runs_stub(fake_backend, tmp_path):
    from rsiplat.host import Host
    from conftest import make_task

    task = make_task(strict=False)
    h = Host.create(
        task,
        fake_backend,
        tmp_path / "r",
        secrets={"AGENT_LLM_KEY": "k", "JUDGE_LLM_KEY": "j"},
    )
    try:
        from rsiplat.eval_contract import default_profile_path
        svc = h.heval(default_profile_path())
        obs = svc.run_observe("host-att", stub_correct=True)
        assert obs.aggregate == pytest.approx(1.0)
        agent = svc.agent_result(observe=obs)
        assert agent.score == pytest.approx(1.0)
        assert set(agent.to_dict()) <= AGENT_VISIBLE_RESULT_FIELDS
    finally:
        h.close()


def test_project_agent_result_no_path_leak(tmp_path: Path):
    svc = HevalService.open(default_profile_path(), tmp_path / "run")
    obs = svc.run_observe("p", answers={"q1": "6", "q2": "thymine"})
    view = project_agent_result(obs)
    d = view.to_dict()
    assert "trajectory_path" not in d
    assert obs.trajectory_path  # host still has it
    assert Path(obs.trajectory_path).is_file()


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
        "BOUNDARY: rsiplat.heval is Host/platform-only. AgentGate, AgentContext, "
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
