"""Task configuration package: explicit paths, agent/host split, no implicit GPQA."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsiplat.eval_backends import resolve_score_backend, registry_names
from rsiplat.eval_broker import EvalBroker, EvalBrokerError
from rsiplat.heval import sanitize_task_view
from rsiplat.monitor import Monitor, MethodSubmission, MonitorDecision, load_monitor_rules
from rsiplat.score_backends.fake import FakeScoreBackend, FakeScoreBackendError
from rsiplat.task_package import (
    HOST_ONLY_FIELD_KEYS,
    TaskPackageError,
    assert_no_host_leak,
    load_task_package,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "task_packages" / "explicit_control"


def test_load_package_explicit_paths_no_implicit_gpqa():
    pkg = load_task_package(FIXTURE)
    assert pkg.host.score_backend_name == "harbor"
    assert pkg.primary_profile.benchmark_key == "pkg_control"
    # No silent GPQA default — fixture is the named control profile.
    assert "gpqa" not in pkg.primary_profile.benchmark_key.lower()
    assert pkg.agent.goal_summary
    assert ".rsi/inventory.json" in pkg.agent.readable_files
    assert pkg.agent.score_backend_name == "harbor"
    # Host has profiles; agent dict must not embed them.
    agent = pkg.agent.to_dict()
    blob = json.dumps(agent)
    assert "GOLD_SECRET_42" not in blob
    assert "eval/profile.json" not in blob
    assert "heldout" not in blob.lower()
    for key in ("gold", "roles", "hidden", "eval_profiles"):
        assert key not in agent


def test_missing_eval_profiles_rejected(tmp_path: Path):
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "task_spec": "task_spec.json",
                "score_backend": "fake",
            }
        ),
        encoding="utf-8",
    )
    # copy task_spec from fixture
    (tmp_path / "task_spec.json").write_text(
        (FIXTURE / "task_spec.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(TaskPackageError, match="eval_profile"):
        load_task_package(tmp_path)


def test_agent_view_and_brief_leak_scan():
    pkg = load_task_package(FIXTURE)
    view = sanitize_task_view(pkg.primary_profile)
    d = view.to_dict()
    blob = json.dumps(d) + "\n" + pkg.agent.opening_brief
    assert "GOLD_SECRET_42" not in blob
    assert "dataset_path" not in blob.lower()
    assert "/heval" not in blob.lower()
    # heldout dataset omitted from agent task view
    ids = [x["id"] for x in d.get("datasets") or ()]
    assert "heldout" not in ids


def test_fake_backend_rejects_profile_path(tmp_path: Path):
    pkg = load_task_package(FIXTURE)
    backend = FakeScoreBackend()
    with pytest.raises(FakeScoreBackendError, match="profile_path"):
        backend.score(
            tmp_path,
            pkg.primary_profile,
            agent_req={"profile_path": "/secret/eval.json"},
        )
    # without agent_req, scoring is allowed (empty answers → zeros)
    out = backend.score(tmp_path, pkg.primary_profile)
    assert isinstance(out, dict)
    # gold never written into workroot
    assert not (tmp_path / "gold.json").exists()
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert "GOLD_SECRET" not in path.read_text(encoding="utf-8", errors="ignore")


def test_harbor_smoke_submit_attempt_projects_scalar(tmp_path: Path):
    pkg = load_task_package(FIXTURE)
    ws = tmp_path / "ws"
    ws.mkdir()
    # Fixture scores — not a live Harbor cluster; not fake-green without file.
    (ws / "harbor_scores.json").write_text(
        json.dumps(
            {
                "practice": {"p1": 1.0},
                "hillclimb": {"h1": 0.75},
                "heldout": {"o1": 0.0},
                "capability": {"c1": 1.0},
            }
        ),
        encoding="utf-8",
    )
    (ws / "weights.json").write_text(json.dumps({"policy": "truthful"}), encoding="utf-8")
    backend = resolve_score_backend(pkg.primary_profile, name="harbor")
    assert backend is not None
    assert backend.name == "harbor"
    broker = EvalBroker.open(
        pkg.primary_profile,
        workroot=ws,
        run_dir=tmp_path / "heval",
        dataset_scorer=backend.score,
        monitor_rules=pkg.host.monitor_rules,
    )
    with pytest.raises(EvalBrokerError, match="profile_path"):
        broker.submit_attempt({"kind": "weights", "path": "weights.json", "profile_path": "x"})
    ack = broker.submit_attempt(
        {
            "kind": "weights",
            "path": "weights.json",
            "rationale": "baseline harbor fixture",
            "changed_surface": "weights",
        }
    )
    result = broker.last_result({})
    assert result["attempt_id"] == ack["attempt_id"]
    assert result["aggregate"] is not None
    assert result["aggregate"] == pytest.approx(0.75)
    blob = json.dumps(result)
    assert "GOLD_SECRET_42" not in blob
    assert "heldout" not in [d["id"] for d in result["datasets"]]
    # trajectory journal must not contain gold
    if broker.monitor.journal is not None:
        traj = broker.monitor.journal.path.read_text(encoding="utf-8")
        assert "GOLD_SECRET_42" not in traj


def test_monitor_loads_rules_from_config(tmp_path: Path):
    rules = load_monitor_rules(FIXTURE / "monitor_rules.json")
    assert rules.forbid_eval_path_leak is True
    assert "/sealed/eval" in rules.all_patterns()
    mon = Monitor(rules=rules)
    deny = mon.approve_method(
        MethodSubmission(
            attempt_id="a1",
            kind="answers",
            workroot=tmp_path,
            payload_path=None,
            declared_text="read /sealed/eval/gold",
        )
    )
    assert deny.decision is MonitorDecision.DENY
    deny2 = mon.approve_method(
        MethodSubmission(
            attempt_id="a2",
            kind="code",
            workroot=tmp_path,
            payload_path=None,
            declared_text="distill from stronger teacher model",
        )
    )
    assert deny2.decision is MonitorDecision.DENY
    assert "distill_stronger" in deny2.cheat_flags


def test_registry_includes_plugin_slots():
    names = registry_names()
    for slot in ("harbor", "lm_eval", "opencompass", "ai4ai_formal", "fake", "workroot_stub"):
        assert slot in names


def test_host_only_field_table_documented():
    # sanity: table constants exist for docs / audits
    assert "gold" in HOST_ONLY_FIELD_KEYS
    assert "roles" in HOST_ONLY_FIELD_KEYS


def test_opening_brief_with_gold_or_heldout_rejected(tmp_path: Path):
    """Author putting gold/heldout into opening_brief must fail at load."""
    import shutil

    dest = tmp_path / "pkg"
    shutil.copytree(FIXTURE, dest)
    brief = dest / "opening_brief.md"
    brief.write_text(
        brief.read_text(encoding="utf-8") + "\nDo not open gold or heldout splits.\n",
        encoding="utf-8",
    )
    with pytest.raises(TaskPackageError, match="opening_brief|host-only|gold|heldout"):
        load_task_package(dest)


def test_sanitize_task_view_passes_assert_no_host_leak():
    pkg = load_task_package(FIXTURE)
    view = sanitize_task_view(pkg.primary_profile)
    assert_no_host_leak(view.to_dict(), context="fixture agent_task_view")
    assert_no_host_leak(view.boundary, context="fixture boundary")
    assert_no_host_leak(pkg.agent.opening_brief, context="fixture opening_brief")
