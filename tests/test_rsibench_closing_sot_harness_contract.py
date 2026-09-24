"""Contract: package-1 closing SoT requires harness trajectory (close_loop ≠ closing).

Pure verification-side tests — no GPU, no live HEVAL, no package-2–4 changes.
Does **not** claim package-1 is closed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsiplat.closing_sot import (
    CLOSE_LOOP_SUMMARY_SCHEMA,
    assert_closing_sot_has_harness_trajectory,
    assess_closing_sot,
    detect_close_loop_artifacts,
    has_harness_trajectory,
    package_docs_closing_contract_phrases,
)

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "examples" / "task_packages" / "rsibench_gpqa_diamond"
LIVE_CLOSE_LOOP = ROOT / "artifacts" / "rsibench-gpqa-minicpm-close-loop"


def _write_close_loop_only(tmp: Path) -> Path:
    """Minimal pathway-only close_loop artifact tree (no harness trajectory)."""
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "summary.json").write_text(
        json.dumps(
            {
                "schema": CLOSE_LOOP_SUMMARY_SCHEMA,
                "mode": "serve_heval",
                "before_agg": 0.5,
                "after_agg": 0.43,
                "NOTE": "pathway-only — NOT package-1 closing",
            }
        ),
        encoding="utf-8",
    )
    (tmp / "serve_heval_summary.json").write_text(
        json.dumps({"before_agg": 0.5, "after_agg": 0.43, "n": 100}),
        encoding="utf-8",
    )
    return tmp


def _write_harness_trajectory(tmp: Path) -> Path:
    """Minimal harness SoT markers: session attach + gate trail with last-result."""
    tmp.mkdir(parents=True, exist_ok=True)
    rsi = tmp / ".rsi"
    rsi.mkdir(parents=True, exist_ok=True)
    (rsi / "harness_attached").write_text("true\n", encoding="utf-8")
    (rsi / "harness_generation").write_text("gen-test\n", encoding="utf-8")
    (tmp / ".rsi-harness").write_text("stub\n", encoding="utf-8")
    (tmp / "harness").mkdir(exist_ok=True)
    (tmp / "harness" / "stub").mkdir(exist_ok=True)
    (tmp / "gate_audit.jsonl").write_text(
        json.dumps({"op": "eval.task_view", "ok": True})
        + "\n"
        + json.dumps({"op": "eval.last_result", "ok": True, "aggregate": 0.1})
        + "\n",
        encoding="utf-8",
    )
    return tmp


def test_close_loop_only_dir_is_not_closing(tmp_path: Path):
    art = _write_close_loop_only(tmp_path / "rsibench-gpqa-minicpm-close-loop")
    assert detect_close_loop_artifacts(art) is True
    assert has_harness_trajectory(art) is False
    assert assert_closing_sot_has_harness_trajectory(art) is False

    verdict = assess_closing_sot(art)
    assert verdict.closing_eligible is False
    assert verdict.ok is False
    assert verdict.has_close_loop_artifacts is True
    assert verdict.has_harness_trajectory is False
    assert "FAIL" in verdict.reason
    assert "pathway-only" in verdict.reason or "close_loop" in verdict.reason


def test_harness_trajectory_dir_passes_trajectory_gate(tmp_path: Path):
    art = _write_harness_trajectory(tmp_path / "harness-closing-sot")
    assert assert_closing_sot_has_harness_trajectory(art) is True
    verdict = assess_closing_sot(art)
    assert verdict.closing_eligible is True
    assert verdict.has_harness_trajectory is True
    assert "not a package-1 closing claim" in verdict.reason


def test_close_loop_plus_harness_still_needs_trajectory_present(tmp_path: Path):
    """Scores in summary do not close; harness markers still required."""
    art = _write_close_loop_only(tmp_path / "mixed")
    # Without harness → FAIL even with pretty scores.
    assert assess_closing_sot(art).closing_eligible is False
    _write_harness_trajectory(art)
    v = assess_closing_sot(art)
    assert v.has_close_loop_artifacts is True
    assert v.has_harness_trajectory is True
    assert v.closing_eligible is True  # trajectory gate only


def test_empty_dir_fails(tmp_path: Path):
    d = tmp_path / "empty"
    d.mkdir()
    v = assess_closing_sot(d)
    assert v.closing_eligible is False
    assert assert_closing_sot_has_harness_trajectory(d) is False


def test_missing_path_fails(tmp_path: Path):
    v = assess_closing_sot(tmp_path / "nope")
    assert v.closing_eligible is False


@pytest.mark.skipif(not LIVE_CLOSE_LOOP.is_dir(), reason="live close_loop artifact absent")
def test_live_close_loop_artifact_is_pathway_only_not_closing():
    """Real tip pathway dump must not pass as closing SoT."""
    assert detect_close_loop_artifacts(LIVE_CLOSE_LOOP) is True
    # May or may not have incidental files; closing requires harness markers.
    # Known tip layout is serve_heval + summary without harness session.
    if not has_harness_trajectory(LIVE_CLOSE_LOOP):
        v = assess_closing_sot(LIVE_CLOSE_LOOP)
        assert v.closing_eligible is False
        assert assert_closing_sot_has_harness_trajectory(LIVE_CLOSE_LOOP) is False


@pytest.mark.parametrize("doc_name", sorted(package_docs_closing_contract_phrases()))
def test_package_docs_nail_script_ne_closing(doc_name: str):
    path = PKG / doc_name
    assert path.is_file(), f"missing {path}"
    text = path.read_text(encoding="utf-8")
    for phrase in package_docs_closing_contract_phrases()[doc_name]:
        assert phrase in text, f"{doc_name} missing required phrase: {phrase!r}"


def test_docs_forbid_keepgoal_own_loop_as_closing_narrative():
    status = (PKG / "STATUS.md").read_text(encoding="utf-8")
    brief = (PKG / "opening_brief.md").read_text(encoding="utf-8")
    checklist = (PKG / "RSIBENCH_GPQA_REAL_RUN_CHECKLIST.md").read_text(encoding="utf-8")
    blob = status + "\n" + brief + "\n" + checklist
    assert "KeepGoal" in blob
    assert "own-loop" in blob
    # Explicit: script / close_loop ≠ 关单
    assert "不算包1关单" in status or "不算关单" in brief
    assert "pathway-only" in blob
    assert "harness" in blob.lower()

def test_pack1_agentgate_gpu_self_declare_surface():
    """Pack1: CPU-session main agent may lease train GPU<=1 via AgentGate; docs nail it."""
    from rsiplat.spec import Role
    from rsiplat.task_package import load_task_package

    pkg = load_task_package(PKG)
    ts = pkg.host.task_spec
    assert Role.TRAIN in ts.agent_requestable
    assert ts.roles[Role.TRAIN].max_gpu == 1
    assert ts.roles[Role.AGENT].max_gpu == 0
    assert ts.budget.max_gpu_per_lease == 1
    note = str(ts.extra.get("NOTE_agentgate_gpu") or "")
    assert "AgentGate" in note
    assert "forbidden" in note.lower() or "禁止" in note

    brief = (PKG / "opening_brief.md").read_text(encoding="utf-8")
    assert "AgentGate" in brief
    assert "lease request" in brief
    assert "禁止外环" in brief or "外环" in brief

    skill = (
        ROOT / "src" / "rsiplat" / "runner" / "skills_data" / "rsiplat-compute.md"
    ).read_text(encoding="utf-8")
    assert "rsiplat lease" in skill
    assert "AgentGate" in skill or "RSI_AGENT_GATE" in skill
    assert "proxy-submit" in skill or "outer" in skill.lower()

