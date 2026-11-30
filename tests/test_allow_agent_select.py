"""Tests for explicit allow_agent_select stop option (replacing min_attempts: 23769)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from fakes import IdleEvaluationBackend
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.iteration_stop import IterationStop, budget_record, same_budget
from multivac_rsi.monitor import Monitor, SubmitRecord, TrajectoryJournal
from multivac_rsi.run_facts import FINISH_REQUEST, OPERATOR_FINISH
from multivac_rsi.runner.own_loop import run_owned_session

ROOT = Path(__file__).resolve().parents[1]
FORMAL_CONFIG = ROOT / "examples/run_configs/accept_19_tasr26_layer3_deepseek_dsh.json"

OPEN_NO_SELECT = {
    "mode": "score",
    "threshold": "none",
    "allow_agent_select": False,
    "idle": {"turns": 5, "seconds": 1800, "boundaries": 2, "on_exhausted": "escalate"},
}


# ---------------------------------------------------------------- parsing & budget record


def test_allow_agent_select_defaults_and_to_dict():
    default_stop = IterationStop()
    assert default_stop.allow_agent_select is True
    assert "allow_agent_select" not in default_stop.to_dict()

    for raw in (
        {"mode": "score", "threshold": "none"},
        {"mode": "attempts", "max_attempts": 3},
        {"mode": "wall_time", "wall_s": 60},
        {"mode": "agent_decides"},
        {"mode": "score", "threshold": "none", "allow_agent_select": True},
    ):
        parsed = IterationStop.from_mapping(raw)
        assert parsed.allow_agent_select is True
        assert "allow_agent_select" not in parsed.to_dict()

    for raw in (
        {"mode": "score", "threshold": "none", "allow_agent_select": False},
        {"mode": "attempts", "max_attempts": 3, "allow_agent_select": False},
        {"mode": "wall_time", "wall_s": 60, "allow_agent_select": False},
    ):
        parsed = IterationStop.from_mapping(raw)
        assert parsed.allow_agent_select is False
        dumped = parsed.to_dict()
        assert dumped["allow_agent_select"] is False
        assert IterationStop.from_mapping(dumped).to_dict() == dumped


@pytest.mark.parametrize("bad", [0, 1, "false", "true", "", None])
def test_allow_agent_select_rejects_non_bool(bad):
    with pytest.raises(ValueError, match="allow_agent_select"):
        IterationStop.from_mapping({"mode": "score", "threshold": "none", "allow_agent_select": bad})


def test_agent_decides_refuses_allow_agent_select_false():
    with pytest.raises(ValueError, match="agent_decides"):
        IterationStop.from_mapping({"mode": "agent_decides", "allow_agent_select": False})
    with pytest.raises(ValueError, match="agent_decides"):
        IterationStop(mode="agent_decides", allow_agent_select=False)


def test_budget_comparison_and_narrowing_for_allow_agent_select():
    allowed = {"mode": "score", "threshold": "none"}
    explicit_allowed = {"mode": "score", "threshold": "none", "allow_agent_select": True}
    disallowed = {"mode": "score", "threshold": "none", "allow_agent_select": False}

    assert same_budget(allowed, explicit_allowed) is True
    assert same_budget(allowed, disallowed) is False

    widened = budget_record(disallowed, allowed, configured_as="overrides.stop")
    assert widened["differs_from_package"] is True
    assert widened["narrowed"] is False

    # Even if declared had a higher min_attempts floor, disabling agent select is not narrowing.
    widened_over_floor = budget_record(
        disallowed,
        {"mode": "score", "threshold": "none", "min_attempts": 5},
        configured_as="overrides.stop",
    )
    assert widened_over_floor["narrowed"] is False

    narrowed = budget_record(allowed, disallowed, configured_as="overrides.stop")
    assert narrowed["differs_from_package"] is True
    assert narrowed["narrowed"] is True


# ---------------------------------------------------------------- EvalBroker guardrail


def _broker_with_stop(run_dir, monkeypatch, stop_raw):
    stop = IterationStop.from_mapping(stop_raw)
    journal = TrajectoryJournal(run_dir / "monitor_trajectory.jsonl", render_md=False)
    (run_dir / "control").mkdir(parents=True, exist_ok=True)
    broker = EvalBroker(
        profile=None,
        workroot=run_dir,
        monitor=Monitor(journal=journal),
        evaluation_backend=IdleEvaluationBackend(),
        iteration_stop=stop,
    )
    broker.evaluation_target = {
        "split": "validation",
        "metrics": [{"id": "score", "direction": "maximize", "public": True}],
    }
    broker._state_path = run_dir / "broker_state.json"
    monkeypatch.setattr(broker, "_refresh_evaluations", lambda: None)
    monkeypatch.setattr(broker, "_run_root", lambda: run_dir)
    monkeypatch.setattr(broker, "_persist_state", lambda: None)
    return broker


def _add_completed_attempt(broker, aid="att-1", score=10.0):
    broker._history.append(
        SubmitRecord(
            attempt_id=aid,
            kind="candidate",
            payload_sha256="0" * 64,
            saw_last_result=True,
            rationale="try",
            changed_surface="solver",
        )
    )
    broker._scores[aid] = score


def _write_finish_request(run_dir):
    path = run_dir.parent / FINISH_REQUEST
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": "multivac_rsi.finish_request.v1",
                "reason": OPERATOR_FINISH,
                "by": "tester",
                "via": "test",
                "at": 1000.0,
                "grace_s": 3600.0,
            }
        ),
        encoding="utf-8",
    )


def test_allow_agent_select_false_permits_submits_blocks_select_and_stands_down_on_finish(tmp_path, monkeypatch):
    broker = _broker_with_stop(
        tmp_path / "run1" / "heval",
        monkeypatch,
        {"mode": "score", "threshold": "none", "allow_agent_select": False},
    )
    assert broker.iteration_stop.min_attempts == 1

    # Submissions remain permitted (reject_submit returns None) across many attempts.
    for idx in range(5):
        _add_completed_attempt(broker, aid=f"att-{idx}", score=float(idx))
        assert broker.iteration_stop.reject_submit(completed_attempts=idx + 1, elapsed_s=10.0) is None

    # Agent request_final (candidate) is blocked.
    with pytest.raises(EvalBrokerError) as exc_cand:
        broker.request_final({"attempt_id": "att-4"})
    assert exc_cand.value.code == "policy"
    assert broker.selected_attempt_id is None

    # Agent request_final (reference / _keep_reference) is also blocked.
    broker._reference_candidates = {"base": (tmp_path / "ref.txt", "0" * 64)}
    broker._reference_attempts = {"base": "ref-1"}
    monkeypatch.setattr(EvalBroker, "attempt_status", lambda self, req: {"status": "completed"})
    with pytest.raises(EvalBrokerError) as exc_ref:
        broker.request_final({"reference_id": "base"})
    assert exc_ref.value.code == "policy"
    assert broker.selected_attempt_id is None

    # Host fallback designate_unselected remains unaffected.
    fallback_broker = _broker_with_stop(
        tmp_path / "run2" / "heval",
        monkeypatch,
        {"mode": "score", "threshold": "none", "allow_agent_select": False},
    )
    _add_completed_attempt(fallback_broker, aid="att-fb", score=42.0)
    assert fallback_broker.designate_unselected("att-fb")["selected_by"] == "host_fallback"

    # Operator finish_request stands down the block for both request_final and _keep_reference.
    _write_finish_request(tmp_path / "run1" / "heval")
    assert broker.request_final({"attempt_id": "att-4"}) == {"attempt_id": "att-4", "selected": True}

    ref_finish_broker = _broker_with_stop(
        tmp_path / "run3" / "heval",
        monkeypatch,
        {"mode": "score", "threshold": "none", "allow_agent_select": False},
    )
    _add_completed_attempt(ref_finish_broker, aid="att-x", score=1.0)
    ref_finish_broker._reference_candidates = {"base": (tmp_path / "ref.txt", "0" * 64)}
    ref_finish_broker._reference_attempts = {"base": "ref-1"}
    _write_finish_request(tmp_path / "run3" / "heval")
    assert ref_finish_broker.request_final({"reference_id": "base"}) == {
        "attempt_id": "ref-1",
        "reference_id": "base",
        "selected": True,
    }


def test_allow_agent_select_false_blocks_even_when_attempts_cap_reached(tmp_path, monkeypatch):
    broker = _broker_with_stop(
        tmp_path / "run_cap" / "heval",
        monkeypatch,
        {"mode": "attempts", "max_attempts": 2, "allow_agent_select": False},
    )
    _add_completed_attempt(broker, aid="att-1", score=1.0)
    _add_completed_attempt(broker, aid="att-2", score=2.0)
    with pytest.raises(EvalBrokerError) as exc:
        broker.request_final({"attempt_id": "att-2"})
    assert exc.value.code == "policy"
    _write_finish_request(tmp_path / "run_cap" / "heval")
    assert broker.request_final({"attempt_id": "att-2"})["selected"] is True


# ---------------------------------------------------------------- own_loop


def _always_stops(prompts, state, select_at):
    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            if len(prompts) == select_at:
                state["selected_attempt_id"] = "att-1"
            return SimpleNamespace(status="ok", messages=[SimpleNamespace(meta={"stop": True})])

    return Harness()


def test_own_loop_open_stop_with_allow_agent_select_false_keeps_research_open(tmp_path):
    prompts = []
    state = {"completed_attempts": 2, "feedback_read": True, "selected_attempt_id": None, "target_attempt_id": None}
    report = run_owned_session(
        _always_stops(prompts, state, 12),
        prompt="goal",
        workdir=tmp_path,
        progress_reader=lambda: state,
        stop=IterationStop.from_mapping(OPEN_NO_SELECT),
        continuation_retries=0,
        score_stop_retries=3,
        sleep=lambda s: None,
    )
    assert report["stop"] == "selected" and report["turns"] == 12
    assert all("The stop policy" in p for p in prompts[1:])


def test_own_loop_allow_agent_select_false_reaches_layer_and_counts_idle(tmp_path):
    prompts, holds = [], []
    state = {
        "completed_attempts": 2,
        "feedback_read": True,
        "selected_attempt_id": None,
        "target_attempt_id": None,
        "submissions": {"submitted": 2, "completed": 2},
    }

    def hold(stated=None):
        holds.append(stated)
        return None

    report = run_owned_session(
        _always_stops(prompts, state, 6),
        prompt="goal",
        workdir=tmp_path / "layered",
        progress_reader=lambda: state,
        stop=IterationStop.from_mapping(OPEN_NO_SELECT),
        continuation_retries=0,
        score_stop_retries=3,
        sleep=lambda s: None,
        layer_hold=hold,
    )
    assert report["stop"] == "selected"
    assert len(holds) == 5 and all("The stop policy" in stated for stated in holds)

    prompts2 = []
    state2 = {
        "completed_attempts": 2,
        "feedback_read": True,
        "selected_attempt_id": None,
        "target_attempt_id": None,
        "submissions": {"submitted": 2, "completed": 2},
    }
    now = [1_000_000.0]

    def clock():
        now[0] += 60.0
        return now[0]

    stop = IterationStop.from_mapping(
        {**OPEN_NO_SELECT, "idle": {"turns": 2, "seconds": 1, "boundaries": 2, "on_exhausted": "escalate"}}
    )
    run_owned_session(
        _always_stops(prompts2, state2, 8),
        prompt="goal",
        workdir=tmp_path / "idle",
        progress_reader=lambda: state2,
        stop=stop,
        continuation_retries=0,
        score_stop_retries=3,
        sleep=lambda s: None,
        wall_clock=clock,
    )
    assert any("idle report" in p for p in prompts2[1:])


def test_own_loop_capped_score_with_allow_agent_select_false_keeps_open_before_cap(tmp_path):
    prompts = []
    state = {"completed_attempts": 2, "feedback_read": True, "selected_attempt_id": None, "target_attempt_id": None}
    stop = IterationStop.from_mapping(
        {"mode": "score", "threshold": "none", "max_attempts": 50, "allow_agent_select": False}
    )
    report = run_owned_session(
        _always_stops(prompts, state, 6),
        prompt="goal",
        workdir=tmp_path,
        progress_reader=lambda: state,
        stop=stop,
        continuation_retries=0,
        score_stop_retries=2,
        sleep=lambda s: None,
    )
    assert report["stop"] == "selected" and report["turns"] == 6


# ---------------------------------------------------------------- formal config


def test_accept_19_uses_allow_agent_select_false_without_23769():
    raw_text = FORMAL_CONFIG.read_text(encoding="utf-8")
    assert "23769" not in raw_text
    config = json.loads(raw_text)
    l0_patch = config["task_setup"]["options"]["evaluation"]["options"]["base_patch"][2]
    stop = l0_patch["task_setup"]["options"]["overrides"]["stop"]
    assert stop["mode"] == "score"
    assert stop["threshold"] == "none"
    assert stop["allow_agent_select"] is False
    assert "min_attempts" not in stop
