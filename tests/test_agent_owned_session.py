from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from rsiplat.iteration_stop import IterationStop
from rsiplat.runner.own_loop import run_owned_session
from rsiplat.runner.main import select_loop_mode


def test_agent_owned_session_uses_only_agent_authored_next_prompt(tmp_path: Path):
    rsi = tmp_path / ".rsi"
    rsi.mkdir()
    prompts: list[str] = []

    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            if len(prompts) == 1:
                (rsi / "agent_next.json").write_text(
                    json.dumps({"prompt": "agent chose the next experiment"}), encoding="utf-8"
                )
            else:
                (rsi / "agent_next.json").write_text(json.dumps({"stop": True}), encoding="utf-8")
            return SimpleNamespace(status="ok", error=None)

    report = run_owned_session(
        Harness(), prompt="initial goal", workdir=tmp_path, session_id="s1",
        stop=IterationStop.from_mapping({"mode": "agent_decides"}),
    )
    assert report == {"stop": "agent", "turns": 2, "completed_attempts": 0}
    assert prompts == ["initial goal", "agent chose the next experiment"]


def test_agent_owned_session_enforces_attempt_cap_without_host_continuation(tmp_path: Path):
    rsi = tmp_path / ".rsi"
    rsi.mkdir()
    status = tmp_path / ".rsi_iteration_status.json"
    prompts: list[str] = []

    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            n = len(prompts)
            status.write_text(json.dumps({"completed_attempts": n, "feedback_read": True}))
            if n < 3:
                (rsi / "agent_next.json").write_text(
                    json.dumps({"prompt": f"agent step {n + 1}"}), encoding="utf-8"
                )
            return SimpleNamespace(status="ok", error=None)

    report = run_owned_session(
        Harness(), prompt="initial goal", workdir=tmp_path, session_id="s1",
        stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 2, "max_attempts": 2}),
    )
    assert report == {"stop": "attempts", "turns": 2, "completed_attempts": 2}
    assert prompts == ["initial goal", "agent step 2"]


def test_startup_ownership_selects_agent_loop_without_benchmark_logic():
    assert select_loop_mode({"run_intent": {"ownership": "agent_owned"}}) == "agent_owned"
    assert select_loop_mode({}) == "agent_owned"
    with pytest.raises(ValueError,match="only agent_owned"):
        select_loop_mode({"run_intent": {"ownership": "host_orchestrated"}})


@pytest.mark.parametrize("continuation,reason", [(None, "continuation_missing"), ("broken JSON", "continuation_invalid"), ('{"prompt":""}', "continuation_invalid")])
def test_missing_or_invalid_next_action_is_not_agent_stop(tmp_path, continuation, reason):
    class Harness:
        def run_turn(self, prompt, *, session_id):
            if continuation is not None:
                path = tmp_path / ".rsi" / "agent_next.json"
                path.parent.mkdir()
                path.write_text(continuation, encoding="utf-8")
            return SimpleNamespace(status="ok", error=None)
    report = run_owned_session(Harness(), prompt="goal", workdir=tmp_path, stop=IterationStop.from_mapping({"mode": "agent_decides"}))
    assert report["stop"] == reason
    assert report["turns"] == 1


def test_attempt_limit_does_not_invent_a_hidden_turn_limit(tmp_path):
    class Harness:
        turns = 0
        def run_turn(self, prompt, *, session_id):
            self.turns += 1
            path = tmp_path / ".rsi" / "agent_next.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps({"stop": True} if self.turns == 35 else {"prompt": "Agent continues its analysis"}), encoding="utf-8")
            return SimpleNamespace(status="ok", error=None)
    report = run_owned_session(Harness(), prompt="goal", workdir=tmp_path, stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 1, "max_attempts": 1}))
    assert report["stop"] == "agent"
    assert report["turns"] == 35


def test_trusted_progress_source_overrides_agent_writable_status(tmp_path):
    class Harness:
        turns = 0
        def run_turn(self, prompt, *, session_id):
            self.turns += 1
            rsi = tmp_path / ".rsi"
            rsi.mkdir(exist_ok=True)
            (rsi / "iteration_status.json").write_text(json.dumps({"completed_attempts": 999, "feedback_read": True}), encoding="utf-8")
            (rsi / "agent_next.json").write_text(json.dumps({"prompt": "Agent continues"}), encoding="utf-8")
            return SimpleNamespace(status="ok", error=None)
    harness = Harness()
    report = run_owned_session(harness, prompt="goal", workdir=tmp_path,
                              stop=IterationStop.from_mapping({"mode": "attempts", "max_attempts": 1}),
                              progress_reader=lambda: {"completed_attempts": int(harness.turns >= 2), "feedback_read": harness.turns >= 2})
    assert report["turns"] == 2
    assert report["completed_attempts"] == 1


def test_restart_after_frozen_deadline_does_not_launch_another_model_turn(tmp_path):
    now=[1000];calls=[]
    class Harness:
        def run_turn(self,prompt,*,session_id):
            calls.append(prompt);now[0]=1061
            return SimpleNamespace(status='ok',error=None)
    stop=IterationStop.from_mapping({'mode':'wall_time','wall_s':60})
    kwargs={'prompt':'goal','workdir':tmp_path,'stop':stop,'deadline_at':1060,
        'budget_deadline_at':1600,'wall_clock':lambda:now[0],
        'progress_reader':lambda:{'completed_attempts':1,'feedback_read':True}}
    first=run_owned_session(Harness(),**kwargs)
    second=run_owned_session(Harness(),**kwargs)
    assert first=={'stop':'wall_time','turns':1,'completed_attempts':1}
    assert second=={'stop':'wall_time','turns':0,'completed_attempts':1}
    assert calls==['goal']


def test_budget_deadline_stops_agent_decides_without_inventing_attempt_cap(tmp_path):
    class Harness:
        def run_turn(self,*args,**kwargs):pytest.fail('expired run made a model request')
    report=run_owned_session(Harness(),prompt='goal',workdir=tmp_path,
        stop=IterationStop.from_mapping({'mode':'agent_decides'}),budget_deadline_at=1000,
        wall_clock=lambda:1001,progress_reader=lambda:{'completed_attempts':35})
    assert report=={'stop':'budget_exhausted','turns':0,'completed_attempts':35}


def test_earliest_authoritative_deadline_wins_and_workspace_cannot_reset_it(tmp_path):
    rsi=tmp_path/'.rsi';rsi.mkdir()
    (rsi/'inventory.json').write_text(json.dumps({'iteration_stop':{'mode':'wall_time','wall_s':999999},
        'iteration_deadline_at':999999}))
    class Harness:
        def run_turn(self,*args,**kwargs):pytest.fail('workspace hint extended frozen deadline')
    report=run_owned_session(Harness(),prompt='goal',workdir=tmp_path,
        stop=IterationStop.from_mapping({'mode':'wall_time','wall_s':600}),deadline_at=1600,
        budget_deadline_at=1100,wall_clock=lambda:1200)
    assert report['stop']=='budget_exhausted' and report['turns']==0


@pytest.mark.parametrize('deadline',[True,-1,float('nan'),float('inf'),'1600'])
def test_invalid_deadline_refused_before_driver_call(tmp_path,deadline):
    with pytest.raises(ValueError,match='finite wall-clock'):
        run_owned_session(None,prompt='goal',workdir=tmp_path,stop=IterationStop(),budget_deadline_at=deadline)


def test_expired_deadline_preserves_unknown_progress_when_gate_unreachable(tmp_path):
    def unavailable():raise RuntimeError('unreachable Gate')
    report=run_owned_session(None,prompt='goal',workdir=tmp_path,
        stop=IterationStop.from_mapping({'mode':'agent_decides'}),budget_deadline_at=1000,
        wall_clock=lambda:1001,progress_reader=unavailable)
    assert report=={'stop':'budget_exhausted','turns':0,'completed_attempts':None}
