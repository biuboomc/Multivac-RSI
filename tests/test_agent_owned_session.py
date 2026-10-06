from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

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
    status = rsi / "iteration_status.json"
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
    assert select_loop_mode({"evaluation_goals": {"ownership": "host_orchestrated"}}) == "host_orchestrated"
