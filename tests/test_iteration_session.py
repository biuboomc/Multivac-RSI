"""The outer loop keeps one worker Agent session until its stop policy."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from rsiplat.iteration_stop import IterationStop
from rsiplat.runner.iteration_session import run_iteration_session


def test_attempt_policy_continues_same_agent_for_five_feedback_rounds(tmp_path: Path):
    progress = tmp_path / "mount_space" / ".rsi" / "iteration_status.json"
    progress.parent.mkdir(parents=True)
    prompts = []
    sessions = []

    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            sessions.append(session_id)
            progress.write_text(json.dumps({"completed_attempts": len(prompts), "feedback_read": True}))
            return SimpleNamespace(status="ok", error=None)

    stop = IterationStop.from_mapping({"mode": "attempts", "min_attempts": 5, "max_attempts": 5})
    report = run_iteration_session(
        Harness(), prompt="start", workdir=tmp_path, session_id="gpqa", stop=stop,
    )
    assert report == {"stop": "attempts", "turns": 5, "completed_attempts": 5}
    assert sessions == ["gpqa"] * 5
    assert "1/5 weight evaluations" in prompts[1]


def test_submitted_result_must_be_read_before_next_round_or_stop(tmp_path: Path):
    progress = tmp_path / "mount_space" / ".rsi" / "iteration_status.json"
    progress.parent.mkdir(parents=True)
    prompts = []

    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            # Simulate the fourth submission, then reading its feedback,
            # then the fifth submission and its feedback.
            states = [(4, False), (4, True), (5, False), (5, True)]
            count, read = states[len(prompts) - 1]
            progress.write_text(json.dumps({"completed_attempts": count, "feedback_read": read}))
            return SimpleNamespace(status="ok", error=None)

    stop = IterationStop.from_mapping({"mode": "attempts", "min_attempts": 5, "max_attempts": 5})
    report = run_iteration_session(Harness(), prompt="resume", workdir=tmp_path, session_id="gpqa", stop=stop)
    assert report == {"stop": "attempts", "turns": 4, "completed_attempts": 5}
    assert "feedback has NOT been read" in prompts[1]
    assert "4/5 weight evaluations with feedback read" in prompts[2]
    assert "feedback has NOT been read" in prompts[3]


def test_agent_decides_mode_requires_explicit_stop_file(tmp_path: Path):
    progress = tmp_path / "mount_space" / ".rsi" / "iteration_status.json"
    progress.parent.mkdir(parents=True)
    (tmp_path / ".rsi").mkdir()
    calls = []

    class Harness:
        def run_turn(self, prompt, *, session_id):
            calls.append(prompt)
            progress.write_text(json.dumps({"completed_attempts": len(calls)}))
            if len(calls) == 2:
                (tmp_path / ".rsi" / "iteration_stop.json").write_text('{"stop":true}')
            return SimpleNamespace(status="ok", error=None)

    report = run_iteration_session(
        Harness(), prompt="start", workdir=tmp_path, session_id="gpqa",
        stop=IterationStop.from_mapping({"mode": "agent_decides"}),
    )
    assert report == {"stop": "agent", "turns": 2, "completed_attempts": 2}


def test_model_turn_failure_resumes_existing_checkpoint_without_duplicate_training(tmp_path: Path):
    progress = tmp_path / "mount_space" / ".rsi" / "iteration_status.json"
    progress.parent.mkdir(parents=True)
    prompts = []

    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            if len(prompts) == 1:
                progress.write_text(json.dumps({"completed_attempts": 1, "feedback_read": True}))
                return SimpleNamespace(status="error", error="model turn failed")
            assert "checkpoint for the next round may already be trained" in prompt
            assert session_id == "same-session"
            progress.write_text(json.dumps({"completed_attempts": 2, "feedback_read": True}))
            return SimpleNamespace(status="ok", error=None)

    report = run_iteration_session(
        Harness(), prompt="start", workdir=tmp_path, session_id="same-session",
        stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 2, "max_attempts": 2}),
    )
    assert report == {"stop": "attempts", "turns": 2, "completed_attempts": 2}


def test_final_feedback_closes_even_if_codex_teardown_fails(tmp_path: Path):
    progress = tmp_path / "mount_space" / ".rsi" / "iteration_status.json"
    progress.parent.mkdir(parents=True)

    class Harness:
        def run_turn(self, prompt, *, session_id):
            progress.write_text(json.dumps({"completed_attempts": 5, "feedback_read": True}))
            return SimpleNamespace(status="error", error="model teardown failed")

    report = run_iteration_session(
        Harness(), prompt="start", workdir=tmp_path, session_id="gpqa",
        stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 5, "max_attempts": 5}),
    )
    assert report == {"stop": "attempts", "turns": 1, "completed_attempts": 5}


def test_repeated_model_turn_failures_stop_boundedly(tmp_path: Path):
    class Harness:
        def run_turn(self, prompt, *, session_id):
            return SimpleNamespace(status="error", error="model failed")

    report = run_iteration_session(
        Harness(), prompt="start", workdir=tmp_path, session_id="gpqa",
        stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 5, "max_attempts": 5}),
    )
    assert report["stop"] == "turn_error"
    assert report["turns"] == 3


def test_code_task_uses_configured_revision_and_final_selection(tmp_path: Path):
    inventory = tmp_path / ".rsi"
    inventory.mkdir()
    (inventory / "inventory.json").write_text(json.dumps({
        "submission_kind": "code", "require_final_selection": True,
        "revision_instructions": "Revise the solver source from aggregate feedback.",
    }))
    progress = tmp_path / "mount_space/.rsi/iteration_status.json"
    progress.parent.mkdir(parents=True)
    prompts = []
    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            turn = len(prompts)
            progress.write_text(json.dumps({"completed_attempts": min(turn, 2),
                                           "feedback_read": True, "selected": turn == 3}))
            return SimpleNamespace(status="ok")
    report = run_iteration_session(
        Harness(), prompt="start", workdir=tmp_path, session_id="code-task",
        stop=IterationStop.from_mapping({"mode": "attempts", "min_attempts": 2, "max_attempts": 2}),
    )
    assert report["stop"] == "selected"
    assert "Revise the solver source" in prompts[1]
    assert "request-final" in prompts[2]
    assert all("GPQA" not in prompt and "MiniCPM" not in prompt for prompt in prompts)
