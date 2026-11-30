"""A score stop with no target and no cap: the Agent asking to stop ends nothing."""
from __future__ import annotations

from types import SimpleNamespace

from multivac_rsi.iteration_stop import IterationStop
from multivac_rsi.runner.own_loop import run_owned_session

OPEN = {"mode": "score", "threshold": "none", "min_attempts": 23769,
        "idle": {"turns": 5, "seconds": 1800, "boundaries": 2, "on_exhausted": "escalate"}}


def _always_stops(prompts, state, select_at):
    class Harness:
        def run_turn(self, prompt, *, session_id):
            prompts.append(prompt)
            if len(prompts) == select_at:
                # Something other than the Agent's asking ends it (here, a select
                # the test grants), so the test can see how far the session went.
                state["selected_attempt_id"] = "att-1"
            return SimpleNamespace(status="ok", messages=[SimpleNamespace(meta={"stop": True})])
    return Harness()


def test_asking_to_stop_past_the_retry_bound_does_not_end_an_open_score_stop(tmp_path):
    prompts = []
    state = {"completed_attempts": 2, "feedback_read": True, "selected_attempt_id": None,
             "target_attempt_id": None}
    report = run_owned_session(_always_stops(prompts, state, 12), prompt="goal", workdir=tmp_path,
                               progress_reader=lambda: state, stop=IterationStop.from_mapping(OPEN),
                               continuation_retries=0, score_stop_retries=3, sleep=lambda s: None)
    # Bounded, the fourth stop in a row ended the session as selection_missing.
    assert report["stop"] == "selected" and report["turns"] == 12
    assert all("The stop policy" in prompt for prompt in prompts[1:])


def test_an_open_score_stops_asking_reaches_the_layers_above(tmp_path):
    prompts, holds = [], []
    state = {"completed_attempts": 2, "feedback_read": True, "selected_attempt_id": None,
             "target_attempt_id": None}

    def hold(stated=None):
        holds.append(stated)
        return None
    report = run_owned_session(_always_stops(prompts, state, 6), prompt="goal", workdir=tmp_path,
                               progress_reader=lambda: state, stop=IterationStop.from_mapping(OPEN),
                               continuation_retries=0, score_stop_retries=3, sleep=lambda s: None,
                               layer_hold=hold)
    assert report["stop"] == "selected"
    # Every refused stop went past the layer link, which is where the base run's
    # idle bound is counted and escalated in a stack.
    assert len(holds) == 5 and all("The stop policy" in stated for stated in holds)


def test_an_open_score_stops_asking_is_counted_as_idle_without_a_layer(tmp_path):
    prompts = []
    state = {"completed_attempts": 2, "feedback_read": True, "selected_attempt_id": None,
             "target_attempt_id": None, "submissions": {"submitted": 2, "completed": 2}}
    stop = IterationStop.from_mapping({**OPEN, "idle": {"turns": 2, "seconds": 1, "boundaries": 2,
                                                        "on_exhausted": "escalate"}})
    now = [1_000_000.0]

    def clock():
        now[0] += 60.0
        return now[0]
    run_owned_session(_always_stops(prompts, state, 8), prompt="goal", workdir=tmp_path,
                      progress_reader=lambda: state, stop=stop, continuation_retries=0,
                      score_stop_retries=3, sleep=lambda s: None, wall_clock=clock)
    assert any("idle report" in prompt for prompt in prompts[1:])


def test_a_score_stop_with_a_cap_keeps_its_early_stop_bound(tmp_path):
    prompts = []
    state = {"completed_attempts": 2, "feedback_read": True, "selected_attempt_id": None,
             "target_attempt_id": None}
    stop = IterationStop.from_mapping({"mode": "score", "threshold": "none", "max_attempts": 50})
    report = run_owned_session(_always_stops(prompts, state, 99), prompt="goal", workdir=tmp_path,
                               progress_reader=lambda: state, stop=stop, continuation_retries=0,
                               score_stop_retries=3, sleep=lambda s: None)
    assert report == {"stop": "selection_missing", "turns": 4, "completed_attempts": 2}
