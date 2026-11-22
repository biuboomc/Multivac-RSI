"""Both consoles can answer an outside step; before this, only a shell could.

A loop with a position the platform does not perform posts a request under the
run and waits for someone. ``python -m multivac_rsi.human_step report`` was the only
way to answer one, so a console could watch a run stop to ask a question and
have no way to reply -- the clearest hole in "the consoles do what the command
line does".
"""
import json
import time
from pathlib import Path

import pytest

from multivac_rsi import human_step
from multivac_rsi.human_step import (
    EvidenceKind,
    OutsideRequest,
    RUN_DESK,
    desk_for_run,
    pending_for_run,
)
from multivac_rsi.loop_structure import Performer


def an_asking_run(root: Path, name: str, step: str = "deploy-and-measure") -> Path:
    """A run directory with one open request on its desk, where a loop puts it."""
    run = root / name
    (run / "control").mkdir(parents=True)
    (run / "control/run_config.json").write_text(json.dumps({"package": "/p/demo"}),
                                                 encoding="utf-8")
    desk = desk_for_run(run)
    desk.open(OutsideRequest(step=step, operation="evaluate", performer=Performer.HUMAN,
                             asks="run the candidate against the live fleet and report p95",
                             metric="p95_latency_ms", objective="minimize",
                             evidence=EvidenceKind.REAL_DEPLOYMENT))
    return run


def test_the_desk_is_in_one_place_and_the_loop_host_uses_it(tmp_path):
    """A console looking in the wrong place shows an empty desk while a run waits."""
    assert RUN_DESK == ("loop", "desk")
    assert desk_for_run(tmp_path).root == tmp_path / "loop" / "desk"
    source = Path(human_step.__file__).resolve().parents[0] / "loop_host.py"
    text = source.read_text(encoding="utf-8")
    assert "desk_for_run(host.run_dir)" in text
    assert 'OutsideDesk(loop_dir / "desk")' not in text


def test_a_run_with_no_desk_asks_nothing(tmp_path):
    (tmp_path / "control").mkdir(parents=True)
    assert pending_for_run(tmp_path) == ()


def test_the_request_is_read_back_with_what_happens_if_nobody_answers(tmp_path):
    run = an_asking_run(tmp_path, "asking")
    (request,) = pending_for_run(run)
    assert request.step == "deploy-and-measure"
    assert request.metric == "p95_latency_ms"
    # The one thing a reader cannot work out for themselves.
    assert request.unreturned.value


def test_reporting_a_number_closes_the_request(tmp_path):
    run = an_asking_run(tmp_path, "asking")
    human_step.report(desk_for_run(run).root, "deploy-and-measure", value=182.5,
                      reported_by="a test")
    assert pending_for_run(run) == ()


def test_a_result_is_a_value_or_a_refusal_and_not_both(tmp_path):
    run = an_asking_run(tmp_path, "asking")
    with pytest.raises(human_step.HumanStepError):
        human_step.report(desk_for_run(run).root, "deploy-and-measure",
                          value=1.0, declined=True)


def test_the_page_answers_a_step_a_loop_is_actually_blocked_on(tmp_path):
    """The whole chain, with nothing standing in for anything.

    ``execute_outside_step`` opens the request and waits on the real desk; a
    real server on a real socket lists it and writes the answer; the step
    returns the value to the loop. Run on the host against the site's own
    runs root this took 2.9s to list 176 runs and the step came back with
    ``Outcome.RETURNED value=182.5 reported_by='an operator at the page'``.
    """
    import json as _json
    import threading
    import urllib.request

    from multivac_rsi.human_step import Outcome, execute_outside_step
    from multivac_rsi.loop_structure import Operation, Step
    from multivac_rsi.runs_web import serve

    run = tmp_path / "runs" / "blocked"
    (run / "control").mkdir(parents=True)
    (run / "control/run_config.json").write_text(_json.dumps({"package": "/p/demo"}),
                                                 encoding="utf-8")
    (tmp_path / "store").mkdir()
    operation = Operation(name="measure-on-the-fleet", performer=Performer.HUMAN,
                          options={"asks": "deploy the candidate and report p95",
                                   "metric": "p95_latency_ms", "objective": "minimize",
                                   "evidence_kind": "real_deployment", "deadline_s": 120.0})
    step = Step(round=1, position="experiment", index=0,
                operation="measure-on-the-fleet", performer=Performer.HUMAN)

    returned = {}

    def loop_side():
        returned["result"] = execute_outside_step(operation, step,
                                                  desk=desk_for_run(run), poll_s=0.05)

    service = serve(tmp_path / "runs", tmp_path / "store", allow_desk=True)
    worker = threading.Thread(target=loop_side, daemon=True)
    worker.start()
    try:
        seen = None
        for _ in range(200):
            with urllib.request.urlopen(service.url + "api/desk", timeout=20) as response:
                body = _json.load(response)
            if body["open"]:
                seen = body["open"][0]
                break
            time.sleep(0.05)
        assert seen, "the console never saw the request the loop was waiting on"
        assert seen["run"] == "blocked" and seen["metric"] == "p95_latency_ms"

        ask = urllib.request.Request(
            service.url + "api/desk",
            data=_json.dumps({"run": "blocked", "step": seen["step"], "value": 182.5,
                              "by": "an operator at the page"}).encode(),
            # The console's own header; a page on another site cannot set it.
            headers={"content-type": "application/json", "X-Multivac-Rsi-Console": "1"},
            method="POST")
        with urllib.request.urlopen(ask, timeout=20) as response:
            assert _json.load(response)["ok"] is True

        worker.join(timeout=30)
        assert not worker.is_alive(), "the loop step never came back"
        result = returned["result"]
        assert result.outcome is Outcome.RETURNED
        assert result.value == 182.5
        assert result.reported_by == "an operator at the page"
        assert pending_for_run(run) == ()
    finally:
        service.stop()
