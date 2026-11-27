"""The report a post-hoc finalize hands the online finalization.

The online finalization does not ask whether the run failed; it asks how it
ended. `configured.finalize` and `_finalized_report` compare `report["stop"]`
against the infrastructure, operator-finish and budget stops, read
`report["session_stop"]` through the session wall clock and
`report["loop"]["stopped"]` through the loop wall deadline, and let the gate's
own `selected_attempt_id` decide whether a selection has to be honoured.

So a two-key report would not be "minimal", it would be wrong: every post-hoc
finalize would land on `unselected_fallback` whatever the run did. These tests
pin the opposite property -- each key comes from the run's own record, and a
key that is not on disk refuses by name instead of taking a default. The
wall-deadline fixture is here for exactly that reason: that run's ending must
reach the online branch verbatim, so that it can take the hand-over path
rather than the fallback.
"""
import json

import pytest

from multivac_rsi import post_hoc_finalize as post_hoc
from test_post_hoc_finalize_admission import authorized, write_run

WALL_DEADLINE = "loop wall deadline reached"


def admission_for(run):
    return post_hoc.admit(run, budget=authorized())


def test_the_report_is_read_out_of_the_run_not_assumed(tmp_path):
    """`acc11o-1124a`'s own ending, key by key."""
    run = write_run(tmp_path / "acc11o")
    assert post_hoc.reconstructed_report(admission_for(run)) == {
        "ok": False,
        "stop": "staging_error",
        "agent_stop": "not_started",
        "session_stop": "not_started",
        "loop": {"stopped": "evaluation attempt limit reached (30)", "rounds_run": 30},
        "completed_attempts": 30,
    }


def test_a_wall_deadline_run_reports_its_own_ending_and_not_the_fallback(tmp_path):
    """The negative fixture: this one must not look like the attempt-limit run.

    A loop that stopped on its wall deadline reaches the online branch as that
    string, which is what lets `_loop_wall_deadline` take the hand-over path.
    If this key were defaulted or dropped, the run would be finalized as though
    it had run out its attempts.
    """
    run = write_run(tmp_path / "walled")
    summary = json.loads((run / "loop" / "summary.json").read_text(encoding="utf-8"))
    summary["stopped"] = WALL_DEADLINE
    (run / "loop" / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    report = post_hoc.reconstructed_report(admission_for(run))
    assert report["loop"]["stopped"] == WALL_DEADLINE
    assert report["stop"] == "staging_error"


@pytest.mark.parametrize("key,drop", [
    ("session_stop", ("control/monitor_result.json", "agent_session", "session_stop")),
    ("ok", ("control/result.json", "run_verdict", "ok")),
    ("stop", ("control/result.json", "run_verdict", "stop")),
    ("agent_stop", ("control/result.json", "run_verdict", "agent_stop")),
])
def test_a_key_that_is_not_on_disk_refuses_by_name(tmp_path, key, drop):
    run = write_run(tmp_path / "missing")
    path, *fields = drop
    document = json.loads((run / path).read_text(encoding="utf-8"))
    target = document
    for field in fields[:-1]:
        target = target[field]
    del target[fields[-1]]
    if path == "control/result.json":
        # `verdict` is the fallback reader; this is about the key being gone.
        document.pop("verdict", None)
    (run / path).write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.reconstructed_report(admission_for(run))
    assert caught.value.reason == "report_not_reconstructible"
    assert caught.value.detail["key"] == key
    # The refusal says where it looked, so an operator can go and see.
    where = next(source for name, source, _f in post_hoc.REPORT_SOURCES if name == key)
    assert where in str(caught.value)


def test_a_run_with_no_monitor_result_refuses_rather_than_default(tmp_path):
    run = write_run(tmp_path / "nomonitor")
    (run / "control" / "monitor_result.json").unlink()
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.reconstructed_report(admission_for(run))
    assert caught.value.reason == "report_not_reconstructible"


def test_the_attempt_count_is_carried_when_it_is_there_and_not_invented(tmp_path):
    run = write_run(tmp_path / "nocount")
    document = json.loads((run / "control" / "monitor_result.json").read_text(encoding="utf-8"))
    del document["agent_session"]["completed_attempts"]
    (run / "control" / "monitor_result.json").write_text(json.dumps(document), encoding="utf-8")
    report = post_hoc.reconstructed_report(admission_for(run))
    assert "completed_attempts" not in report
    assert report["loop"]["rounds_run"] == 30


def test_every_key_the_table_names_is_in_the_report(tmp_path):
    """The table is the documentation; this is what keeps it true."""
    run = write_run(tmp_path / "acc11o")
    report = post_hoc.reconstructed_report(admission_for(run))
    for name, _source, _field in post_hoc.REPORT_SOURCES:
        head, _, tail = name.partition(".")
        assert head in report
        if tail:
            assert tail in report[head]
