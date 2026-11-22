"""Starting and stopping a run from a console, with what it refuses."""

from __future__ import annotations

import json
import os
import signal
from pathlib import Path

import pytest

from multivac_rsi.run_control import (ControlError, clone, controller, launch_inputs,
                                 plan_launch, stop)


@pytest.fixture()
def site(tmp_path):
    (tmp_path / "runs").mkdir()
    (tmp_path / "records").mkdir()
    return {"runs_root": str(tmp_path / "runs"), "records_root": str(tmp_path / "records")}


def record(site, run_id: str, payload: dict, name: str = "controller.json") -> Path:
    directory = Path(site["records_root"]) / run_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(payload), encoding="utf-8")
    return directory


@pytest.mark.parametrize("run_id", ["../escape", "a/b", "", "-leading", "x" * 200, "has space"])
def test_a_run_id_that_is_not_one_never_becomes_a_path(site, run_id):
    """Everything here joins a run id onto a root, so this is the only guard."""
    with pytest.raises(ControlError):
        plan_launch(site, "anything", run_id)


def test_a_launch_is_refused_for_a_run_config_that_does_not_exist(site):
    with pytest.raises(ControlError, match="unknown run config"):
        plan_launch(site, "no_such_example", "fresh-run")


def test_a_launch_is_refused_where_a_run_already_is(site, monkeypatch):
    monkeypatch.setattr("multivac_rsi.run_control.examples", lambda repo=None: ["demo"])
    (Path(site["runs_root"]) / "taken").mkdir()
    with pytest.raises(ControlError, match="already exists"):
        plan_launch(site, "demo", "taken")


def test_a_launch_is_refused_where_a_launch_record_already_is(site, monkeypatch):
    """The record outlives a deleted run, and reusing its id would write into it."""
    monkeypatch.setattr("multivac_rsi.run_control.examples", lambda repo=None: ["demo"])
    record(site, "recorded", {"pid": 1})
    with pytest.raises(ControlError, match="launch record"):
        plan_launch(site, "demo", "recorded")


def test_a_launch_is_refused_below_the_sites_free_space_floor(site, monkeypatch):
    monkeypatch.setattr("multivac_rsi.run_control.examples", lambda repo=None: ["demo"])
    monkeypatch.setattr("multivac_rsi.storage.free_bytes", lambda path: 10)
    site["storage"] = {"min_free_bytes": 1_000_000_000}
    with pytest.raises(ControlError, match="free-space floor"):
        plan_launch(site, "demo", "fresh-run")


def test_a_controller_that_was_never_recorded_reads_as_absent_not_as_an_error(site):
    assert controller(site, "nothing-here") == {"recorded": False, "alive": False}


def test_a_recorded_controller_that_has_gone_is_not_alive(site):
    record(site, "finished", {"pid": 999_999_998, "started": "2026-10-28T00:00:00+08:00"})
    state = controller(site, "finished")
    assert state["recorded"] and not state["alive"]


def test_this_process_counts_as_a_live_controller(site):
    record(site, "live", {"pid": os.getpid()})
    assert controller(site, "live")["alive"] is True


def test_stopping_sends_one_sigterm_and_never_a_second(site, monkeypatch):
    """run_config unwinds through cleanup on the first signal and treats a
    second as fatal, so a console that escalates would lose the cleanup."""
    record(site, "live", {"pid": os.getpid()})
    sent = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append((pid, sig)))
    result = stop(site, "live")
    assert result["signalled"] is True
    # One SIGTERM; the liveness probes are signal 0 and change nothing.
    assert [sig for _pid, sig in sent if sig != 0] == [signal.SIGTERM]
    assert signal.SIGKILL not in [sig for _pid, sig in sent]


def test_stopping_a_controller_that_is_already_gone_is_not_an_error(site):
    record(site, "finished", {"pid": 999_999_998})
    result = stop(site, "finished")
    assert result["signalled"] is False and "already gone" in result["note"]


def test_stopping_what_was_never_launched_says_so(site):
    with pytest.raises(ControlError, match="no controller was recorded"):
        stop(site, "never-launched")


def test_a_run_that_predates_recorded_inputs_cannot_be_repeated(site):
    """Launches wrote the bound configuration and the pid, and the example name
    went to stdout, so until that was recorded there is nothing to repeat."""
    record(site, "old-run", {"pid": 1})
    assert launch_inputs(site, "old-run") is None
    with pytest.raises(ControlError, match="no recorded launch inputs"):
        clone(Path("site.json"), site, "old-run", "old-run-again")


def test_recorded_inputs_are_what_a_repeat_launches(site, monkeypatch):
    record(site, "has-inputs", {"schema_version": "multivac_rsi.launch_inputs.v1",
                                "example": "layered_demo", "patches": ["agent_codex"],
                                "parent_run": None, "from_node": None}, "launch_inputs.json")
    seen = {}

    def fake_launch(site_path, site_data, example, run_id, **kwargs):
        seen.update({"example": example, "run_id": run_id, **kwargs})
        return {"ok": True}

    monkeypatch.setattr("multivac_rsi.run_control.launch", fake_launch)
    clone(Path("site.json"), site, "has-inputs", "a-repeat", check_only=True)
    assert seen["example"] == "layered_demo" and seen["run_id"] == "a-repeat"
    assert seen["patches"] == ("agent_codex",) and seen["check_only"] is True


def test_the_launch_script_records_what_it_was_given():
    """Read off the script, because the record is what makes a repeat possible."""
    script = (Path(__file__).parents[1] / "scripts/launch_example.py").read_text(encoding="utf-8")
    assert "launch_inputs.json" in script
    for field in ('"example": args.example', '"patches": list(args.patch)',
                  '"parent_run": args.parent_run', '"from_node": args.from_node'):
        assert field in script, field


def test_the_examples_and_fragments_offered_are_the_ones_on_disk():
    from multivac_rsi.run_control import examples, fragments
    root = Path(__file__).parents[1] / "examples"
    assert set(examples()) == {p.stem for p in (root / "run_configs").glob("*.json")}
    assert set(fragments()) == {p.stem for p in (root / "config_fragments").glob("*.json")}
    assert examples() == sorted(examples())


def test_a_stop_leaves_who_asked_beside_the_run_before_it_signals(site, monkeypatch):
    """A SIGTERM carries no sender: an operator's stop was recorded as stop null
    and the run listed as active. The request is written before the signal."""
    record(site, "live", {"pid": os.getpid()})
    run = Path(site["runs_root"]) / "live"
    (run / "control").mkdir(parents=True)
    seen = []

    def kill(pid, sig):
        if sig == signal.SIGTERM:
            seen.append((run / "control/stop_request.json").is_file())

    monkeypatch.setattr(os, "kill", kill)
    result = stop(site, "live", via="terminal console", by="someone")
    assert seen == [True], "the request is there when the controller unwinds"
    request = json.loads((run / "control/stop_request.json").read_text(encoding="utf-8"))
    assert request["reason"] == "operator_stop" and request["by"] == "someone"
    assert request["via"] == "terminal console" and isinstance(request["at"], float)
    assert result["stop_request"].endswith("stop_request.json")
