"""A configured loop holds its finished round for the layer above it.

A base task's Agent already does this through the Agent Gate: ``turn_end``
answers ``hold`` after a completed round and ``check_round_start`` refuses the
operations that would begin another one. A configured loop reaches none of
that -- its evaluation is the framework's own ``broker.submit_attempt`` with
``Requester.HOST`` -- so before this a layer over a configured loop waited at a
boundary nothing ever opened while the loop below ran every round past it.

These tests ask the two separate questions: does the hold itself behave (held
until released, ended by a controller stop, recorded either way), and does the
round loop hold for the right round.
"""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

from multivac_rsi.layer_link import LayerLink
from multivac_rsi.loop_host import await_the_layer_above


class Journal:
    def __init__(self):
        self.rows = []

    def append(self, event, **fields):
        self.rows.append((event, fields))

    def events(self):
        return [event for event, _fields in self.rows]

    def field(self, event, name):
        return [fields.get(name) for one, fields in self.rows if one == event]


def linked(tmp_path, journal):
    """A LayerLink as a lower run holds it: only the boundary half is used."""
    host = SimpleNamespace(trajectory_journal=lambda: journal, run_dir=tmp_path / "run")
    link = LayerLink(host, SimpleNamespace(version="v000"), index=0)
    return SimpleNamespace(layer_link=link, run_dir=tmp_path / "run"), link


# ------------------------------------------------------------------ the hold

def test_a_run_with_no_layer_above_is_never_held(tmp_path):
    """Every run before this, and every run that is not a layer's lower run."""
    journal = Journal()
    assert await_the_layer_above(SimpleNamespace(), journal, 1) == {}
    assert await_the_layer_above(SimpleNamespace(layer_link=None), journal, 1) == {}
    assert journal.rows == []


def test_a_finished_round_is_held_until_the_layer_above_releases_it(tmp_path):
    journal = Journal()
    host, link = linked(tmp_path, journal)
    answer = []
    waiter = threading.Thread(target=lambda: answer.append(
        await_the_layer_above(host, journal, 1)), daemon=True)
    waiter.start()
    # The boundary is held, so a layer above has something to be asked about.
    for _ in range(200):
        if link.boundary is not None:
            break
        threading.Event().wait(0.01)
    assert link.boundary["round"] == 1 and link.boundary["state"] == "held"
    assert answer == [], "the round was let through while the boundary was held"

    link.release(1, "go on")
    waiter.join(timeout=10)
    assert len(answer) == 1 and answer[0]["state"] == "released"
    # Both sides record the boundary on the one journal: the link states that
    # it was held and released, the loop that it stopped and resumed for it.
    assert journal.events() == ["layer_boundary_held", "loop_boundary_held",
                                "layer_boundary_released", "loop_boundary_released"]
    assert journal.field("loop_boundary_released", "notice") == [True]


def test_the_release_records_the_harness_the_layer_installed(tmp_path):
    """What came back is on the record, so a reader need not infer it."""
    journal = Journal()
    host, link = linked(tmp_path, journal)
    link.open_boundary(1)
    link._pending_harness = {"version": "v003", "note": "try the other search"}
    link.release(1, None)
    assert await_the_layer_above(host, journal, 1)["harness"]["version"] == "v003"
    assert journal.field("loop_boundary_released", "harness_version") == ["v003"]
    assert journal.field("loop_boundary_released", "notice") == [False]


def test_a_controller_stop_ends_the_hold_instead_of_waiting(tmp_path, monkeypatch):
    """The wait has no deadline -- the layer above is an agent -- so the stop is
    the bound, and it must end the run rather than start an unreviewed round."""
    journal = Journal()
    host, link = linked(tmp_path, journal)
    monkeypatch.setattr("multivac_rsi.controller_stop.stop_requested", lambda: True)
    assert await_the_layer_above(host, journal, 2) is None
    assert journal.events() == ["layer_boundary_held", "loop_boundary_held",
                                "loop_boundary_abandoned"]
    assert journal.field("loop_boundary_abandoned", "reason") == ["controller_stop"]
    assert link.boundary["state"] == "held"


# ------------------------------------------------------------- the call site

def test_the_round_loop_holds_the_round_just_finished_and_not_the_last(
        tmp_path, monkeypatch):
    """Two rounds hold once, for round 1.

    The rule is the Agent Gate's in the same words -- a new round does not
    start while a completed one waits -- so the hold is for the round just
    finished and the last round is not held: no round follows it to be stopped,
    and the layer's own ``final_review`` is what asks for that one.
    """
    from tests.test_loop_host import launch_config
    from multivac_rsi.run_config import run_from_config

    held = []
    monkeypatch.setattr("multivac_rsi.loop_host.await_the_layer_above",
                        lambda host, journal, round_: held.append(round_) or {})
    config = launch_config(tmp_path, monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "rounds": 2,
        "positions": {
            "change": [{"name": "mutate", "plugin": "mutate = package:ops.py:mutate",
                        "outputs": ["candidate"]}],
            "experiment->observe": [{"name": "record",
                                     "plugin": "record = package:ops.py:record",
                                     "inputs": ["gate"], "outputs": ["verdict"]}]},
        "available": ["gate"]}})
    report = run_from_config(config)
    assert report["loop"]["rounds_run"] == 2
    assert held == [1]


def test_the_round_loop_ends_when_the_hold_is_abandoned(tmp_path, monkeypatch):
    """A stop during the hold ends the run; it does not fall through into a
    round the layer above has not seen."""
    from tests.test_loop_host import launch_config
    from multivac_rsi.run_config import run_from_config

    monkeypatch.setattr("multivac_rsi.loop_host.await_the_layer_above",
                        lambda host, journal, round_: None)
    config = launch_config(tmp_path, monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "rounds": 3,
        "positions": {
            "change": [{"name": "mutate", "plugin": "mutate = package:ops.py:mutate",
                        "outputs": ["candidate"]}],
            "experiment->observe": [{"name": "record",
                                     "plugin": "record = package:ops.py:record",
                                     "inputs": ["gate"], "outputs": ["verdict"]}]},
        "available": ["gate"]}})
    report = run_from_config(config)
    assert report["loop"]["rounds_run"] == 1
    assert report["loop"]["stopped"] == "controller_stop"


# ------------------------------------------- the loop the layer hands down

def handed(positions, version="v001", note=""):
    """A loop record shaped the way ``LayerLink.apply_loop`` stores one."""
    from multivac_rsi.loop_structure import parse_declared_loop, require_total
    from tests.test_loop_host import total
    structure = require_total(parse_declared_loop(
        {"schema_version": "multivac_rsi.loop_structure.v1", "positions": total(positions)}))
    return {"version": version, "note": note, "loop": structure.to_dict()}


def test_the_loop_runner_declares_the_cycle_before_it_walks_the_rounds(tmp_path):
    """Which the layer above cannot read off its own declaration.

    ``loop_operations.layer.declare`` gives the base cycle ``all_free`` whether
    an Agent session or this runner walks its rounds, so the run that knows is
    the one that says. Asserted at the first thing the runner does afterwards:
    a layer polling the status must not see the default once a configured loop
    is what is running.
    """
    from multivac_rsi.loop_host import run_configured_loop
    from multivac_rsi.loop_structure import LoopStructure, parse_declared_loop, require_total

    journal = Journal()
    host, link = linked(tmp_path, journal)
    assert link.cycle == "agent_session"
    # Declared here rather than through ``handed``, which reaches for
    # ``tests.test_loop_host``: nothing in this test needs the round loop.
    structure = require_total(parse_declared_loop({
        "schema_version": "multivac_rsi.loop_structure.v1",
        "positions": {
            "change": [{"name": "mutate", "plugin": "mutate = package:ops.py:mutate",
                        "outputs": ["candidate"]}],
            "change->experiment": {"nobody": "nothing between them here"},
            "experiment": {"framework": "the billed evaluation"},
            "experiment->observe": {"nobody": "nothing between them here"},
            "observe": {"nobody": "the next lap reads the gate"},
            "observe->change": {"nobody": "nothing between them here"}}}))

    class Reached(Exception):
        pass

    def no_broker():
        raise Reached()

    host.evaluation_session = no_broker
    with pytest.raises(Reached):
        run_configured_loop(host, SimpleNamespace(), structure=structure)
    assert link.cycle == "configured_loop"
    # An agent-driven structure returns before any of that, and says nothing.
    link.declare_cycle("agent_session")
    assert run_configured_loop(host, SimpleNamespace(),
                               structure=LoopStructure.all_free()) is None
    assert link.cycle == "agent_session"


def test_a_loop_is_installed_only_while_the_boundary_is_held(tmp_path):
    """The same rule as a harness, for a sharper reason: a loop replaced under
    a running lap leaves that lap's accounting describing a structure that is
    gone."""
    journal = Journal()
    _host, link = linked(tmp_path, journal)
    record = handed({"change": [{"name": "mutate", "plugin": "mutate = package:ops.py:mutate",
                                 "outputs": ["candidate"]}]})
    with pytest.raises(Exception, match="only while this layer holds"):
        link.apply_loop(record["loop"], "v001", "")
    link.open_boundary(1)
    assert link.apply_loop(record["loop"], "v001", "note")["installed"] == "v001"
    assert "layer_loop_installed" in journal.events()
    # It rides the release, like the harness does, and is handed over once.
    assert link.release(1, None) == {"released": 1}
    assert link.boundary["loop"]["version"] == "v001"
    link.open_boundary(2)
    link.release(2, None)
    assert link.boundary["loop"] is None


def test_a_handed_loop_is_checked_the_way_a_configured_one_is(tmp_path):
    """Neither looser nor stricter than launch: an incomplete declaration is
    refused with the same words a run configuration would get."""
    journal = Journal()
    _host, link = linked(tmp_path, journal)
    link.open_boundary(1)
    with pytest.raises(Exception, match="loop rejected"):
        link.apply_loop({"schema_version": "multivac_rsi.loop_structure.v1",
                         "positions": {"change": []}}, "v001", "")
    with pytest.raises(Exception, match="loop rejected"):
        link.apply_loop({}, "v001", "")
    assert link._pending_loop is None


def test_the_round_loop_runs_the_loop_the_layer_handed_it(tmp_path, monkeypatch):
    """The replacement is what the next round runs, and the summary says so.

    The declared loop resolves two operations; the one handed down resolves
    one, so ``resolved_operations`` is the evidence that the second round ran
    the replacement rather than the declaration.
    """
    from tests.test_loop_host import launch_config
    from multivac_rsi.run_config import run_from_config

    record = handed({"change": [{"name": "mutate",
                                 "plugin": "mutate = package:ops.py:mutate",
                                 "outputs": ["candidate"]}]}, version="v007", note="drop record")
    monkeypatch.setattr("multivac_rsi.loop_host.await_the_layer_above",
                        lambda host, journal, round_: {"loop": record})
    config = launch_config(tmp_path, monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "rounds": 2,
        "positions": {
            "change": [{"name": "mutate", "plugin": "mutate = package:ops.py:mutate",
                        "outputs": ["candidate"]}],
            "experiment->observe": [{"name": "record",
                                     "plugin": "record = package:ops.py:record",
                                     "inputs": ["gate"], "outputs": ["verdict"]}]},
        "available": ["gate"]}})
    report = run_from_config(config)
    loop = report["loop"]
    assert loop["rounds_run"] == 2
    assert loop["structure_replacements"] == [
        {"round": 2, "version": "v007", "depth": 1, "note": "drop record"}]
    assert loop["resolved_operations"] == ["mutate"]


def test_no_replacement_leaves_the_record_empty(tmp_path, monkeypatch):
    """A run with no layer above says nothing happened rather than nothing."""
    from tests.test_loop_host import launch_config
    from multivac_rsi.run_config import run_from_config

    config = launch_config(tmp_path, monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "rounds": 2,
        "positions": {
            "change": [{"name": "mutate", "plugin": "mutate = package:ops.py:mutate",
                        "outputs": ["candidate"]}],
            "experiment->observe": [{"name": "record",
                                     "plugin": "record = package:ops.py:record",
                                     "inputs": ["gate"], "outputs": ["verdict"]}]},
        "available": ["gate"]}})
    report = run_from_config(config)
    assert report["loop"]["structure_replacements"] == []
    assert report["loop"]["resolved_operations"] == ["mutate", "record"]
