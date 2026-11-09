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

from rsiplat.layer_link import LayerLink
from rsiplat.loop_host import await_the_layer_above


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
    assert await_the_layer_above(SimpleNamespace(), journal, 1) is True
    assert await_the_layer_above(SimpleNamespace(layer_link=None), journal, 1) is True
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
    assert answer == [True]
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
    assert await_the_layer_above(host, journal, 1) is True
    assert journal.field("loop_boundary_released", "harness_version") == ["v003"]
    assert journal.field("loop_boundary_released", "notice") == [False]


def test_a_controller_stop_ends_the_hold_instead_of_waiting(tmp_path, monkeypatch):
    """The wait has no deadline -- the layer above is an agent -- so the stop is
    the bound, and it must end the run rather than start an unreviewed round."""
    journal = Journal()
    host, link = linked(tmp_path, journal)
    monkeypatch.setattr("rsiplat.controller_stop.stop_requested", lambda: True)
    assert await_the_layer_above(host, journal, 2) is False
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
    from rsiplat.run_config import run_from_config

    held = []
    monkeypatch.setattr("rsiplat.loop_host.await_the_layer_above",
                        lambda host, journal, round_: held.append(round_) or True)
    config = launch_config(tmp_path, monkeypatch, {"loop": {
        "schema_version": "rsiplat.loop_structure.v1",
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
    from rsiplat.run_config import run_from_config

    monkeypatch.setattr("rsiplat.loop_host.await_the_layer_above",
                        lambda host, journal, round_: False)
    config = launch_config(tmp_path, monkeypatch, {"loop": {
        "schema_version": "rsiplat.loop_structure.v1",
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
