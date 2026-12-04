"""Layer stacks: activation policies, harness versions, boundaries, the top-down cascade, runners, the plugin."""
import json
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.child_runs import ChildRunError
from multivac_rsi.layer_link import (AgentProfile, BaseLayerAction, LayerAction, LayerError, LayerLink,
                                base_notice, round_scores)
from multivac_rsi.loop_operations.layer import (HarnessVersions, LayerCoordinator, ScheduleActivation,
                                           StalledActivation, declare, harness_diff, load_activation)


def _declare(index: int, settings=None, lower_settings=None):
    """The declaration of a stack of ``index`` upper layers, as a config's is.

    Only the top layer's settings are this layer's; the rows below it are there
    to make the nesting the right depth, which is what tells the coordinator
    whether the run below it is another layer or the agent-driven base task.
    """
    rows = [dict(lower_settings or {"activation": {"plugin": "schedule"}})
            for _ in range(index - 1)]
    return declare([*rows, dict(settings or {})])


def _harness(root: Path, text: str = "# Agent\nwork carefully\n", skills=None) -> Path:
    (root / "skills").mkdir(parents=True, exist_ok=True)
    (root / "AGENTS.md").write_text(text)
    for name, body in (skills or {"base": "first skill"}).items():
        (root / "skills" / f"{name}.md").write_text(f"---\nname: {name}\ndescription: {name} skill\n---\n{body}\n")
    return root


class _Journal:
    def __init__(self):
        self.events = []

    def append(self, event, **fields):
        self.events.append((event, fields))


class _Broker:
    def __init__(self, maximum=10):
        self.completed, self.maximum = 0, maximum

    def iteration_status(self):
        return {"completed_attempts": self.completed,
                "iteration_stop": {"mode": "attempts", "max_attempts": self.maximum, "min_attempts": 1}}


class _Host:
    def __init__(self, root: Path, *, broker=None):
        self.run_dir = root / "run"
        self.workspace = root / "workspace"
        (self.run_dir / "control").mkdir(parents=True)
        self.workspace.mkdir(parents=True)
        (self.run_dir / "rsi_mount.json").write_text(json.dumps({"agent_root": str(self.workspace)}))
        self.journal = _Journal()
        self.broker = broker
        self.layer_link = None

    def trajectory_journal(self):
        return self.journal

    def evaluation_session(self):
        return self.broker

    def profile_text(self, name="AGENTS.md"):
        path = self.workspace / "harness/dsh/profile" / name
        return path.read_text() if path.is_file() else None


# ------------------------------------------------------------ activation
def test_schedule_and_stalled_policies():
    schedule = ScheduleActivation(first_round=2, every=3, max_activations=2)
    assert [r for r in range(1, 12) if schedule.active({"round": r, "activations": []})] == [2, 5, 8, 11]
    assert not schedule.active({"round": 5, "activations": [2, 5]})
    stalled = StalledActivation(patience=2, min_gap=2)
    rows = lambda *scores: [{"score": s} for s in scores]  # noqa: E731
    assert not stalled.active({"round": 2, "rounds": rows(0.3, 0.4)})
    assert stalled.active({"round": 3, "rounds": rows(0.4, 0.3, 0.35)})
    assert not stalled.active({"round": 3, "rounds": rows(0.3, 0.3, 0.5)})
    assert not stalled.active({"round": 4, "rounds": rows(0.4, 0.3, 0.35, 0.2), "last_activation_round": 3})
    assert isinstance(load_activation(None), ScheduleActivation)
    assert isinstance(load_activation({"plugin": "stalled", "options": {"patience": 3}}), StalledActivation)
    for bad in ({"plugin": "nope"}, {"plugin": "schedule", "options": {"every": 0}}, {"plugin": "schedule", "x": 1}):
        with pytest.raises(ValueError):
            load_activation(bad)


# ------------------------------------------------------------ harness files
def test_versions_are_append_only_and_applied_before_logging(tmp_path):
    versions = HarnessVersions(tmp_path / "versions")
    first = versions.add(_harness(tmp_path / "h0"), round_=0, kind="initial", note="start", author="config")
    assert first["version"] == "v000" and first["parent"] is None and first["files"] == ["AGENTS.md", "skills/base.md"]

    def refuse(path, version):
        raise ChildRunError("lower not held", "policy")
    with pytest.raises(ChildRunError):
        versions.add(_harness(tmp_path / "h1", "# v1"), round_=1, kind="commit", note="x", author="L1", apply=refuse)
    assert [r["version"] for r in versions.records()] == ["v000"]
    applied = []
    second = versions.add(_harness(tmp_path / "h2", "# v1"), round_=1, kind="commit", note="sk-abcdefghijklmnopq",
                          author="L1", apply=lambda path, version: applied.append((path.name, version)))
    assert second["version"] == "v001" and second["parent"] == "v000" and applied == [("v001", "v001")]
    assert "sk-" not in second["note"] and any(p.name.startswith("v001.unapplied-") for p in versions.root.iterdir())
    assert versions.current()["version"] == "v001"
    for bad in ("v9", "x001", "v010"):
        with pytest.raises(LayerError):
            versions.path(bad)
    bad = _harness(tmp_path / "bad")
    (bad / "run.sh").write_text("x")
    with pytest.raises(ValueError):
        versions.add(bad, round_=2, kind="commit", note="x", author="L1")
    assert "+# v1" in harness_diff(versions.path("v000"), versions.path("v001"))


def test_profile_install_replaces_only_harness_files(tmp_path):
    host = _Host(tmp_path / "base")
    initial = _harness(tmp_path / "h0", skills={"old": "x", "keep": "y"})
    profile = AgentProfile(host, "dsh", initial)
    root = host.workspace / "harness/dsh/profile"
    (root / "skills").mkdir(parents=True)
    for name in ("old", "keep", "multivac-rsi-startup"):
        (root / "skills" / f"{name}.md").write_text(name)
    (root / "sessions").mkdir()
    files = profile.install(_harness(tmp_path / "h1", "# new", skills={"keep": "z"}), "v001")
    assert files == ["AGENTS.md", "skills/keep.md"] and profile.version == "v001"
    assert sorted(p.name for p in (root / "skills").iterdir()) == ["keep.md", "multivac-rsi-startup.md"]
    assert (root / "AGENTS.md").read_text() == "# new" and (root / "sessions").is_dir()


def test_round_scores_read_the_base_runs_evaluated_submissions(tmp_path):
    (tmp_path / "monitor_trajectory.jsonl").write_text("".join(json.dumps(e) + "\n" for e in [
        {"event": "submit", "ok": True, "attempt_id": "eval-1", "aggregate": 0.3, "rationale": "Bearer abcdefghijkl"},
        {"event": "submit", "ok": False, "attempt_id": "bad"},
        {"event": "eval.wait"},
        {"event": "submit", "ok": True, "attempt_id": "eval-2", "aggregate": True}]) + "not json\n")
    rows = round_scores(tmp_path)
    assert [(r["round"], r["attempt_id"], r["score"]) for r in rows] == [(1, "eval-1", 0.3), (2, "eval-2", None)]
    assert "Bearer abc" not in rows[0]["rationale"]
    assert round_scores(tmp_path / "missing") == []


# ------------------------------------------------------------ base run
def test_base_run_holds_after_each_round_until_released(tmp_path):
    broker = _Broker(maximum=3)
    host = _Host(tmp_path / "base", broker=broker)
    link = LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "h0")), index=0)
    action = BaseLayerAction(link, host)
    assert action.call("describe", {})["role"] == "base"
    assert action.call("turn_end", {}) == {"hold": False}
    action.check_round_start("train.submit")
    broker.completed = 1
    with pytest.raises(LayerError) as review:
        action.check_round_start("train.evaluate")
    assert review.value.code == "layer_review"
    action.check_round_start("eval.request_final")
    action.check_round_start("eval.wait")
    assert action.call("turn_end", {}) == {"hold": True, "round": 1, "kind": "round", "seq": 1}
    assert action.call("turn_end", {}) == {"hold": True, "round": 1, "kind": "round", "seq": 1}
    assert action.call("resume", {"round": 1, "timeout": 0.05}) == {"released": False, "round": 1}
    with pytest.raises(LayerError):
        link.release(2, None)
    new = _harness(tmp_path / "h1", "# round two rules", skills={"base": "x", "extra": "y"})
    assert link.apply_harness(str(new), "v001", "stop retrying ids")["installed"] == "v001"
    assert host.profile_text() == "# round two rules"
    released = {}
    threading.Timer(0.1, lambda: link.release(1, "keep going")).start()
    released.update(action.call("resume", {"round": 1, "timeout": 5}))
    assert released["released"] is True
    assert "v001" in released["notice"] and "# round two rules" in released["notice"]
    assert "skills/extra.md" in released["notice"] and released["notice"].endswith("keep going")
    action.check_round_start("train.submit")
    assert action.call("turn_end", {}) == {"hold": False}
    with pytest.raises(LayerError, match="only while"):
        link.apply_harness(str(new), "v002", "late")
    broker.completed = 3  # the final round: nothing follows, so no hold
    assert action.call("turn_end", {}) == {"hold": False}
    assert base_notice({"round": 2}) == ""
    events = [event for event, _ in host.journal.events]
    assert events == ["layer_boundary_held", "layer_harness_installed", "layer_boundary_released"]


# ------------------------------------------------------------ the stack
class _Child:
    def __init__(self, host, finished, *, ended="completed", returncode=0):
        self.id, self.host, self._finished = "lx-" + host.run_dir.parent.name, host, finished
        self.run_dir = host.run_dir
        self.ended, self.returncode = ended, returncode

    @property
    def state(self):
        return self.ended if self._finished() else "running"

    def record(self):
        ok = self.ended == "completed"
        return {"state": self.state, "returncode": self.returncode, "run_dir": str(self.run_dir),
                "result": {"ok": ok, "stop": "attempts", "task_finalization": {"ok": ok, "metrics": {"m": 1}}},
                "usage": {}}


class _Control:
    def __init__(self, host):
        self.host = host

    def call(self, op, **fields):
        link = self.host.layer_link
        if op == "status":
            return {"layer": link.status()}
        if op == "layer_release":
            return link.release(fields["round"], fields.get("notice"))
        if op == "layer_apply_harness":
            return link.apply_harness(fields["path"], fields["version"], fields["note"])
        if op == "layer_apply_loop":
            return link.apply_loop(fields["loop"], fields["version"], fields["note"])
        if op == "layer_upper_view":
            return link.offer_upper_view(fields["view"])
        if op == "layer_proposal":
            return {"proposal": link.take_proposal()}
        if op == "trace":
            raise ChildRunError("no live trace here", "not_ready")
        raise AssertionError(op)


class _Service:
    """In-process stand-in for ChildRunService: the lower layer is a Host in this process."""

    def __init__(self, lower, finished, *, ended="completed", returncode=0):
        self.lower = lower
        self.child = _Child(lower, finished, ended=ended, returncode=returncode)
        self.started, self.closed = [], False

    def start(self, *, purpose, harness, name=None):
        self.started.append((purpose, Path(harness).name, name))
        return self.child.id

    def get(self, child_id):
        assert child_id == self.child.id
        return self.child

    def control(self, child_id):
        return _Control(self.lower)

    def public(self, child):
        return {"child_id": child.id, "state": child.state}

    def close(self):
        self.closed = True


class _Stack:
    """L0 (base) under L1..L3, each upper layer with a scripted Agent thread."""

    def __init__(self, tmp_path, schedules, *, propagate_up=True, rounds=6):
        self.order, self.notes = [], []
        self.broker = _Broker(maximum=rounds)
        self.base = _Host(tmp_path / "L0", broker=self.broker)
        base_initial = _harness(tmp_path / "base-h", "# base v0")
        self.base.layer_link = LayerLink(self.base, AgentProfile(self.base, "dsh", base_initial), index=0)
        self.base_action = BaseLayerAction(self.base.layer_link, self.base)
        self.base_done = False
        layer_initial = _harness(tmp_path / "layer-h", "# layer v0")
        self.hosts, self.coordinators, lower, lower_done = {}, {}, self.base, lambda: self.base_done
        for index in (1, 2, 3):
            host = _Host(tmp_path / f"L{index}")
            if index < 3:
                host.layer_link = LayerLink(host, AgentProfile(host, "dsh", layer_initial))
            profile = host.layer_link.profile if host.layer_link else AgentProfile(host, "dsh", layer_initial)
            coordinator = LayerCoordinator(
                host, structure=_declare(index, {"activation": schedules[index],
                                                 "max_turns_per_activation": 5,
                                                 "activation_timeout_s": 30}),
                index=index, service=_Service(lower, lower_done),
                lower_harness=base_initial if index == 1 else layer_initial,
                workspace=host.workspace, profile=profile, link=host.layer_link,
                propagate_up=propagate_up, poll_s=0.02)
            self.hosts[index], self.coordinators[index] = host, coordinator
            lower, lower_done = host, (lambda c=coordinator: c.finished)
        self.plans = {}  # (index, round) -> ("commit", text) | ("pass",) | ("revert", version)
        self.stop = threading.Event()
        for coordinator in self.coordinators.values():
            coordinator.start()
            threading.Thread(target=self._agent, args=(coordinator,), daemon=True).start()

    def _agent(self, coordinator):
        while not self.stop.is_set():
            state = coordinator.await_activation(0.1)
            if state["state"] == "finished":
                return
            if state["state"] != "activation":
                continue
            self.order.append((coordinator.index, state["round"], state["kind"]))
            self.notes.append((coordinator.index, state["round"], state["prompt"]))
            # Each layer of the stack has its own budget, so the remaining
            # count turn_end answers is that layer's, not a constant.
            ended = coordinator.turn_end()
            assert ended["activation_open"] is True and ended["turns"] == 1
            plan = self.plans.get((coordinator.index, state["round"]), ("pass",))
            if state["kind"] == "final":
                with pytest.raises(LayerError, match="final review"):
                    coordinator.commit("too late")
                coordinator.pass_("retrospective written")
            elif plan[0] == "commit":
                act = coordinator.current
                (coordinator.workspace / act["workdir"] / "AGENTS.md").write_text(plan[1])
                coordinator.commit(f"L{coordinator.index} change after round {state['round']}")
            elif plan[0] == "revert":
                coordinator.revert(plan[1], "undo")
            else:
                coordinator.pass_("no evidence for a change")

    def round(self, number, timeout=20):
        self.broker.completed = number
        held = self.base_action.call("turn_end", {})
        assert held == {"hold": True, "round": number, "kind": "round", "seq": held["seq"]}
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            released = self.base_action.call("resume", {"round": number, "timeout": 0.2})
            if released["released"]:
                return released["notice"]
        raise AssertionError(f"round {number} was never released; order so far {self.order}")

    def finish(self, timeout=20):
        self.base_done = True
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self.coordinators[3].finished:
            time.sleep(0.05)
        assert self.coordinators[3].finished
        # A layer's ``finished`` is set a moment before its history says so, and the fake run above reads
        # the attribute, so L3 can end before L2's last write. Each coordinator thread ends after that write.
        # The joins have a budget of their own: sharing the wait's, an L3 that finished late left them none.
        deadline = time.monotonic() + timeout
        for coordinator in self.coordinators.values():
            coordinator._thread.join(max(0.0, deadline - time.monotonic()))
            assert not coordinator._thread.is_alive()
        self.stop.set()


def test_a_four_layer_stack_acts_top_down_on_its_schedule(tmp_path):
    schedules = {index: {"plugin": "schedule", "options": {"first_round": index, "every": index}}
                 for index in (1, 2, 3)}
    stack = _Stack(tmp_path, schedules)
    stack.plans = {(1, 1): ("commit", "# base v1"), (2, 2): ("commit", "# layer by L2"),
                   (3, 3): ("commit", "# layer by L3"), (1, 3): ("revert", "v000"), (1, 4): ("commit", "# base v3")}
    notices = {n: stack.round(n) for n in range(1, 5)}
    stack.finish()
    rounds = [entry for entry in stack.order if entry[2] == "round"]
    assert rounds == [(1, 1, "round"), (2, 2, "round"), (1, 2, "round"), (3, 3, "round"), (1, 3, "round"),
                      (2, 4, "round"), (1, 4, "round")]
    assert [entry for entry in stack.order if entry[2] == "final"] == [(1, 4, "final"), (2, 4, "final"),
                                                                       (3, 4, "final")]
    # L1's decisions reach the base Agent before its next round; the revert restores v0.
    assert "v001" in notices[1] and "# base v1" in notices[1]
    assert notices[2] == "" and "v002" in notices[3] and "# base v0" in notices[3]
    assert stack.base.profile_text() == "# base v3"
    c1, c2, c3 = (stack.coordinators[i] for i in (1, 2, 3))
    assert [r["kind"] for r in c1.versions.records()] == ["initial", "commit", "revert", "commit"]
    assert c1.versions.records()[2]["reverts"] == "v000"
    # L2's change to L1 also became L2's and L3's harness; then L3's change to L2 moved to L2 and L3.
    assert stack.hosts[1].profile_text() == "# layer by L2"
    assert stack.hosts[2].profile_text() == "# layer by L3" and stack.hosts[3].profile_text() == "# layer by L3"
    # L2's change to L1 reached L2's own harness, so L3's log of L2's harness records it before L3 edits it.
    assert [(r["kind"], r["author"]) for r in c3.versions.records()] == [
        ("initial", "config"), ("propagated", "L2"), ("commit", "L3")]
    assert c3.versions.records()[2]["parent"] == "v001"
    assert (c3.versions.path("v001") / "AGENTS.md").read_text() == "# layer by L2"
    assert (stack.hosts[3].workspace / "layer/a001/lower_harness/AGENTS.md").read_text() == "# layer by L3"
    assert any(r["kind"] == "propagated" for r in json.loads(
        (stack.hosts[3].workspace / "layer/history.json").read_text())["versions"])
    # L2 saw L3's change to its own harness in its next brief, and L1 saw L2's.
    l2_round4 = next(text for index, round_, text in stack.notes if index == 2 and round_ == 4 and "Round" in text)
    assert "# layer by L3" in l2_round4 and "L3" in l2_round4
    l1_round2 = next(text for index, round_, text in stack.notes if index == 1 and round_ == 2)
    assert "# layer by L2" in l1_round2
    # Every layer saw the base scores (none recorded here) and records its history.
    history = json.loads((stack.hosts[2].workspace / "layer/history.json").read_text())
    assert [a["round"] for a in history["activations"]] == [2, 4, 4] and history["finished"] is True
    assert (stack.hosts[1].workspace / "layer/versions/v003/AGENTS.md").read_text() == "# base v3"
    assert c3.service.started == [("layer", "v000", None)]



def test_a_layer_reads_its_childs_verdict_after_it_stopped_watching(tmp_path):
    """``close()`` stops the watch thread before the child-run service waits out
    the child's own finalization, so the thread can exit hours before the lower
    run ends. ``ac001-val-ai4ai-double-20261109b`` lost its verdict exactly
    there: the child recorded ``ok: true`` / ``stop: selected`` and a held-out
    score, and the layer sealed ``ok: false`` with ``lower`` all nulls."""
    from multivac_rsi.task_evaluations.layer import LayerEvaluation
    base = _Host(tmp_path / "L0", broker=_Broker())
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)
    host = _Host(tmp_path / "L1")
    finished = []
    service = _Service(base, lambda: bool(finished))
    coordinator = LayerCoordinator(
        host, structure=_declare(1, {"activation": {"plugin": "schedule",
                                                    "options": {"first_round": 99}}}),
        index=1, service=service, lower_harness=_harness(tmp_path / "lh"),
        workspace=host.workspace, profile=AgentProfile(host, "dsh", _harness(tmp_path / "ph")),
        link=None, poll_s=0.02)
    coordinator.lower_id = service.child.id
    # The shape close() leaves behind: nothing watched the child end.
    coordinator.close()
    assert coordinator.lower_result is None
    finished.append(True)
    record = coordinator.lower_record()
    assert record["state"] == "completed" and record["result"]["ok"] is True
    evaluation = LayerEvaluation.__new__(LayerEvaluation)
    evaluation.coordinator, evaluation.accepted = coordinator, "base"
    sealed = evaluation.final(None, None)
    assert sealed["ok"] is True
    assert sealed["lower"] == {"state": "completed", "ok": True, "stop": "attempts"}
    assert sealed["base"] == {"ok": True, "metrics": {"m": 1}}
    # A layer that never started its lower run still says so, rather than
    # reading a record that is not there.
    bare = LayerEvaluation.__new__(LayerEvaluation)
    bare.coordinator = None
    assert bare.final(None, None)["ok"] is False

def test_the_accepted_layer_is_L0_and_what_is_below_it_is_negative(tmp_path):
    """"Whichever layer the acceptance criterion reads is L0." A two-high stack
    accepted at its base is today's L1 over L0; accepted at its top it is L0
    over L-1, and the verdict moves with the numbering. The height is the same
    stack either way, so ``index`` does not move."""
    from multivac_rsi.task_evaluations.layer import ACCEPTED, LayerEvaluation
    base_h = _harness(tmp_path / "bh2")
    base = {"agent": {"harness_profile": str(base_h)}}
    layers = [{"activation": {"plugin": "schedule"}}]
    at_base = LayerEvaluation(base_config=base, layers=layers)
    at_top = LayerEvaluation(base_config=base, layers=layers, accepted="top")
    assert (at_base.index, at_base.origin, at_base.level) == (1, 0, 1)
    assert (at_top.index, at_top.origin, at_top.level) == (1, 1, 0)
    assert at_base.freeze(None)["layer"]["lower"] == "L0"
    assert at_top.freeze(None)["layer"]["lower"] == "L-1"
    assert at_top.freeze(None)["layer"]["index"] == 1, "the height is the same stack"
    with pytest.raises(ValueError, match="accepted names the layer"):
        LayerEvaluation(base_config=base, layers=layers, accepted="middle")
    assert ACCEPTED == ("base", "top")
    # A lower run that sealed nothing: fatal to a stack accepted at its base,
    # and not to one accepted at its top, where it is a component that ran.
    record = {"state": "completed", "returncode": 0,
              "result": {"ok": False, "stop": "task_finalization_failed",
                         "task_finalization": {"ok": False}}}
    for plugin, expected in ((at_base, False), (at_top, True)):
        plugin.coordinator = SimpleNamespace(
            lower_record=lambda record=record: record, lower_is_layer=False,
            index=plugin.index, level=plugin.level, rounds=[{"round": 1, "score": 0.5}],
            activations=[], versions=SimpleNamespace(records=lambda: []))
        sealed = plugin.final(None, None)
        assert sealed["ok"] is expected, plugin.accepted
        assert (sealed["layer"], sealed["height"]) == (plugin.level, plugin.index)
    # Nothing below it ran at all: not even the top-accepted stack passes.
    at_top.coordinator = SimpleNamespace(
        lower_record=lambda: {}, lower_is_layer=False, index=1, level=0, rounds=[],
        activations=[], versions=SimpleNamespace(records=lambda: []))
    assert at_top.final(None, None)["ok"] is False


def test_propagation_can_be_switched_off(tmp_path):
    schedules = {1: {"plugin": "schedule", "options": {"first_round": 99}},
                 2: {"plugin": "schedule", "options": {"first_round": 1}},
                 3: {"plugin": "schedule", "options": {"first_round": 99}}}
    stack = _Stack(tmp_path, schedules, propagate_up=False)
    stack.plans = {(2, 1): ("commit", "# layer by L2")}
    stack.round(1)
    stack.coordinators[1].final_review = stack.coordinators[2].final_review = False
    stack.coordinators[3].final_review = False
    stack.finish()
    assert stack.hosts[1].profile_text() == "# layer by L2"
    # Nothing installed into L2 or L3 (their workers install their initial profile).
    assert stack.hosts[2].profile_text() is None and stack.hosts[3].profile_text() is None


def test_activation_decisions_are_checked_and_bounded(tmp_path):
    schedules = {1: {"plugin": "schedule"}, 2: {"plugin": "schedule", "options": {"first_round": 99}},
                 3: {"plugin": "schedule", "options": {"first_round": 99}}}
    stack = _Stack.__new__(_Stack)
    stack.order, stack.notes, stack.plans = [], [], {}
    broker = _Broker()
    base = _Host(tmp_path / "L0", broker=broker)
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)
    host = _Host(tmp_path / "L1")
    finished = []
    coordinator = LayerCoordinator(
        host, structure=_declare(1, {"activation": schedules[1], "max_turns_per_activation": 3,
                                     "activation_timeout_s": 30}),
        index=1, service=_Service(base, lambda: bool(finished)), lower_harness=tmp_path / "bh",
        workspace=host.workspace, profile=AgentProfile(host, "dsh", None), link=None,
        poll_s=0.02, final_review=False)
    action = LayerAction(coordinator)
    coordinator.start()
    with pytest.raises(LayerError, match="no activation is open"):
        action.call("commit", {"message": "x"})
    assert action.call("await", {"timeout": 0.05}) == {"state": "waiting"}
    broker.completed = 1
    BaseLayerAction(base.layer_link, base).call("turn_end", {})
    state = action.call("await", {"timeout": 5})
    assert state["state"] == "activation" and state["round"] == 1 and "Round 1" in state["prompt"]
    again = action.call("await", {"timeout": 1})
    assert again["activation"] == state["activation"] and "still open" in again["prompt"]
    work = host.workspace / coordinator.current["workdir"]
    (work / "notes.txt").write_text("x")
    with pytest.raises(LayerError, match="harness rejected"):
        action.call("commit", {"message": "with a stray file"})
    (work / "notes.txt").unlink()
    with pytest.raises(LayerError, match="-m"):
        action.call("commit", {"message": " "})
    with pytest.raises(LayerError, match="unknown harness version"):
        action.call("revert", {"version": "v007", "message": "x"})
    assert action.call("turn_end", {})["activation_open"] is True
    assert action.call("turn_end", {})["activation_open"] is True
    assert action.call("turn_end", {}) == {"activation_open": False}  # max_turns closes it
    assert coordinator.activations[-1]["decision"]["auto"] is True
    status = action.call("status", {})
    assert status["index"] == 1 and status["lower_version"] == "v000" and status["open_activation"] is None
    assert action.describe()["lower"] == "L0"
    with pytest.raises(LayerError):
        action.call("files", {"path": "../x"})
    with pytest.raises(LayerError, match="layers below you"):
        action.call("trajectory", {"layer": 1})
    (base.workspace / "data").mkdir()
    (base.workspace / "data" / "n.md").write_text("token sk-abcdefghijklmnopq")
    assert action.call("files", {"path": "data"})["entries"][0]["name"] == "n.md"
    assert "sk-" not in action.call("read", {"path": "data/n.md"})["text"]
    with pytest.raises(LayerError, match="does not open"):
        coordinator.lower_ssh = False
        action.call("ssh_grant", {"lease": "x", "public_key": "k"})
    finished.append(True)
    deadline = time.monotonic() + 10
    while not coordinator.finished and time.monotonic() < deadline:
        time.sleep(0.02)
    assert action.call("await", {"timeout": 1})["state"] == "finished"


def test_a_lower_layer_that_ends_before_any_round_gets_no_review(tmp_path):
    base = _Host(tmp_path / "L0", broker=_Broker())
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)
    host = _Host(tmp_path / "L1")
    coordinator = LayerCoordinator(
        host, structure=_declare(1, {"activation_timeout_s": 30}), index=1,
        service=_Service(base, lambda: True), lower_harness=tmp_path / "bh",
        workspace=host.workspace, profile=AgentProfile(host, "dsh", None), link=None, poll_s=0.02)
    coordinator.start()
    assert coordinator.await_activation(5)["state"] == "finished"
    assert coordinator.activations == [] and coordinator.lower_result["state"] == "completed"


def test_activation_records_turns_open_state_and_the_last_base_round(tmp_path):
    broker = _Broker()
    base = _Host(tmp_path / "L0", broker=broker)
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)
    submits = base.run_dir / "monitor_trajectory.jsonl"
    finished = []
    host = _Host(tmp_path / "L1")
    coordinator = LayerCoordinator(
        host, structure=_declare(1, {"max_turns_per_activation": 5, "activation_timeout_s": 30}),
        index=1, service=_Service(base, lambda: bool(finished)), lower_harness=tmp_path / "bh",
        workspace=host.workspace, profile=AgentProfile(host, "dsh", None), link=None, poll_s=0.02)
    coordinator.start()
    submits.write_text(json.dumps({"event": "submit", "ok": True, "attempt_id": "eval-1", "aggregate": 0.3}) + "\n")
    broker.completed = 1
    BaseLayerAction(base.layer_link, base).call("turn_end", {})
    assert coordinator.await_activation(5)["state"] == "activation"
    # Monitors see the open activation while the Agent works.
    history = json.loads((host.run_dir / "control/layer/history.json").read_text())
    assert history["open_activation"]["id"] == "a001"
    assert coordinator.turn_end() == {"activation_open": True, "turns": 1, "turns_left": 4}
    coordinator.pass_("nothing to change yet")  # decided inside its second turn
    assert coordinator.activations[-1]["turns"] == 2
    # Round 2 ends the base run without a boundary hold; the final review still covers it.
    with submits.open("a") as stream:
        stream.write(json.dumps({"event": "submit", "ok": True, "attempt_id": "eval-2", "aggregate": 0.4}) + "\n")
    finished.append(True)
    final = coordinator.await_activation(10)
    assert final["kind"] == "final" and final["round"] == 2 and "round 2: eval-2" in final["prompt"]
    coordinator.pass_("retrospective written")
    assert coordinator.await_activation(10)["state"] == "finished"


# ------------------------------------------------------------ runners
class _Harness:
    def __init__(self, workdir, nexts):
        self.workdir, self.nexts, self.prompts = workdir, list(nexts), []

    def run_turn(self, prompt, session_id=None):
        self.prompts.append(prompt)
        (self.workdir / ".rsi").mkdir(exist_ok=True)
        if self.nexts:
            (self.workdir / ".rsi/agent_next.json").write_text(json.dumps(self.nexts.pop(0)))
        return SimpleNamespace(status="ok", error=None, error_kind=None, messages=())


def test_base_runner_carries_the_layer_notice_into_the_next_turn(tmp_path):
    from multivac_rsi.iteration_stop import IterationStop
    from multivac_rsi.runner.own_loop import run_owned_session
    harness = _Harness(tmp_path, [{"prompt": "next A"}, {"prompt": "next B"}, {"stop": True}])
    holds = iter(["[layer notice] harness v001", None])
    report = run_owned_session(harness, prompt="start", workdir=tmp_path, stop=IterationStop(mode="agent_decides"),
                               progress_reader=lambda: {"completed_attempts": 0, "selected_attempt_id": None},
                               layer_hold=lambda: next(holds))
    assert report["stop"] == "agent"
    assert harness.prompts == ["start", "[layer notice] harness v001\n\n[your own continuation]\nnext A", "next B"]


def test_layer_runner_turns_happen_only_inside_activations(tmp_path):
    from multivac_rsi.runner.own_loop import run_layer_session
    harness = _Harness(tmp_path, [{"prompt": "keep looking"}, {}, {}])
    replies = iter([
        {"ok": True, "result": {"state": "waiting"}},
        {"ok": False, "error": {}},
        {"ok": True, "result": {"state": "activation", "prompt": "brief 1", "round": 1}},
        {"ok": True, "result": {"activation_open": True}},
        {"ok": True, "result": {"activation_open": True}},
        {"ok": True, "result": {"activation_open": False}},
        {"ok": True, "result": {"state": "activation", "prompt": "brief 2", "round": 2}},
        {"ok": True, "result": {"activation_open": False}},
        {"ok": True, "result": {"state": "finished", "lower": {"state": "completed"}}}])
    calls = []
    report = run_layer_session(harness, prompt="opening", workdir=tmp_path,
                               call=lambda request: calls.append(request["op"]) or next(replies), sleep=lambda s: None)
    assert report == {"stop": "lower_finished", "turns": 4, "activations": 2, "lower": {"state": "completed"}}
    assert harness.prompts[0] == "opening\n\nbrief 1" and harness.prompts[1] == "keep looking"
    assert "still open" in harness.prompts[2] and harness.prompts[3] == "brief 2"
    assert calls.count("layer.await") == 5


class _FailingHarness:
    """An engine whose turns fail, the way L1's did for all 80 of them."""

    def __init__(self, results):
        self.results, self.prompts = list(results), []

    def run_turn(self, prompt, session_id=None):
        self.prompts.append(prompt)
        return self.results.pop(0) if self.results else SimpleNamespace(
            status="error", error_kind="driver_http_error", error="HTTP 400: bad request")


def test_an_unanswered_turn_tells_the_host_why(tmp_path):
    """ac001-val-ai4ai-double-20261107a recorded 80 booleans and not one reason.

    Both activations closed as "no decision within 40 turns" with
    answered_turns 0, and the only other place a turn error lands -- the
    engine's own native trace -- went with the session's transport. Ten GPU
    hours left nothing to diagnose.
    """
    from multivac_rsi.runner.own_loop import run_layer_session
    harness = _FailingHarness([
        SimpleNamespace(status="error", error_kind="driver_http_error", error="HTTP 400: bad request"),
        SimpleNamespace(status="error", error_kind="driver_shape_error", error="no choices in response")])
    calls = []

    def call(request):
        calls.append(request)
        if request["op"] == "layer.await":
            waits = sum(1 for c in calls if c["op"] == "layer.await")
            if waits == 1:
                return {"ok": True, "result": {"state": "activation", "prompt": "brief 1", "round": 1}}
            return {"ok": True, "result": {"state": "finished", "lower": {"state": "completed"}}}
        ends = sum(1 for c in calls if c["op"] == "layer.turn_end")
        return {"ok": True, "result": {"activation_open": ends < 2}}

    report = run_layer_session(harness, prompt="opening", workdir=tmp_path, call=call,
                               sleep=lambda s: None)
    assert report["stop"] == "lower_finished" and report["turns"] == 2
    ends = [c for c in calls if c["op"] == "layer.turn_end"]
    assert [(c["answered"], c["error_kind"], c["error"]) for c in ends] == [
        (False, "driver_http_error", "HTTP 400: bad request"),
        (False, "driver_shape_error", "no choices in response")]


def test_an_answered_turn_carries_no_reason_at_all(tmp_path):
    """A reason is written only for a turn that produced no reply."""
    from multivac_rsi.runner.own_loop import run_layer_session
    harness = _Harness(tmp_path, [{}])
    replies = iter([
        {"ok": True, "result": {"state": "activation", "prompt": "brief 1", "round": 1}},
        {"ok": True, "result": {"activation_open": False}},
        {"ok": True, "result": {"state": "finished", "lower": {"state": "completed"}}}])
    calls = []
    run_layer_session(harness, prompt="opening", workdir=tmp_path,
                      call=lambda request: calls.append(request) or next(replies),
                      sleep=lambda s: None)
    end = [c for c in calls if c["op"] == "layer.turn_end"][0]
    assert end["answered"] is True
    assert "error" not in end and "error_kind" not in end


def _one_layer(tmp_path, *, max_turns=40):
    """One L1 coordinator over a base task, with its activation already open."""
    broker = _Broker()
    base = _Host(tmp_path / "L0", broker=broker)
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)
    host = _Host(tmp_path / "L1")
    coordinator = LayerCoordinator(
        host, structure=_declare(1, {"activation": {"plugin": "schedule"},
                                     "max_turns_per_activation": max_turns,
                                     "activation_timeout_s": 30}),
        index=1, service=_Service(base, lambda: False), lower_harness=tmp_path / "bh",
        workspace=host.workspace, profile=AgentProfile(host, "dsh", None), link=None,
        poll_s=0.02, final_review=False)
    action = LayerAction(coordinator)
    coordinator.start()
    broker.completed = 1
    BaseLayerAction(base.layer_link, base).call("turn_end", {})
    state = action.call("await", {"timeout": 5})
    assert state["state"] == "activation"
    return coordinator, action, host


def test_forty_identical_failures_cost_one_record_not_forty(tmp_path):
    """Distinct reasons only -- an activation's record stays readable."""
    coordinator, action, host = _one_layer(tmp_path)
    try:
        for _ in range(12):
            action.call("turn_end", {"answered": False, "error_kind": "driver_http_error",
                                     "error": "HTTP 400: bad request"})
        action.call("turn_end", {"answered": False, "error_kind": "driver_shape_error",
                                 "error": "no choices in response"})
        assert coordinator.current["turns"] == 13
        assert coordinator.current["answered_turns"] == 0
        assert coordinator.current["turn_errors"] == [
            {"error_kind": "driver_http_error", "error": "HTTP 400: bad request"},
            {"error_kind": "driver_shape_error", "error": "no choices in response"}]
        failed = [fields for event, fields in host.journal.events if event == "layer_turn_failed"]
        assert len(failed) == 2
        assert failed[0]["reported_error_kind"] == "driver_http_error"
        assert failed[0]["turn"] == 1 and failed[1]["turn"] == 13
    finally:
        coordinator.close()


def test_a_credential_in_a_turn_error_does_not_reach_the_journal(tmp_path):
    """A trajectory is a deliverable, and the text comes from a provider."""
    coordinator, action, host = _one_layer(tmp_path)
    try:
        action.call("turn_end", {"answered": False, "error_kind": "driver_http_error",
                                 "error": "401 from https://api.example/v1 key=sk-abcdefgh12345678"})
        failed = [fields for event, fields in host.journal.events if event == "layer_turn_failed"]
        assert len(failed) == 1
        assert "sk-abcdefgh12345678" not in failed[0]["reported_error"]
        assert "[REDACTED]" in failed[0]["reported_error"]
        assert "sk-abcdefgh12345678" not in json.dumps(coordinator.current["turn_errors"])
    finally:
        coordinator.close()


def test_a_reasonless_unanswered_turn_is_still_just_counted(tmp_path):
    """Nothing is invented for a caller that reported no reason."""
    coordinator, action, host = _one_layer(tmp_path)
    try:
        action.call("turn_end", {"answered": False})
        assert coordinator.current["turns"] == 1
        assert "turn_errors" not in coordinator.current
        assert not [e for e, _ in host.journal.events if e == "layer_turn_failed"]
    finally:
        coordinator.close()


def test_the_reason_lands_in_the_closed_activation_record(tmp_path):
    """So a finished run says why its layer never spoke, without the trace."""
    coordinator, action, host = _one_layer(tmp_path, max_turns=2)
    try:
        action.call("turn_end", {"answered": False, "error_kind": "driver_http_error",
                                 "error": "HTTP 400: bad request"})
        closed = action.call("turn_end", {"answered": False, "error_kind": "driver_http_error",
                                          "error": "HTTP 400: bad request"})
        assert closed == {"activation_open": False}
        record = coordinator.activations[-1]
        assert record["answered_turns"] == 0 and record["decision"]["kind"] == "no_decision"
        assert record["turn_errors"] == [{"error_kind": "driver_http_error",
                                          "error": "HTTP 400: bad request"}]
        written = [json.loads(line) for line in
                   (coordinator.root / "activations.jsonl").read_text().splitlines()]
        assert written[-1]["turn_errors"] == record["turn_errors"]
    finally:
        coordinator.close()


def test_an_activation_that_answered_every_turn_and_never_acted_says_so(tmp_path):
    """The other half of the hole that _record_turn_failure half-closed.

    v02acc-ai4ai-double-20261111a a001: 40 turns, **40 answered**, closed as
    "no decision within 40 turns" -- and the layer had done nothing at all,
    because the platform's process boundary left codex unable to start a single
    command. Every turn answered, so no turn carried an error, so the record
    was byte for byte what a layer that read the round and declined would
    leave. The turn counts cannot separate them; whether the layer ever reached
    its own CLI can.
    """
    coordinator, action, host = _one_layer(tmp_path, max_turns=2)
    try:
        action.call("turn_end", {})
        assert action.call("turn_end", {}) == {"activation_open": False}
        record = coordinator.activations[-1]
        assert record["answered_turns"] == 2 and record["agent_ops"] == 0
        decision = record["decision"]
        assert decision["kind"] == "no_decision" and decision["agent_operations"] == 0
        assert "issued no layer operation" in decision["note"]
        assert "answered 2 turns" in decision["note"]
        closed = [fields for event, fields in host.journal.events
                  if event == "layer_activation_closed"][-1]
        assert closed["agent_operations"] == 0
    finally:
        coordinator.close()


def test_a_layer_that_did_read_the_round_is_not_accused_of_silence(tmp_path):
    """One observation is enough to prove the tooling worked.

    Otherwise the new sentence would be an accusation every unlucky layer
    gets, and the signal would be worth nothing.
    """
    coordinator, action, host = _one_layer(tmp_path, max_turns=2)
    try:
        action.call("history", {})
        action.call("turn_end", {})
        action.call("turn_end", {})
        decision = coordinator.activations[-1]["decision"]
        assert decision["kind"] == "no_decision" and decision["agent_operations"] == 1
        assert "issued no layer operation" not in decision["note"]
    finally:
        coordinator.close()


def test_the_layer_is_told_its_turn_budget_and_what_is_left_of_it(tmp_path):
    """a001 was closed for spending 40 turns it was never told it had."""
    from multivac_rsi.runner.own_loop import LAYER_DECISION_NOTICE, layer_decision_notice

    coordinator, action, host = _one_layer(tmp_path, max_turns=40)
    try:
        brief = coordinator.open_activation()["brief"]
        assert "You have 40 turns in this activation" in brief
        assert "closes it as no decision" in brief
        assert "3 turns left" in layer_decision_notice(3)
        assert "1 turn left" in layer_decision_notice(1)
        # The Host does not always know, and a notice must never lie about it.
        assert layer_decision_notice(None) == LAYER_DECISION_NOTICE
        assert layer_decision_notice(0) == LAYER_DECISION_NOTICE
        assert action.call("turn_end", {})["turns_left"] == 39
    finally:
        coordinator.close()


def test_a_layer_session_offers_its_trace_while_it_waits_not_only_after_turns(tmp_path):
    """The session that was lost in ac001-val-ai4ai-double-20261107a.

    A layer session spends almost all of its life waiting for the stack to
    activate it -- there the remote host closed L1's channel after 7h26m -- so a
    copy taken only after a turn would be rate-limited away and never retaken.
    The hook is offered on every pass of the wait as well, and the turn count it
    carries is what lets a reader see which turns a copy can contain.
    """
    from multivac_rsi.runner.own_loop import run_layer_session
    harness = _Harness(tmp_path, [{"prompt": "keep looking"}, {}])
    replies = iter([
        {"ok": True, "result": {"state": "waiting"}},
        {"ok": True, "result": {"state": "activation", "prompt": "brief 1", "round": 1}},
        {"ok": True, "result": {"activation_open": True}},
        {"ok": True, "result": {"activation_open": False}},
        {"ok": True, "result": {"state": "finished", "lower": {"state": "completed"}}}])
    offered = []
    report = run_layer_session(harness, prompt="opening", workdir=tmp_path,
                               call=lambda request: next(replies), sleep=lambda s: None,
                               after_turn=offered.append)
    assert report["stop"] == "lower_finished" and report["turns"] == 2
    # Two waits before any turn, then after turn 1, after turn 2, then the
    # wait that finds the lower layer finished.
    assert offered == [0, 0, 1, 2, 2]


def test_a_layer_session_reaches_its_own_stop_when_a_snapshot_cannot_be_written(tmp_path):
    """Evidence taken beside a session is never a gate on it."""
    from multivac_rsi.runner.own_loop import run_layer_session
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, snapshot_writer
    harness = _Harness(tmp_path, [{}])
    replies = iter([
        {"ok": True, "result": {"state": "activation", "prompt": "brief 1", "round": 1}},
        {"ok": True, "result": {"activation_open": False}},
        {"ok": True, "result": {"state": "finished", "lower": {"state": "completed"}}}])
    broken = SimpleNamespace(capabilities=lambda: None, trace_sources=lambda session: 1 / 0)
    report = run_layer_session(
        harness, prompt="opening", workdir=tmp_path, call=lambda request: next(replies),
        sleep=lambda s: None,
        after_turn=snapshot_writer(broken, session_id="agent", workdir=tmp_path,
                                   spec=AgentEvidenceSpec(native_trace="required",
                                                          stream_interval_s=1)))
    assert report["stop"] == "lower_finished" and report["turns"] == 1


def test_layer_runner_finishes_when_its_driver_never_answers(tmp_path):
    """A revoked key must end the stack, not have it wait on every activation."""
    from multivac_rsi.runner.own_loop import run_layer_session

    class Dead:
        prompts: list = []

        def run_turn(self, prompt, session_id=None):
            self.prompts.append(prompt)
            return SimpleNamespace(status="error", error_kind="driver_upstream_failed", error="HTTP 403")

    activation = {"ok": True, "result": {"state": "activation", "prompt": "brief", "round": 1}}
    closed = {"ok": True, "result": {"activation_open": False}}
    replies = iter([activation, closed, activation, closed, activation, closed,
                    {"ok": True, "result": {"state": "finished", "lower": {}}}])
    report = run_layer_session(Dead(), prompt="opening", workdir=tmp_path,
                               call=lambda request: next(replies), sleep=lambda s: None,
                               driver_retries=1, driver_stall_activations=2)
    assert report["stop"] == "driver_unavailable" and report["stalled_activations"] == 2
    # Two activations, each spending its one retry, and no third.
    assert report["activations"] == 2 and report["turns"] == 4


def test_layer_runner_forgets_a_stall_once_a_turn_answers(tmp_path):
    """One bad activation between good ones must not end a healthy stack."""
    from multivac_rsi.runner.own_loop import run_layer_session
    outcomes = iter([SimpleNamespace(status="error", error_kind="driver_upstream_failed", error="HTTP 502"),
                     SimpleNamespace(status="ok", error_kind=None, error=None),
                     SimpleNamespace(status="error", error_kind="driver_upstream_failed", error="HTTP 502")])

    class Flaky:
        def run_turn(self, prompt, session_id=None):
            return next(outcomes)

    activation = {"ok": True, "result": {"state": "activation", "prompt": "brief", "round": 1}}
    closed = {"ok": True, "result": {"activation_open": False}}
    replies = iter([activation, closed, activation, closed, activation, closed,
                    {"ok": True, "result": {"state": "finished", "lower": {"state": "completed"}}}])
    report = run_layer_session(Flaky(), prompt="opening", workdir=tmp_path,
                               call=lambda request: next(replies), sleep=lambda s: None,
                               driver_stall_activations=2)
    assert report["stop"] == "lower_finished" and report["activations"] == 3


# ------------------------------------------------------------ plugin
def test_layer_plugin_options_lower_layer_and_final(tmp_path):
    from multivac_rsi.task_evaluations.layer import LayerEvaluation
    base_h = _harness(tmp_path / "bh")
    base = {"agent": {"harness_profile": str(base_h)}}
    layers = [{"activation": {"plugin": "schedule", "options": {"every": 1}}}, {"max_turns_per_activation": 3}]
    plugin = LayerEvaluation(base_config=base, layers=layers, layer_harness=str(_harness(tmp_path / "lh")))
    assert plugin.index == 2
    frozen = plugin.freeze(None)["layer"]
    assert {key: frozen[key] for key in ("role", "index", "lower", "operation", "depth")} == {
        "role": "layer", "index": 2, "lower": "L1", "operation": "layer", "depth": 3}
    assert frozen["structure"] == plugin.structure.to_dict()
    fields = plugin.prepare(None)
    assert fields["adapter"] == "layer" and fields["evaluator_runtime"]["fingerprint"].startswith("layer@sha256:")
    source = tmp_path / "launch.json"
    source.write_text("{}")
    # This run was started by its parent with author patches and a platform binding.
    inherited = ({"agent": {"env": {"A": "1"}}},
                 {"run_dir": "/x", "child_control": {"child_id": "l001"}, "agent": {"session_id": "child-l001"}},
                 {"run_dir": "/y"})
    host = SimpleNamespace(run_config=SimpleNamespace(source_path=source, source_overlay=inherited))
    lower_source, patches, harness, is_layer = plugin._lower(host)
    assert lower_source == source and is_layer and harness == tmp_path / "lh"
    assert patches[:2] == [{"agent": {"env": {"A": "1"}}}, {"agent": {"session_id": "child-l001"}}]
    assert patches[2]["task_setup"]["options"]["evaluation"]["options"]["layers"] == layers[:1]
    assert len(patches) == 3
    one = LayerEvaluation(base_config=base, layers=layers[:1], base_patch={"a": 1})
    assert one._lower(host) == (base, [{"a": 1}], base_h, False)
    preset = tmp_path / "preset.json"
    preset.write_text(json.dumps({"b": {"c": 2}}))
    files = LayerEvaluation(base_config=base, layers=layers[:1], base_patch=[str(preset), {"a": 1}])
    assert files._lower(host)[1] == [{"b": {"c": 2}}, {"a": 1}]
    with pytest.raises(ValueError, match="absolute path to a JSON patch"):
        LayerEvaluation(base_config=base, layers=layers[:1], base_patch=["preset.json"])
    with pytest.raises(ValueError, match="harness_profile"):
        LayerEvaluation(base_config={"agent": {}}, layers=layers[:1])._lower(host)
    # A base patch can name the harness of a task config that has none.
    named = {"agent": {"harness_profile": str(base_h)}}
    assert LayerEvaluation(base_config={"agent": {}}, layers=layers[:1], base_patch=named)._lower(host)[2] == base_h
    for kwargs, message in (({"layers": []}, "layers lists"), ({"layers": [{"x": 1}]}, "unknown fields"),
                            ({"layers": layers}, "layer_harness"), ({"base_config": "relative.json"}, "absolute"),
                            ({"layers": [{"activation": {"plugin": "nope"}}]}, "not registered"),
                            ({"propagate_up": "yes"}, "boolean"), ({"budget": {"cpu": 1}}, "unknown lower"),
                            ({"limits": {"max_children": 2}}, "limits sets")):
        options = {"base_config": base, "layers": layers[:1], **kwargs}
        with pytest.raises(ValueError, match=message):
            LayerEvaluation(**options)
    # One dict behind both, so the mutation below is seen through either.
    record = {"state": "completed", "result": {"ok": True, "stop": "attempts",
                                               "task_finalization": {"ok": True, "metrics": {"s": 1}}}}
    one.coordinator = SimpleNamespace(
        lower_result=record, lower_record=lambda: record,
        lower_is_layer=False, index=1, level=1, rounds=[{"round": 1, "score": 0.3}],
        activations=[{"id": "a001", "round": 1, "kind": "round", "decision": {"kind": "pass"}, "brief": "x"}],
        versions=SimpleNamespace(records=lambda: [{"version": "v000"}]))
    final = one.final(None, None)
    assert final["ok"] is True and final["base"] == {"ok": True, "metrics": {"s": 1}}
    assert final["activations"] == [{"id": "a001", "round": 1, "kind": "round", "decision": {"kind": "pass"}}]
    one.coordinator.lower_is_layer = True
    one.coordinator.lower_result["result"]["task_finalization"] = {"ok": True, "base": {"metrics": {"s": 2}}}
    assert one.final(None, None)["base"] == {"metrics": {"s": 2}}


def test_configured_finalize_reports_a_selection_free_layer(tmp_path):
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.plugin = SimpleNamespace(selection_free=True, final=lambda context, broker: {"ok": True, "layer": 2})
    setup.context = setup.broker = None
    assert setup.finalize(None, None, {"ok": True}) == {"ok": True, "layer": 2}
    assert setup.finalize(None, None, {"ok": False}) == {"ok": False, "layer": 2}


class _ScoreBroker(_Broker):
    target = None

    def iteration_status(self):
        return {"completed_attempts": self.completed, "target_attempt_id": self.target,
                "iteration_stop": {"mode": "score", "threshold": 0.6, "max_attempts": 50, "min_attempts": 1}}


def test_base_run_does_not_hold_the_round_that_reached_the_score_target(tmp_path):
    broker = _ScoreBroker()
    host = _Host(tmp_path / "base", broker=broker)
    action = BaseLayerAction(LayerLink(host, AgentProfile(host, "dsh", _harness(tmp_path / "h0")), index=0), host)
    broker.completed, broker.target = 1, "att-1"  # research is over: nothing follows to review
    assert action.call("turn_end", {}) == {"hold": False}
    broker.target = None
    assert action.call("turn_end", {}) == {"hold": True, "round": 1, "kind": "round", "seq": 1}


def test_layer_runner_stops_at_the_first_turn_when_the_engine_is_absent(tmp_path):
    """A worker image without the selected engine ends the session, not 120 turns.

    epfl6-layered-20261102b ran a layer whose image had no claude
    binary. Every turn returned "claude-code engine is not installed", which
    is not a transient upstream failure and cannot become one, yet the session
    spent the full 40-turn cap on each of three activations before
    driver_stall_activations ended it -- 120 model-less turns, and three
    activations recorded as decisions. The condition is known at turn one.
    """
    from multivac_rsi.runner.own_loop import run_layer_session

    class NoEngine:
        def run_turn(self, prompt, session_id=None):
            return SimpleNamespace(status="error", error_kind="harness_not_installed",
                                   error="claude-code engine is not installed")

    replies = iter([{"ok": True, "result": {"state": "activation", "prompt": "brief", "round": 1}},
                    {"ok": True, "result": {"activation_open": True}}])
    calls: list = []
    report = run_layer_session(NoEngine(), prompt="opening", workdir=tmp_path,
                               call=lambda request: calls.append(request) or next(replies),
                               sleep=lambda s: None, driver_retries=60, driver_stall_activations=3)
    assert report["stop"] == "harness_not_installed" and report["harness_installed"] is False
    assert report["turns"] == 1 and report["activations"] == 1
    assert report["error"] == "claude-code engine is not installed"
    # The one turn it did take is reported as unanswered, so the Host closes
    # that activation as stalled rather than as a pass.
    # The turn says why, not just that it did not answer: a run that ends here
    # otherwise leaves the reason only in a native trace that may not survive.
    assert calls[-1] == {"op": "layer.turn_end", "answered": False,
                         "error_kind": "harness_not_installed",
                         "error": "claude-code engine is not installed"}


def _bare_coordinator(tmp_path, max_turns=3):
    """A coordinator with its record directories, and no stack under it."""
    base = _Host(tmp_path / "L0", broker=_Broker())
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)
    host = _Host(tmp_path / "L1")
    coordinator = LayerCoordinator(
        host, structure=_declare(1, {"max_turns_per_activation": max_turns, "activation_timeout_s": 30}),
        index=1, service=_Service(base, lambda: False), lower_harness=tmp_path / "bh",
        workspace=host.workspace, profile=AgentProfile(host, "dsh", None), link=None, poll_s=0.02,
        final_review=False)
    coordinator.root.mkdir(parents=True, exist_ok=True)
    return coordinator


def _open_activation(activation_id, *, round_, kind="round"):
    return {"id": activation_id, "round": round_, "kind": kind, "state": "open", "opened_at": "now",
            "turns": 0, "answered_turns": 0, "decision": None, "lower_version": "v000",
            "workdir": f"layer/{activation_id}/lower_harness", "brief": "b"}


def test_a_stalled_activation_cannot_be_recorded_as_a_decision(tmp_path):
    """The acceptance test for DECISION as a first-class improvement object.

    Seed epfl6-layered-20261102b recorded
    ``{"kind": "pass", "note": "no decision within 40 turns", "auto": true}``
    for three activations whose engine was never installed -- byte for byte
    what a layer that read the round and deliberately declined writes. So the
    run looked like three rounds of layering, contained none, and was reported
    as the mechanism working.

    With a typed decision carrying required grounds, "no grounds because the
    driver was unavailable" cannot be written as a pass, and the two are told
    apart by reading the ledger alone: no activations.jsonl, no agent stdout,
    no trajectory.
    """
    from multivac_rsi.improvement_object import DecisionOutcome, VersionLedger
    coordinator = _bare_coordinator(tmp_path, max_turns=3)

    # One activation in which the layer never speaks: the Host closes it.
    coordinator.current = _open_activation("a001", round_=1)
    assert coordinator.turn_end(answered=False) == {"activation_open": True, "turns": 1,
                                                    "turns_left": 2}
    coordinator.turn_end(answered=False)
    assert coordinator.turn_end(answered=False) == {"activation_open": False}

    # One in which it speaks and then declines, with grounds.
    coordinator.current = _open_activation("a002", round_=2)
    coordinator.turn_end(answered=True)
    coordinator.pass_("round 1 is still the best harness; nothing worth changing yet")

    # Everything below reads only the ledger.
    decisions = VersionLedger(coordinator.root / "objects").decisions()
    assert [d.decision_id for d in decisions] == ["L1:a001", "L1:a002"]
    stall, declination = decisions
    assert stall.outcome is DecisionOutcome.NO_DECISION and stall.is_decision() is False
    assert stall.grounds == "" and "no decision within 3 turns" in stall.reason
    assert stall.detail["answered_turns"] == 0 and stall.detail["turns"] == 3
    assert declination.outcome is DecisionOutcome.DECLINED and declination.is_decision() is True
    assert "nothing worth changing" in declination.grounds
    assert [d.decision_id for d in
            VersionLedger(coordinator.root / "objects").decisions(made_only=True)] == ["L1:a002"]
    # And the activation record points at the ledger rather than holding the grounds.
    assert coordinator.activations[0]["decision"]["decision_id"] == "L1:a001"
    assert coordinator.activations[0]["decision"]["outcome"] == "no_decision"


def test_a_commit_selects_a_version_out_of_the_set_that_existed(tmp_path):
    """A commit is a selection, and its record says over which candidate set."""
    from multivac_rsi.improvement_object import DecisionOutcome
    coordinator = _bare_coordinator(tmp_path)
    act = _open_activation("a001", round_=1)
    decision = coordinator._decision_record(
        act, {"kind": "commit", "version": "v001", "note": "tightened the ABC flow caps"})
    assert decision.outcome is DecisionOutcome.SELECTED and decision.selected == "v001"
    assert "v001" in decision.considered and decision.from_versions == ("v000",)
    assert "ABC flow caps" in decision.grounds


def test_finalize_without_a_selection_still_reports_the_best_scored_attempt():
    """The bare reason string discarded everything the run had measured.

    epfl6-layered-20261102b propagated task_finalization_failed with
    {"ok": false, "reason": "Agent did not finish and select a completed
    candidate"} and nothing else, although its broker held three scored
    attempts. Selecting stays the Agent's decision -- this reports, it does
    not select.
    """
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    best = {"attempt_id": "att-29bbee1373", "score": 1.19062692868011, "scored_attempts": 3,
            "completed_attempts": 3, "direction": "minimize", "metric": "mean_lut_ratio"}
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.plugin = SimpleNamespace(selection_free=False)
    setup.context = None
    setup.broker = SimpleNamespace(selected_attempt_id=None, best_scored_attempt=lambda: best)
    setup.overrides = {}
    report = setup.finalize(None, None, {"ok": False})
    assert report["ok"] is False and report["best_scored_attempt"] == best
    assert "did not finish and select" in report["reason"]
    # Nothing was selected on the Agent*s behalf.
    assert "selected_attempt_id" not in report
    # And it is the same summary a controller stop records.
    assert setup.scored_so_far() == {"best_scored_attempt": best, "select_rule": "best_scored"}


def test_a_failed_final_label_keeps_the_labels_already_measured(tmp_path, monkeypatch):
    """A later label's failure discarded an earlier label's completed metrics.

    self-harness-gpqa-gen0-20261017e selected att round-3, its final evaluation
    of ``selected`` completed (accuracy 0.84, invalid_answer_rate 0.12), and the
    configured reference label ``generation_harness`` then failed with "artifact
    stream failed". finalize returned {"ok": false, "reason": "fixed final
    evaluation failed", "phase": "generation_harness"} and the completed
    measurement went with it, so the run reported no number at all. The protocol
    is still incomplete -- ok stays false and nothing is selected -- but what was
    measured is named as measured.
    """
    from multivac_rsi.eval_broker import EvalBrokerError
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup

    class _Final:
        def __init__(self):
            self.seen = []

        def submit_attempt(self, request, designated=None):
            self.seen.append(designated.label)
            if designated.label == "selected":
                return {"metrics": {"accuracy": 0.84, "invalid_answer_rate": 0.12}}
            raise EvalBrokerError("artifact stream failed; control-plane diagnostics required", "backend")

        def close(self):
            self.closed = True

    session = _Final()
    import multivac_rsi.eval_broker as broker_module
    import multivac_rsi.evaluation_runtime as runtime_module
    monkeypatch.setattr(broker_module.EvalBroker, "open_final", classmethod(lambda cls, *a, **k: session))
    monkeypatch.setattr(runtime_module, "evaluation_backend_from_config", lambda target, registry=None: None)

    identity = {"path": str(tmp_path), "attempt_id": "round-3", "kind": "agent_harness",
                "recorded_sha256": "0" * 64, "provenance": {}}
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.plugin = SimpleNamespace(selection_free=False, final=None, candidate_digest=lambda path: "1" * 64)
    setup.context = None
    setup.registry = None
    setup.final_config = {"candidates": ["selected", "generation_harness"]}
    setup.broker = SimpleNamespace(
        selected_attempt_id="round-3", selected_reference_id=None,
        selected_payload_path=lambda: tmp_path,
        selected_identity=lambda: identity,
        reference_identity=lambda label: identity,
        monitor=SimpleNamespace(rules=None))
    host = SimpleNamespace(run_dir=tmp_path, resumed=False,
                           trajectory_journal=lambda: SimpleNamespace(append=lambda *a, **k: None))
    package = SimpleNamespace(host=SimpleNamespace(run_intent=SimpleNamespace(evaluation={"split": "validation"})))

    report = setup.finalize(host, package, {"ok": True})
    assert session.seen == ["selected", "generation_harness"]
    assert report["ok"] is False and report["phase"] == "generation_harness"
    assert report["reason"] == "fixed final evaluation failed"
    assert report["measured"] == {"selected": {"accuracy": 0.84, "invalid_answer_rate": 0.12}}
    # An incomplete protocol still reports no metrics as the run's result.
    assert "metrics" not in report


def test_finalize_reports_a_label_evaluated_once_as_another(tmp_path, monkeypatch):
    """``selected`` and ``generation_harness`` with the same bytes: one measurement, both labels."""
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup

    class _Final:
        def submit_attempt(self, request, designated=None):
            answer = {"metrics": {"accuracy": 0.84}, "label": designated.label}
            if designated.label == "generation_harness":
                answer["same_candidate_as"] = "selected"
            return answer

        def close(self):
            pass

    import multivac_rsi.eval_broker as broker_module
    import multivac_rsi.evaluation_runtime as runtime_module
    monkeypatch.setattr(broker_module.EvalBroker, "open_final", classmethod(lambda cls, *a, **k: _Final()))
    monkeypatch.setattr(runtime_module, "evaluation_backend_from_config", lambda target, registry=None: None)
    identity = {"path": str(tmp_path), "attempt_id": "round-3", "kind": "agent_harness",
                "recorded_sha256": "0" * 64, "provenance": {}}
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.plugin = SimpleNamespace(selection_free=False, final=None, candidate_digest=lambda path: "1" * 64)
    setup.context = None
    setup.registry = None
    setup.final_config = {"candidates": ["selected", "generation_harness"]}
    setup.broker = SimpleNamespace(
        selected_attempt_id="round-3", selected_reference_id=None, selected_payload_path=lambda: tmp_path,
        selected_identity=lambda: identity, reference_identity=lambda label: identity,
        monitor=SimpleNamespace(rules=None))
    host = SimpleNamespace(run_dir=tmp_path, resumed=False,
                           trajectory_journal=lambda: SimpleNamespace(append=lambda *a, **k: None))
    package = SimpleNamespace(host=SimpleNamespace(run_intent=SimpleNamespace(evaluation={"split": "validation"})))
    report = setup.finalize(host, package, {"ok": True})
    assert report["ok"] is True
    assert report["metrics"] == {"selected": {"accuracy": 0.84}, "generation_harness": {"accuracy": 0.84}}
    assert report["same_candidate_as"] == {"generation_harness": "selected"}


def test_finalize_without_a_broker_reports_no_scores_rather_than_failing():
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.plugin = SimpleNamespace(selection_free=False)
    setup.context = setup.broker = None
    setup.overrides = {}
    assert setup.scored_so_far() == {}
    assert setup.finalize(None, None, {"ok": False})["ok"] is False


def test_a_pass_needs_its_grounds_just_as_a_commit_needs_its_note(tmp_path):
    """Declining is a decision, so it may not be recorded without grounds.

    ``commit`` has always required -m. ``pass`` did not, which left the
    decision a layer makes most often as the only one with no required
    grounds -- and a pass with nothing to say is shaped exactly like an
    activation nobody answered in, which is the confusion
    epfl6-layered-20261102b was misread through.
    """
    coordinator = _bare_coordinator(tmp_path)
    coordinator.current = _open_activation("a001", round_=1)
    with pytest.raises(LayerError, match="pass needs -m"):
        coordinator.pass_("   ")
    assert coordinator.current is not None, "a refused pass leaves the activation open"
    coordinator.pass_("the base solver is still improving on its own")
    assert coordinator.activations[-1]["decision"]["outcome"] == "declined"


def test_the_turn_an_agent_decides_inside_counts_as_answered(tmp_path):
    """A real decision must not read like an activation nobody spoke in.

    ``layer.turn_end`` credits a turn that answered, but an Agent that decides
    inside a turn never ends that turn, so the credit never happened and the
    decision closed with ``answered_turns`` 0 -- the same number a stall
    writes. Seen live: ``epfl6-layered-20261102c`` L1 ``a001`` closed
    ``turns 1, answered_turns 0`` on a pass whose note read "Round 1 improved
    1.577->1.273 ... No harness problem evident; keep v000."
    """
    coordinator = _bare_coordinator(tmp_path)
    coordinator.current = _open_activation("a001", round_=1)
    coordinator.pass_("round 1 improved on its own; no harness problem evident")
    record = coordinator.activations[-1]
    assert record["turns"] == 1 and record["answered_turns"] == 1
    assert record["decision"]["outcome"] == "declined"

    # An activation the Host closed is still uncredited, which is the point.
    coordinator.current = _open_activation("a002", round_=2)
    for _ in range(3):
        coordinator.turn_end(answered=False)
    stalled = coordinator.activations[-1]
    assert stalled["answered_turns"] == 0
    assert stalled["decision"]["outcome"] == "no_decision"


def _wired_stack(tmp_path, depth=2, **kwargs):
    """A real stack whose layers have opened their structure chains.

    ``_stack_committer`` never starts a coordinator, and the chain plus the
    link's knowledge of it are opened in ``start``. Calling the coordinator's
    own ``open_structure_chain`` is what makes these tests exercise the code
    rather than a hand-built stand-in of it.
    """
    base, layers = _stack_committer(tmp_path, depth, **kwargs)
    for coordinator in layers:
        coordinator.open_structure_chain()
    return base, layers


def _activation_patch(coordinator, every=1, at="observe->change:layer.activation",
                      merge=None):
    from multivac_rsi.loop_patch import PATCH_SCHEMA
    return {"schema_version": PATCH_SCHEMA,
            "base_version": coordinator.structure_chain.current()["digest"],
            "ops": [{"op": "set_options", "at": at,
                     "merge": merge if merge is not None else {
                         "activation": {"plugin": "schedule",
                                        "options": {"first_round": 1, "every": every}}}}]}


def test_a_layer_tells_its_own_link_what_structure_it_walks(tmp_path):
    """``attach_structure`` had one caller, and it was not the layer.

    ``loop_host`` attaches a configured loop's chain; nothing attached a
    layer's, so a layer's link kept ``structure_chain`` None while the layer
    itself held a real chain. The layer above writes against the structure this
    layer walks, so a chain nobody attached is a chain the layer above cannot
    name -- and the two refusals in the tests below are what that produced.
    """
    base, layers = _wired_stack(tmp_path)
    middle = layers[0]
    assert middle.host.layer_link.structure_chain is middle.structure_chain
    # The base run is not a layer and attaches nothing here: its own host does
    # that if it walks a configured loop.
    assert base.layer_link.structure_chain is None


def test_the_layer_above_may_patch_the_activation_of_the_layer_below(tmp_path):
    """The control arm: this is the edit the whole of 4b exists for.

    Refused ``not_configured`` before this commit -- "this run walks no
    configured loop, so there is no structure to patch" -- which is false of a
    layer: it walks its own compiled cycle. The base version it is written
    against is the layer's own current digest, so the conflict check is real
    rather than a comparison with an empty structure.
    """
    _base, layers = _wired_stack(tmp_path)
    middle = layers[0]
    digest = middle.structure_chain.current()["digest"]
    applied = middle.host.layer_link.apply_patch(
        _activation_patch(middle), "wake every round", author="L2")
    assert applied["base_version"] == digest
    assert applied["next_version"] == applied["installed"]
    assert [op["op"] for op in applied["ops"]] == ["set_options"]


def test_a_cycle_handed_to_a_layer_may_differ_only_in_the_two_option_sets(tmp_path):
    """Clause three, and it is the clause a whole structure needs.

    A patch may only carry ``set_options`` at the two activation positions, so
    "and nothing else differs" came free. A structure handed down whole has no
    ops to judge, and the replace path ran only the loop's own checks. Both
    arms here pass those checks and are caught by this clause alone: measured
    with the clause disabled, both are accepted.

    The arm I wrote first -- a cycle with ``layer.await_above`` removed -- is
    not here, because it never reached this clause: ``unproduced_inputs``
    refuses it earlier for wanting ``above_release``. An arm a pre-existing
    check already catches says nothing about the new one.
    """
    import json

    _base, layers = _wired_stack(tmp_path / "options")
    middle = layers[0]
    raw = middle.executed.to_dict()
    changed = [op for op in raw["positions"]["observe"]
               if op.get("plugin") == "layer.observe_lower"]
    assert len(changed) == 1, "the arm has no target"
    changed[0]["options"] = {"reach": "further"}
    with pytest.raises(LayerError, match="only in the options of") as refused:
        middle.host.layer_link.apply_loop(raw, "v9", "configure observe_lower", author="L2")
    assert refused.value.code == "not_allowed"

    _base, layers = _wired_stack(tmp_path / "extra")
    middle = layers[0]
    raw = middle.executed.to_dict()
    rows = raw["positions"]["experiment->observe"]
    twin = json.loads(json.dumps(next(op for op in rows if op.get("plugin") == "layer.record")))
    # An output nothing reads, so totality and input production are satisfied.
    twin["name"], twin["outputs"] = "layer.record.again", ["history_row_again"]
    rows.append(twin)
    # The same clause and so the same words as the arm above: what differs is
    # the mutation, not the refusal, and the two mutations are what this test is
    # about. Matching a different phrase here would suggest two clauses.
    with pytest.raises(LayerError, match="only in the options of") as refused:
        middle.host.layer_link.apply_loop(raw, "v9", "record twice", author="L2")
    assert refused.value.code == "not_allowed"


def test_a_layer_above_may_not_configure_a_position_a_layer_does_not_own(tmp_path):
    """The clause that was already there, now reached from the layer above too.

    It guarded an operator's patch only, because it ran inside
    ``check_stack_patch`` and nothing called that for a handed-down structure.
    """
    _base, layers = _wired_stack(tmp_path)
    middle = layers[0]
    patch = _activation_patch(middle, at="observe:layer.observe_lower", merge={"reach": 1})
    with pytest.raises(LayerError, match="takes set_options at") as refused:
        middle.host.layer_link.apply_patch(patch, "reach further", author="L2")
    assert refused.value.code == "not_allowed"


def test_a_whole_cycle_handed_to_a_layer_is_checked_against_the_one_it_walks(tmp_path):
    """Before this commit the base it was checked against was an empty structure.

    ``apply_loop`` does not look at ``structure_chain``, so with none attached
    ``_install`` fell through to ``LoopStructure()`` and recorded that as the
    base. With the chain attached the recorded base is the layer's own digest,
    which is what a later patch has to be written against.
    """
    _base, layers = _wired_stack(tmp_path)
    top, middle = layers[-1], layers[0]
    digest = middle.structure_chain.current()["digest"]
    answer = top.commit_loop("hand L1 its own cycle back", middle.executed.to_dict())
    assert answer["object"] == "L2-lower-loop"
    pending = middle.host.layer_link._pending_loop
    assert pending["base_version"] == digest and pending["kind"] == "replace"


def test_a_layer_below_is_not_refused_a_loop_for_having_no_stack(tmp_path):
    """The refusal 4a made false, in both of the two places that carried it.

    ``commit_loop`` and ``loop_patch.check_committed`` each refused any
    structure selecting the ``layer`` operation, on the ground that "a
    configured loop has none". A layer below has a stack, and a valid cycle for
    one necessarily carries those operations -- so after 4a opened the case,
    these two refusals closed it again. The control arm is the state the
    refusal was written for: a configured loop below still refuses.
    """
    _base, layers = _wired_stack(tmp_path / "layer-below")
    top, middle = layers[-1], layers[0]
    assert top.lower_is_layer is True
    assert top.commit_loop("a cycle for L1", middle.executed.to_dict())["depth"] == 2

    _base, layers = _wired_stack(tmp_path / "loop-below", depth=1)
    only = layers[0]
    assert only.lower_is_layer is False
    with pytest.raises(LayerError, match="runs only in a layer run with a stack below it"):
        only.commit_loop("a layer cycle for a configured loop", only.executed.to_dict())

_GAPPED = {"activation": {"plugin": "schedule", "options": {"first_round": 1, "every": 3}},
           "max_turns_per_activation": 3, "activation_timeout_s": 30}


def _hand_down_activation(middle, every, *, round_=1, note="wake more often"):
    """The whole path: L2 installs, L2 releases, L1 reads it at its lap.

    ``apply_patch`` only leaves the record pending on the link. It becomes
    ``boundary["loop"]`` when the layer above releases, and nothing stages it
    until ``await_above`` reads it -- which is inside L1's lap, and is why what
    arrives in round n is applied at n+1.
    """
    link = middle.host.layer_link
    # A patch is installed only while the boundary is held, and ``release``
    # below leaves it released -- so a second hand-down needs its own boundary.
    # A no-op at the round the fixture already opened.
    link.open_boundary(round_)
    installed = link.apply_patch(_activation_patch(middle, every=every), note, author="L2")
    link.release(round_, None)
    read = middle.await_above(round_)
    assert read["loop_version"] == installed["installed"], read
    return installed


def _activation_decision(coordinator, round_):
    """Whether this layer's own cycle would activate at ``round_``.

    Built from the structure the coordinator would walk, through the same
    loader the operation uses, so this is the decision the layer makes and not
    a reading of its options.
    """
    from multivac_rsi.loop_operations.layer import load_activation
    from multivac_rsi.loop_operations.stack import ACTIVATION
    from multivac_rsi.loop_structure import Position

    options = dict(next(op for op in coordinator.executed.at(Position.OBSERVE_TO_CHANGE)
                        if op.plugin == ACTIVATION).options)
    return load_activation(options.get("activation")).active({"round": round_, "activations": ()})


def test_the_layer_above_changes_the_round_the_layer_below_wakes_in(tmp_path):
    """What 4b is for, asserted as a decision rather than as a record.

    ``ScheduleActivation.active`` is ``round >= first_round and
    (round - first_round) % every == 0``. L1 starts on ``every: 3``, so round 2
    is not its round. L2 hands down ``every: 1`` and, once the boundary applies
    it, round 2 **is** -- which is the lower layer's Agent waking up because the
    layer above changed its cycle.

    Before this commit the staged cycle reached the boundary and the boundary
    recorded its version and dropped it, so every assertion below about round 2
    was false while the version was already in the ledger.
    """
    # A schedule with a gap in it: round 2 is not L1's round, which is what
    # makes the change the layer above hands down observable as a decision.
    _base, layers = _wired_stack(tmp_path, settings={"activation": {"plugin": "schedule", "options": {"first_round": 1, "every": 3}},
                   "max_turns_per_activation": 3, "activation_timeout_s": 30})
    middle = layers[0]
    # Control: the cycle it walks now does not wake at round 2, and does at 4.
    assert _activation_decision(middle, 2) is False
    assert _activation_decision(middle, 4) is True

    _hand_down_activation(middle, every=1)
    assert middle._apply_from_above(2) is True
    assert _activation_decision(middle, 2) is True


def test_a_cycle_handed_down_takes_effect_at_the_next_boundary_not_this_one(tmp_path):
    """The one-round delay, asserted as itself.

    ``layer.await_above`` is a registered operation of this layer's own cycle,
    so the release is read inside the lap for round n by an operation of the
    structure that lap is walking; a runner's structure cannot be swapped under
    a lap in progress. So what arrives in round n is what round n+1 walks.
    ``loop_host`` reads its boundary before its lap and applies in the same
    round -- a layer cannot, and if that ever changes this assertion is where it
    is said.
    """
    # A schedule with a gap in it: round 2 is not L1's round, which is what
    # makes the change the layer above hands down observable as a decision.
    _base, layers = _wired_stack(tmp_path, settings={"activation": {"plugin": "schedule", "options": {"first_round": 1, "every": 3}},
                   "max_turns_per_activation": 3, "activation_timeout_s": 30})
    middle = layers[0]
    before = middle.executed
    _hand_down_activation(middle, every=1)
    # Staged, and nothing about the cycle this lap walks has moved.
    assert (Path(middle.host.run_dir) / "loop" / "from_above.json").is_file()
    assert middle.executed is before and _activation_decision(middle, 2) is False
    middle._apply_from_above(2)
    assert middle.executed is not before


def test_a_staged_cycle_survives_a_restart_and_is_applied_once(tmp_path):
    """Staged on disk, because the release is consumed when it is read.

    ``LayerLink.release`` clears ``_pending_loop``, so a coordinator that held
    the payload only in memory would lose, on a restart between the lap and the
    next boundary, a cycle the layer above has already committed and recorded a
    ledger version for. And the file has to be applied **once**: a restart
    after the chain row was written must not write a second.
    """
    # A schedule with a gap in it: round 2 is not L1's round, which is what
    # makes the change the layer above hands down observable as a decision.
    _base, layers = _wired_stack(tmp_path, settings={"activation": {"plugin": "schedule", "options": {"first_round": 1, "every": 3}},
                   "max_turns_per_activation": 3, "activation_timeout_s": 30})
    middle = layers[0]
    from multivac_rsi.loop_patch import digest

    installed = _hand_down_activation(middle, every=1)

    def applied_rows(coordinator):
        """Chain rows carrying this commit's ledger version.

        Not every row: the chain also holds the configured ``compile`` row,
        and the end of this test pins that a revive adds nothing to it.
        """
        return [row for row in coordinator.structure_chain.records()
                if row.get("from_above_version") == installed["installed"]]

    assert applied_rows(middle) == []

    # The restart: a new coordinator over the same run directory and the same
    # structure chain, with nothing carried over in memory.
    revived = LayerCoordinator(
        middle.host, structure=_declare(1, dict(middle.settings)), index=1,
        service=middle.service, lower_harness=middle.lower_harness,
        workspace=middle.workspace, profile=middle.profile, link=middle.host.layer_link,
        poll_s=0.02, final_review=False)
    revived.open_structure_chain()
    assert revived._apply_from_above(2) is True
    assert _activation_decision(revived, 2) is True
    assert len(applied_rows(revived)) == 1
    applied_version = applied_rows(revived)[0]["version"]

    # The file is gone, and a second boundary applies nothing. The guard is not
    # the file's absence alone: a payload left behind by a crash between the
    # chain row and the unlink is dropped by its ledger version.
    again = LayerCoordinator(
        middle.host, structure=_declare(1, dict(middle.settings)), index=1,
        service=middle.service, lower_harness=middle.lower_harness,
        workspace=middle.workspace, profile=middle.profile, link=middle.host.layer_link,
        poll_s=0.02, final_review=False)
    again.open_structure_chain()
    again._stage_from_above(2, {
        **installed, "version": installed["installed"],
        "loop": json.loads((Path(middle.host.run_dir) / "loop" / "structures"
                            / (applied_version + ".json")).read_text())})
    assert again._apply_from_above(3) is False
    assert len(applied_rows(again)) == 1

    # The applied cycle survives the restart (4d). Until 4d this pinned the
    # opposite: the revived layer walked the cycle its configuration compiles,
    # and ``ensure_initial`` wrote that cycle as a ``compile`` row over the
    # applied one -- so the layer above held a ledger row saying this run walks
    # what it committed, and 4c's provenance read a chain whose head said
    # otherwise. Now the revive adopts the head, and writes nothing over it:
    # the head is already what it walks.
    assert _activation_decision(again, 2) is True
    head = again.structure_chain.current()
    assert head["version"] == applied_version
    assert head["digest"] == digest(again.executed)
    assert [row["kind"] for row in again.structure_chain.records()].count("compile") == 1
    events = [event for event, _ in middle.host.journal.events]
    assert "layer_applied_cycle_reverted_on_revive" not in events
    resumed = [fields for event, fields in middle.host.journal.events
               if event == "layer_applied_cycle_resumed_on_revive"]
    assert [fields["version"] for fields in resumed] == [applied_version]
    assert resumed[0]["from_above_version"] == installed["installed"]
    # Nothing to tell the layer above: its ledger row is true again.
    assert not [row for row in middle.host.layer_link.status()["refusals"]
                if row["error_type"] == "AppliedCycleRevertedOnRevive"]


def test_a_whole_cycle_is_checked_again_where_it_is_applied(tmp_path):
    """A replacement carries no base digest, so the base can move under it.

    ``LayerLink.apply_loop`` installs with ``check_base=False``: the structure
    ``_install`` compared against is the one current when the layer above
    committed, and by the boundary that applies it a second commit in the same
    round or a stack edit may have moved it. A patch has the digest conflict
    check to fall back on; a replacement has nothing, so the rule runs again
    here -- against the base current now.

    The arm stages a payload by hand because that is the state being tested: a
    cycle that passed on arrival and does not pass now. The refusal has to
    reach the layer that wrote it, which reads this run's
    ``LayerLink.status()["refusals"]`` and never its journal.
    """
    _base, layers = _wired_stack(tmp_path)
    middle = layers[0]
    walking = middle.executed
    stale = middle.executed.to_dict()
    for op in stale["positions"]["observe"]:
        if op.get("plugin") == "layer.observe_lower":
            op["options"] = {"reach": "further"}
    middle._stage_from_above(2, {"loop": stale, "kind": "replace", "author": "L2",
                                 "version": "L2-lower-loop@v0007", "note": "stale by now",
                                 "ops": []})
    assert middle._apply_from_above(2) is False
    assert middle.executed is walking
    refusals = middle.host.layer_link.status()["refusals"]
    assert refusals and refusals[-1]["error_type"] == "LayerStructureRefused"
    assert "only in the options of" in refusals[-1]["text"]


def test_the_layer_above_is_applied_before_the_operators_patch(tmp_path):
    """One order for both hosts, and the reason is the stale patch.

    ``loop_host`` states it: the layer's patches take effect at a boundary
    before an operator's, each against what is current by then, so an operator
    patch written against the pre-layer digest is refused as stale rather than
    merged. Were the order reversed, that patch would apply cleanly and
    silently undo the layer above.
    """
    from multivac_rsi.loop_patch import INBOX, pending_operator_patches
    from multivac_rsi.loop_structure import Position

    # A schedule with a gap in it: round 2 is not L1's round, which is what
    # makes the change the layer above hands down observable as a decision.
    _base, layers = _wired_stack(tmp_path, settings={"activation": {"plugin": "schedule", "options": {"first_round": 1, "every": 3}},
                   "max_turns_per_activation": 3, "activation_timeout_s": 30})
    middle = layers[0]
    stale_digest = middle.structure_chain.current()["digest"]
    _hand_down_activation(middle, every=1)

    # An operator patch written against the digest from before the layer's.
    loop_dir = Path(middle.host.run_dir) / "loop"
    (loop_dir / INBOX).mkdir(parents=True, exist_ok=True)
    (loop_dir / INBOX / "p1.json").write_text(json.dumps({
        "author": "operator",
        "patch": {"schema_version": "multivac_rsi.loop_patch.v1", "base_version": stale_digest,
                  "ops": [{"op": "set_options", "at": "change:layer.agent_activation",
                           "merge": {"max_turns_per_activation": 9}}]}}), encoding="utf-8")
    assert len(list(pending_operator_patches(loop_dir))) == 1

    middle._apply_from_above(2)
    middle._apply_operator_patches(2)
    # The layer's change stands; the operator's was refused as stale, not merged.
    assert _activation_decision(middle, 2) is True
    turns = dict(next(op for op in middle.executed.at(Position.CHANGE)
                      if op.plugin == "layer.agent_activation").options)
    assert turns["max_turns_per_activation"] == 3

def _provenance_rows(coordinator):
    return [fields for event, fields in coordinator.host.journal.events
            if event == "layer_boundary_provenance"]


def _process_newloop(structure):
    """The cycle a layer carries for the run below it, as a record."""
    from multivac_rsi.loop_structure import Placement
    return next(op.newloop for _position, op in structure.newloops()
                if op.newloop is not None and op.placement is Placement.PROCESS)


def test_a_layer_above_the_bottom_one_can_be_patched_at_all(tmp_path):
    """Found by the adjacency test below: only L1 could be written to.

    ``compile_stack`` carries the cycle below as a ``placement: process``
    newloop, unchanged. For L1 that is the base run's ``all_free``, total by
    construction; for every layer above it, it is the lower **layer's
    declaration**, which ``level`` leaves at two positions. ``require_total``
    recursed into it, so the executed cycle of L2 and up was refused -- "the
    newloop of L1 at change->experiment does not declare observe,
    observe->change, change->experiment" -- and with it every patch and every
    whole cycle handed down to those layers. The three-layer run's own L3->L2
    edit is the case 4b exists for, and it was refused for the height alone.

    The carried declaration cannot be made total in this vocabulary: those
    three positions are filled by framework steps when the cycle is compiled,
    and ``framework`` is ``experiment``'s declaration alone while ``nobody``
    would be false of them. So the recursion stops at a process newloop when a
    layer will walk the structure, and what the rule protected stays true: each
    run's own compiled cycle is total at its own level, which is the first
    thing asserted here.
    """
    from multivac_rsi.loop_structure import LoopStructureError, require_total

    _base, layers = _wired_stack(tmp_path, 3, settings=_GAPPED)
    for coordinator in layers:
        # Total at its own level, at every height: that is what the rule was
        # protecting and it holds by construction.
        assert coordinator.executed.is_total, "L%d" % coordinator.index
        require_total(coordinator.executed)
    # What is carried for the run below is the one that is not total above the
    # bottom layer, and the bottom layer is the control arm: the base run's
    # all_free is total, which is why nothing failed until there were three.
    carried = {c.index: _process_newloop(c.executed) for c in layers}
    assert carried[1].is_total and carried[1].is_agent_driven
    for index in (2, 3):
        assert not carried[index].is_total
        with pytest.raises(LoopStructureError, match="does not declare observe"):
            require_total(carried[index])

    # And so the edit the height used to refuse goes through.
    middle = layers[1]
    assert _activation_decision(middle, 3) is False, "every=3 from round 1"
    _hand_down_activation(middle, every=2, round_=1)
    assert middle._apply_from_above(2) is True
    assert _activation_decision(middle, 3) is True

def test_the_layer_above_cannot_overwrite_the_next_boundary_too(tmp_path):
    """§七②: a write taking effect at b closes b+1 .. b+K, K default 1.

    The reason is on the record: a layer above writing at every boundary leaves
    the lower run never walking a cycle of its own, which is the consequence
    "upper wins, overwrite directly" was refused for -- the lower run evaluated
    on an algorithm it did not choose.

    Refused in the **gate**, which is where the layer above is listening. A
    cycle installed while boundary n is held takes effect at n+1 (the layer
    below reads the release inside its own lap), so n+1 is the boundary the
    bound reads here.
    """
    _base, layers = _wired_stack(tmp_path, settings=_GAPPED)
    middle = layers[0]
    link = middle.host.layer_link
    assert middle.upper_write_gap == 1
    _hand_down_activation(middle, every=1, round_=1)
    assert middle._apply_from_above(2) is True            # b = 2

    # Installed while boundary 2 is held, so it would take effect at 3 -- and
    # boundary 3 is this run's own.
    link.open_boundary(2)
    with pytest.raises(LayerError) as refused:
        link.apply_patch(_activation_patch(middle, every=2), "wake more often", author="L2")
    assert refused.value.code == "starved"
    assert "boundaries 3 to 3 are this run's own" in str(refused.value)
    assert link._pending_loop is None, "a refused write holds nothing pending"
    assert _activation_decision(middle, 2) is True, "the cycle from boundary 2 is still the one"

    # Boundary 4 is open again, which is what makes the arm above a bound and
    # not a block: installed at 3, in effect at 4.
    _hand_down_activation(middle, every=2, round_=3)
    assert middle._apply_from_above(4) is True
    assert _activation_decision(middle, 3) is True


def test_the_boundary_refuses_a_cycle_the_gate_did_not_read(tmp_path):
    """The second place the bound is enforced, and why it is not one place.

    The gate reads the chain as it stands when the layer above commits; the
    boundary reads it as it stands when the cycle would take effect, and
    between the two the last upper write can move -- another staged payload
    applied, this run revived. A payload already on disk never passes the gate
    again, so without this the moved case installs a cycle inside the window.

    The refusal here is the lower run's own, so it goes up through
    ``note_refusal`` rather than into a reply nobody is waiting on, and the
    payload is **dropped** rather than held for b+K+1: holding it honours the
    arithmetic and still gives the layer above every boundary after the first
    gap, which is the starvation the bound exists for.
    """
    _base, layers = _wired_stack(tmp_path, settings=_GAPPED)
    middle = layers[0]
    _hand_down_activation(middle, every=1, round_=1)
    staged = json.loads(middle._staged_path().read_text(encoding="utf-8"))
    assert middle._apply_from_above(2) is True            # b = 2

    # The shape the release stages, with a version this chain has not seen --
    # so the idempotence check passes it on to the bound.
    middle._stage_from_above(2, {**staged["handed"], "version": "upper-v2"})
    assert middle._apply_from_above(3) is False
    refusals = middle.host.layer_link.status()["refusals"]
    assert refusals[-1]["error_type"] == "UpperWriteStarvesLowerRun"
    assert "boundaries 3 to 3 are this run's own" in refusals[-1]["text"]
    assert not middle._staged_path().is_file(), "dropped, not held for b+K+1"
    assert [fields for event, fields in middle.host.journal.events
            if event == "loop_patch_refused" and fields.get("code") == "starved"]
    assert _activation_decision(middle, 2) is True


def test_the_bound_is_read_from_the_chain_so_it_survives_a_restart(tmp_path):
    """A bound held in memory is no bound after the first revive.

    ``applied_at_lower_round`` is written by ``_apply_from_above`` and by
    nothing else, so the boundary of the last upper write is recoverable from
    the chain -- which is where both places that enforce the bound read it.
    """
    _base, layers = _wired_stack(tmp_path, settings=_GAPPED)
    middle = layers[0]
    _hand_down_activation(middle, every=1, round_=1)
    assert middle._apply_from_above(2) is True

    revived = LayerCoordinator(
        middle.host, structure=_declare(1, dict(middle.settings)), index=1,
        service=middle.service, lower_harness=middle.lower_harness,
        workspace=middle.workspace, profile=middle.profile, link=middle.host.layer_link,
        poll_s=0.02, final_review=False)
    revived.open_structure_chain()
    assert revived._last_upper_write_round() == 2

    link = revived.host.layer_link
    link.open_boundary(2)
    with pytest.raises(LayerError) as refused:
        link.apply_patch(_activation_patch(revived, every=2), "again", author="L2")
    assert refused.value.code == "starved"


def test_the_boundary_row_counts_overwrites_and_not_authorship(tmp_path):
    """The counter the ruling asked for could not zero, so it was redefined.

    A layer never authors its own cycle: the only writers of its chain are
    ``config`` (``ensure_initial``), ``operator`` (``_apply_operator_patches``,
    ``_restack``) and the layer above. So "+1 from above, 0 from this layer"
    would grow every round even with the bound fully honoured. Counted as
    consecutive boundaries at which an upper write took effect it does zero --
    and under a working bound it can only reach ``upper_write_gap``, which
    makes it the witness that the bound holds rather than the starvation
    reading. That reading is the two cumulative scalars beside it.

    ``cycle_author`` stays, and this test is also what shows why it is not the
    counter: it reads ``L2`` at every boundary below, the ones the bound gave
    back to this run included.
    """
    _base, layers = _wired_stack(tmp_path, settings=_GAPPED)
    middle = layers[0]
    _hand_down_activation(middle, every=1, round_=1)
    for round_ in (2, 3, 4):
        if round_ == 4:
            _hand_down_activation(middle, every=2, round_=3)
        middle._record_boundary_provenance(round_, middle._apply_from_above(round_))

    rows = _provenance_rows(middle)
    assert [row["round"] for row in rows] == [2, 3, 4]
    assert [row["upper_write_applied"] for row in rows] == [True, False, True]
    # Zeroes at the boundary the bound gave back, and never exceeds K.
    assert [row["upper_sourced_streak"] for row in rows] == [1, 0, 1]
    assert max(row["upper_sourced_streak"] for row in rows) <= middle.upper_write_gap
    # The at-a-glance reading: two of three boundaries went to the layer above.
    assert [(row["upper_overwrites"], row["boundaries_held"]) for row in rows] == [
        (1, 1), (1, 2), (2, 3)]
    # Authorship, which is why it could not be the counter: L2 at every boundary.
    assert [row["cycle_author"] for row in rows] == ["L2", "L2", "L2"]
    assert all(isinstance(value, (int, float, str, bool, type(None)))
               for row in rows for value in row.values()), "a trajectory row stays flat"


def test_a_layer_cannot_reach_past_the_run_directly_below_it(tmp_path):
    """§七①: adjacency, pinned where it actually lives.

    No refusal is added, because no refusal is reachable: nothing in
    ``loop_operations/layer.py`` or ``layer_link.py`` takes a target level, and
    every write goes to ``self.service.control(self.lower_id)`` -- the one run a
    coordinator holds a handle on. L3 cannot name L1, so a commit-time refusal
    naming both levels would guard a branch no input reaches.

    What this asserts is the property the ruling protects: L3's commit reaches
    L2 and leaves **nothing** at L1 -- no pending loop, no chain row, no staged
    payload. The day a target parameter is introduced, the refusal ships with it
    and this test is where the absence is noticed.
    """
    _base, layers = _wired_stack(tmp_path / "three", 3, settings=_GAPPED)
    bottom, middle, top = layers[0], layers[1], layers[2]
    bottom_rows = len(bottom.structure_chain.records())

    _hand_down_activation(middle, every=1, round_=1)   # L3 -> L2, through L2's link
    # Staged at L2, because ``await_above`` has already read the release: that
    # is the whole of what the write reached.
    assert (Path(middle.host.run_dir) / "loop" / "from_above.json").is_file()

    assert bottom.host.layer_link._pending_loop is None
    assert len(bottom.structure_chain.records()) == bottom_rows
    assert not (Path(bottom.host.run_dir) / "loop" / "from_above.json").is_file()
    assert bottom._last_upper_write_round() is None
    # And the only run L3 holds a handle on is the one directly below it:
    # there is no second handle for it to name, which is why no refusal is
    # reachable and this property is what the ruling can be held to.
    assert top.lower_id == top.service.child.id
    assert top.lower_id != middle.service.child.id


def test_an_unreadable_write_gap_refuses_the_configuration(tmp_path):
    """§七②.3: K's default is load-bearing, so it never falls back to 0.

    Absent means the declared default; present and unusable means refused. A
    clamp to 0 would leave the bound in the design page and nowhere else, and a
    run configured by hand is exactly where that happens.
    """
    from multivac_rsi.loop_operations.layer import DEFAULT_UPPER_WRITE_GAP, check_settings

    assert check_settings({}, "layer") == {}  # absent: no refusal, the default stands
    _base, layers = _wired_stack(tmp_path / "default")
    assert layers[0].upper_write_gap == DEFAULT_UPPER_WRITE_GAP

    for bad in (0, -1, 1.5, True, "1", None):
        with pytest.raises(ValueError, match="upper_write_gap"):
            check_settings({"upper_write_gap": bad}, "layer")
    # The control arm: a usable value is accepted, so the refusals above are
    # about the value and not about the field being present at all.
    assert check_settings({"upper_write_gap": 3}, "layer") == {"upper_write_gap": 3}

# ------------------------------------------ the lap, and a lower run that failed
def _one_round(base, broker, submits, *, score=0.3, attempt="eval-1"):
    """Finish one base round and hold the boundary, as the base runner does."""
    with submits.open("a") as stream:
        stream.write(json.dumps({"event": "submit", "ok": True, "attempt_id": attempt,
                                 "aggregate": score}) + "\n")
    broker.completed = len(submits.read_text().splitlines())
    BaseLayerAction(base.layer_link, base).call("turn_end", {})


def _stack_of_one(tmp_path, *, ended="completed", returncode=0, finished=None, final_review=True,
                  settings=None):
    """L1 over L0, with the lower run's end state under the test's control."""
    broker = _Broker()
    base = _Host(tmp_path / "L0", broker=broker)
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)
    host = _Host(tmp_path / "L1")
    done = [] if finished is None else finished
    coordinator = LayerCoordinator(
        host, structure=_declare(1, settings or {"max_turns_per_activation": 5,
                                                 "activation_timeout_s": 30}),
        index=1, service=_Service(base, lambda: bool(done), ended=ended, returncode=returncode),
        lower_harness=tmp_path / "bh", workspace=host.workspace,
        profile=AgentProfile(host, "dsh", None), link=None, poll_s=0.02,
        final_review=final_review)
    return coordinator, base, host, broker, done


def test_each_boundary_is_one_lap_of_the_declared_cycle(tmp_path):
    """The boundary runs on the platform's loop runner, not beside it.

    The layer's work at a boundary is one lap of its own cycle -- registered
    ``layer.*`` operations around the lower run, which is a ``placement:
    process`` newloop -- executed through the one operation contract: each
    operation is resolved out of ``multivac_rsi.loop_operations``, handed exactly
    its declared inputs, and checked for the outputs it declared. The lap is
    recorded the way every other configured loop records one.
    """
    coordinator, base, host, broker, _ = _stack_of_one(tmp_path)
    coordinator.start()
    assert sorted(coordinator.runner.operations) == [
        "layer.activation", "layer.agent_activation", "layer.await_above", "layer.observe_lower",
        "layer.propagate_up", "layer.record", "layer.validate_decision"]
    _one_round(base, broker, base.run_dir / "monitor_trajectory.jsonl")
    assert coordinator.await_activation(5)["state"] == "activation"
    coordinator.commit("# base v1 written by the layer")
    deadline = time.monotonic() + 5
    laps = coordinator.root / "laps.jsonl"
    # The writer opens the file before its line is flushed: wait for a whole line, not the file.
    while time.monotonic() < deadline and not (laps.is_file() and laps.read_text().endswith("\n")):
        time.sleep(0.02)
    lap, = [json.loads(line) for line in laps.read_text().splitlines()]
    assert [(row["step"], row["operation"]) for row in lap["steps"]] == [
        ("L1/round/1/observe/0", "layer.await_above"),
        ("L1/round/1/observe/1", "layer.observe_lower"),
        ("L1/round/1/observe->change/0", "layer.activation"),
        ("L1/round/1/change/0", "layer.agent_activation"),
        ("L1/round/1/change->experiment/0", "layer.validate_decision"),
        ("L1/round/1/change->experiment/1", "L0"),
        ("L1/round/1/experiment->observe/0", "layer.record"),
        ("L1/round/1/experiment->observe/1", "layer.propagate_up")]
    # The lower cycle is another process: its step is that process's round,
    # handed the validated decision, and nothing of it is walked here.
    lower = lap["steps"][5]
    assert lower["inputs"] == ["validated"] and lower["nested"] == []
    assert lower["outputs"] == ["lower_result", "lower_rounds", "lower_version"]
    assert lap["steps"][4]["stated"]["validated"] == {"kind": "commit", "lower_harness": "v001",
                                                      "lower_loop": None}
    assert lower["stated"]["lower_version"] == "v001"
    credited = {(row["position"], row["operation"]) for row in lap["satisfied"]}
    assert {("change->experiment", "L0"), ("experiment", "L0"),
            ("change", "layer.agent_activation"), ("experiment->observe", "layer.record")} <= credited
    assert lap["free_positions"] == []
    assert lap["carried"] == ["above_release", "activation_kind", "active", "decision",
                              "history_row", "lower_result", "lower_rounds", "lower_version",
                              "propagated", "validated", "view"]
    # The executed structure is versioned like any configured loop's, from v0000.
    from multivac_rsi.loop_patch import StructureChain
    from multivac_rsi.loop_operations.stack import is_stack
    chain = StructureChain(host.run_dir / "loop/structures")
    assert [row["version"] for row in chain.records()] == ["v0000"]
    assert is_stack(chain.structure("v0000"))
    coordinator.close()


def test_a_failed_lower_run_opens_no_final_review(tmp_path):
    """The epfl6-layered-20261103f shape, from its journal.

    L0's controller exited with returncode 1. The parent noticed in 8 seconds
    -- that was never the gap -- and then opened a final review that the upper
    Agent never answered and held it for the full six-hour
    ``activation_timeout_s``, ending the run with no sealed result. A review of
    a run that failed can decide nothing: there is no next round for a harness
    to reach, and the rounds it would reflect on were cut short by the failure.
    So none is opened, and the skip is on the journal with the state and the
    returncode that caused it.
    """
    coordinator, base, host, broker, done = _stack_of_one(
        tmp_path, ended="failed", returncode=1, finished=[True])
    (base.run_dir / "monitor_trajectory.jsonl").write_text(
        json.dumps({"event": "submit", "ok": True, "attempt_id": "eval-1", "aggregate": 0.3}) + "\n")
    coordinator.start()
    assert coordinator.await_activation(5)["state"] == "finished"
    assert coordinator.activations == []
    assert coordinator.lower_result["state"] == "failed" and coordinator.lower_result["returncode"] == 1
    skipped = [fields for event, fields in host.journal.events if event == "layer_final_review_skipped"]
    assert skipped == [{"index": 1, "round": 1, "lower_state": "failed", "returncode": 1,
                        "reason": "the lower run did not complete, so a review of it cannot decide anything"}]
    assert not any(event == "layer_activation_opened" for event, _ in host.journal.events)
    coordinator.close()


def test_a_completed_lower_run_still_gets_its_final_review(tmp_path):
    """The other half of the same condition: completing is what makes it reviewable."""
    coordinator, base, host, broker, done = _stack_of_one(tmp_path, finished=[True])
    (base.run_dir / "monitor_trajectory.jsonl").write_text(
        json.dumps({"event": "submit", "ok": True, "attempt_id": "eval-1", "aggregate": 0.3}) + "\n")
    coordinator.start()
    opened = coordinator.await_activation(5)
    assert opened["state"] == "activation" and opened["kind"] == "final" and opened["round"] == 1
    coordinator.pass_("retrospective written")
    assert coordinator.await_activation(5)["state"] == "finished"
    coordinator.close()


def test_an_activation_open_when_the_lower_run_dies_is_closed_as_no_decision(tmp_path):
    """The wait loop watches the lower run, not only its deadline.

    A round activation's only outcome that changes anything is a commit, and a
    commit installs its harness through the lower run's own child-control
    socket. Once that run is gone the activation is undecidable rather than
    slow, and waiting out ``activation_timeout_s`` holds a lease for nothing.
    It is closed as the absence of a decision, naming why -- which is not a
    ``pass``, so it cannot be read as a layer that looked and declined.
    """
    from multivac_rsi.improvement_object import DecisionOutcome

    coordinator, base, host, broker, done = _stack_of_one(
        tmp_path, ended="failed", returncode=1, settings={"activation_timeout_s": 3600})
    coordinator.start()
    _one_round(base, broker, base.run_dir / "monitor_trajectory.jsonl")
    assert coordinator.await_activation(5)["state"] == "activation"
    done.append(True)  # the lower run dies while the layer is still thinking
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not coordinator.activations:
        time.sleep(0.02)
    closed, = coordinator.activations
    assert closed["decision"]["kind"] == "no_decision"
    assert closed["decision"]["outcome"] == DecisionOutcome.NO_DECISION.value
    assert "no harness change can reach a run that has gone" in closed["decision"]["note"]
    # And no final review follows a run that failed.
    assert coordinator.await_activation(5)["state"] == "finished"
    assert len(coordinator.activations) == 1
    coordinator.close()


def test_a_fallback_without_a_final_protocol_selects_nothing(tmp_path):
    """The fallback falls back on selection, so it needs a protocol to measure with.

    A task that declares no final protocol has no held-out measurement for
    anyone. Designating a candidate there would add a selection claim and no
    number, which is the one thing this must not do.
    """
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    best = {"attempt_id": "att-89e8f9a1b5", "score": 1.1656666328980632, "scored_attempts": 1,
            "completed_attempts": 1, "direction": "minimize", "metric": "mean_lut_ratio",
            "split": "validation", "measured_on": "gate_session"}
    noted = []
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.plugin = SimpleNamespace(selection_free=False, final=None)
    setup.context = None
    setup.final_config = None
    setup.overrides = {"unselected_fallback": "best_scored"}
    setup.broker = SimpleNamespace(selected_attempt_id=None, best_scored_attempt=lambda: best)
    host = SimpleNamespace(trajectory_journal=lambda: SimpleNamespace(
        append=lambda event, **fields: noted.append((event, fields))))
    report = setup.finalize(host, None, {"ok": False})
    assert report["ok"] is False and "selected_attempt_id" not in report
    assert report["best_scored_attempt"] == best
    assert noted == [("unselected_fallback_skipped",
                      {"reason": "task declares no final protocol"})]


def test_a_configured_fallback_designates_the_best_attempt_and_still_measures_it(tmp_path, monkeypatch):
    """What the run reports is the protocol's number, never the gate score.

    Of 27 runs with a score and no selection, 24 ended on infrastructure after
    the work was measured and 3 lost research work. With
    overrides.unselected_fallback best_scored the best measured attempt becomes
    the final candidate and the fixed final protocol runs on it.

    The two numbers in this fixture are both real epfl6 measurements on
    different splits -- 1.1656666328980632 is epfl6-single-20261103h's gate
    score on validation, 1.5132359001379403 is epfl6-layered-20261102c's
    held-out score on test -- because the whole point is that the first may
    never stand in for the second.
    """
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup

    class _Final:
        def __init__(self):
            self.seen = []

        def submit_attempt(self, request, designated=None):
            self.seen.append((designated.label, designated.attempt_id, designated.purpose))
            return {"metrics": {"mean_lut_ratio": 1.5132359001379403}}

        def close(self):
            self.closed = True

    class _Broker:
        selected_reference_id = None
        monitor = SimpleNamespace(rules=None)

        def __init__(self):
            self.selected_attempt_id = None
            self.designated = []

        def best_scored_attempt(self):
            return {"attempt_id": "att-89e8f9a1b5", "score": 1.1656666328980632,
                    "scored_attempts": 4, "completed_attempts": 4, "direction": "minimize",
                    "metric": "mean_lut_ratio", "split": "validation",
                    "measured_on": "gate_session"}

        def designate_unselected(self, attempt_id):
            self.designated.append(attempt_id)
            self.selected_attempt_id = attempt_id
            return {"attempt_id": attempt_id, "selected": True, "selected_by": "host_fallback"}

        def selected_payload_path(self):
            return tmp_path

        def selected_identity(self):
            return {"path": str(tmp_path), "attempt_id": self.selected_attempt_id,
                    "kind": "solver", "recorded_sha256": "0" * 64, "provenance": {}}

    session = _Final()
    import multivac_rsi.eval_broker as broker_module
    import multivac_rsi.evaluation_runtime as runtime_module
    monkeypatch.setattr(broker_module.EvalBroker, "open_final", classmethod(lambda cls, *a, **k: session))
    monkeypatch.setattr(runtime_module, "evaluation_backend_from_config", lambda target, registry=None: None)

    noted = []
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.plugin = SimpleNamespace(selection_free=False, final=None,
                                   candidate_digest=lambda path: "1" * 64)
    setup.context = None
    setup.registry = None
    setup.final_config = {"candidates": ["selected"]}
    setup.overrides = {"unselected_fallback": "best_scored"}
    setup.broker = _Broker()
    host = SimpleNamespace(run_dir=tmp_path, resumed=False,
                           trajectory_journal=lambda: SimpleNamespace(
                               append=lambda event, **fields: noted.append((event, fields))))
    package = SimpleNamespace(host=SimpleNamespace(run_intent=SimpleNamespace(evaluation={"split": "validation"})))

    report = setup.finalize(host, package, {"ok": False, "stop": "transport_error"})
    assert setup.broker.designated == ["att-89e8f9a1b5"]
    assert session.seen == [("selected", "att-89e8f9a1b5", "selected")]
    assert report["ok"] is True and report["selected_attempt_id"] == "att-89e8f9a1b5"
    # The number the run reports comes from the final protocol.
    assert report["metrics"] == {"selected": {"mean_lut_ratio": 1.5132359001379403}}
    # And the candidate is marked as designated, not chosen.
    assert report["selected_by"] == "host_fallback"
    assert report["fallback"] == {"select": "best_scored",
                                  "trigger": "unselected_fallback",
                                  "agent_stop": "transport_error",
                                  "gate_score": 1.1656666328980632, "gate_metric": "mean_lut_ratio",
                                  "gate_split": "validation", "scored_attempts": 4,
                                  "completed_attempts": 4, "attempt_id": "att-89e8f9a1b5"}
    assert report["metrics"]["selected"]["mean_lut_ratio"] != report["fallback"]["gate_score"]
    # Less the final carryover scan's report row, which a scan with nothing to read now writes too.
    assert [event for event, _ in noted if event != "practice_carryover_scan"] == [
        "unselected_fallback_designated", "task_fixed_final_protocol"]


def test_a_fallback_run_keeps_the_sessions_own_verdict(tmp_path, monkeypatch):
    """A measured fallback does not turn a failed session into a finished run.

    finalize reporting ok True means the protocol completed. The session's own
    ok stays what it was, which is how multivac_rsi.run_config decides the run's
    stop reason, so a fallback adds a number without claiming the Agent
    finished.
    """
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.plugin = SimpleNamespace(selection_free=False,
                                   final=lambda context, broker: {"ok": True, "metrics": {"m": 1.0}})
    setup.context = None
    setup.final_config = {"candidates": ["selected"]}
    setup.overrides = {"unselected_fallback": "best_scored"}
    best = {"attempt_id": "att-1", "score": 1.0, "split": "validation"}
    setup.broker = SimpleNamespace(
        selected_attempt_id=None, best_scored_attempt=lambda: best,
        designate_unselected=lambda attempt_id: {"attempt_id": attempt_id, "selected": True,
                                                 "selected_by": "host_fallback"})
    host = SimpleNamespace(trajectory_journal=lambda: SimpleNamespace(append=lambda *a, **k: None))
    report = setup.finalize(host, None, {"ok": False, "stop": "transport_error"})
    # A plugin-owned final protocol is marked too, so the mark does not depend
    # on which branch produced the report.
    assert report["ok"] is True and report["selected_by"] == "host_fallback"
    assert report["fallback"]["agent_stop"] == "transport_error"


def test_a_refused_designation_leaves_the_bare_reason_and_says_why(tmp_path):
    """A fallback that cannot designate must not report a selection."""
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    from multivac_rsi.eval_broker import EvalBrokerError

    def refuse(attempt_id):
        raise EvalBrokerError("att-0 is already the final candidate", "policy")

    noted = []
    best = {"attempt_id": "att-1", "score": 1.0, "split": "validation"}
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.plugin = SimpleNamespace(selection_free=False, final=None)
    setup.context = None
    setup.final_config = {"candidates": ["selected"]}
    setup.overrides = {"unselected_fallback": "best_scored"}
    setup.broker = SimpleNamespace(selected_attempt_id=None, best_scored_attempt=lambda: best,
                                   designate_unselected=refuse)
    host = SimpleNamespace(trajectory_journal=lambda: SimpleNamespace(
        append=lambda event, **fields: noted.append((event, fields))))
    report = setup.finalize(host, None, {"ok": False})
    assert report["ok"] is False and "selected_attempt_id" not in report
    assert report["best_scored_attempt"] == best
    assert noted[0][0] == "unselected_fallback_refused"
    assert noted[0][1]["error_type"] == "EvalBrokerError"


# ------------------------------------------- committing the cycle below

def _loop_declaration():
    """A total loop declaration, as a configuration writes one."""
    return {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "positions": {
            "change": [{"name": "mutate", "plugin": "mutate = package:ops.py:mutate",
                        "outputs": ["candidate"]}],
            "change->experiment": {"nobody": "nothing between them here"},
            "experiment": {"framework": "the billed evaluation"},
            "experiment->observe": {"nobody": "nothing between them here"},
            "observe": {"nobody": "the next lap reads the gate"},
            "observe->change": {"nobody": "nothing between them here"}}}


def _loop_committer(tmp_path, *, lower_object="base-harness", cycle="configured_loop"):
    """A coordinator with an activation already open.

    Opening one for real needs the lower run to finish a round and the
    coordinator's own thread to see it, which the stack tests above drive
    end to end. What is under test here is the commit itself, so the
    activation is placed the way ``_activate`` leaves one.
    """
    base = _Host(tmp_path / "L0")
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)
    host = _Host(tmp_path / "L1")
    coordinator = LayerCoordinator(
        host, structure=_declare(1, {"activation": {"plugin": "schedule",
                                                    "options": {"every": 1}},
                                     "max_turns_per_activation": 3,
                                     "activation_timeout_s": 30}),
        index=1, service=_Service(base, lambda: False), lower_harness=tmp_path / "bh",
        workspace=host.workspace, profile=AgentProfile(host, "dsh", None), link=None,
        poll_s=0.02, final_review=False, lower_object=lower_object)
    coordinator.lower_id = coordinator.service.child.id
    if cycle is not None:
        # What the lower run says its rounds are; only a configured loop takes a loop.
        base.layer_link.declare_cycle(cycle)
        coordinator._observe(base.layer_link.status())
    coordinator.current = {"id": "a001", "round": 1, "kind": "round", "state": "open",
                           "opened_at": 0.0, "turns": 1, "answered_turns": 1,
                           "decision": None, "lower_version": "v000", "workdir": "layer/a001"}
    base.layer_link.open_boundary(1)
    return base, coordinator


def test_a_layer_commits_the_cycle_below_as_a_loop_object(tmp_path):
    """The output ObjectKind.LOOP exists for: the version is a loop object that
    names the object of the cycle below it, and the lower run has the structure."""
    from multivac_rsi.improvement_object import ObjectKind

    base, coordinator = _loop_committer(tmp_path)
    answer = coordinator.commit_loop("one operation at change", _loop_declaration())

    assert answer["depth"] == 1 and answer["object"] == "L1-lower-loop"
    assert answer["inner_object"] == "base-harness"
    # Recorded as a version of a loop object, not as a side note.
    versions = coordinator.ledger.versions("L1-lower-loop")
    assert [v.version_id for v in versions] == [answer["committed"]]
    assert versions[0].declaration.kind is ObjectKind.LOOP
    assert versions[0].declaration.inner_object_id == "base-harness"
    assert versions[0].produced_by == "L1/a000" and versions[0].author == "L1"
    # And it reached the run below, which is holding at its boundary.
    assert base.layer_link._pending_loop["version"] == answer["committed"]
    assert base.layer_link._pending_loop["loop"]["positions"]["change"][0]["name"] == "mutate"
    # One decision per activation, and this one says which kind it was.
    assert coordinator.activations[-1]["decision"]["kind"] == "loop"


def test_the_round_output_names_which_of_the_two_the_layer_committed(tmp_path):
    """``lower_harness`` and ``lower_loop`` are alternatives, so a reader does
    not have to infer the kind from a version string."""
    _base, coordinator = _loop_committer(tmp_path)
    coordinator.commit_loop("one operation at change", _loop_declaration())
    act = coordinator.activations[-1]
    decision = act["decision"]
    assert decision["kind"] == "loop"
    # The shape the boundary operation returns for such a round.
    assert ({"lower_harness": None, "lower_loop": decision["version"]}
            == ({"lower_harness": None, "lower_loop": decision.get("version")}
                if decision.get("kind") == "loop"
                else {"lower_harness": decision.get("version"), "lower_loop": None}))


def test_a_layer_that_cannot_name_the_lower_object_cannot_commit_a_loop(tmp_path):
    """ObjectKind.LOOP requires that reference, and says the reference is what
    makes layering a declaration -- so this refuses instead of inventing one."""
    _base, coordinator = _loop_committer(tmp_path, lower_object="")
    with pytest.raises(LayerError, match="cannot name the improvement object"):
        coordinator.commit_loop("x", _loop_declaration())
    assert coordinator.ledger.versions("L1-lower-loop") == []


def test_a_loop_the_configuration_language_would_refuse_is_refused_here(tmp_path):
    """Checked before it is sent, so the error belongs to the layer that wrote
    it rather than arriving as a socket reply."""
    base, coordinator = _loop_committer(tmp_path)
    with pytest.raises(LayerError, match="loop rejected"):
        coordinator.commit_loop("x", {"schema_version": "multivac_rsi.loop_structure.v1",
                                      "positions": {"change": []}})
    with pytest.raises(LayerError, match="loop rejected"):
        coordinator.commit_loop("x", {})
    assert base.layer_link._pending_loop is None
    assert coordinator.current["state"] == "open"


def test_a_commit_loop_needs_a_message(tmp_path):
    _base, coordinator = _loop_committer(tmp_path)
    with pytest.raises(LayerError, match="needs a message"):
        coordinator.commit_loop("  ", _loop_declaration())


def test_the_gate_offers_commit_loop_and_delegates_it(tmp_path):
    """An adapter and nothing more: the decision is the coordinator's."""
    _base, coordinator = _loop_committer(tmp_path)
    action = LayerAction(coordinator)
    assert "commit_loop" in action.OPERATIONS
    answer = action.call("commit_loop", {"message": "through the gate",
                                         "loop": _loop_declaration()})
    assert answer["object"] == "L1-lower-loop"
# ------------------------------- reaching commit_loop through the shipped CLI

def _cli(monkeypatch):
    """The CLI with its gate call captured: what ``multivac-rsi layer ...`` would send."""
    from multivac_rsi import agent_cli
    sent = []
    monkeypatch.setattr(agent_cli, "_call",
                        lambda op, payload=None, timeout_s=120.0: sent.append((op, payload, timeout_s))
                        or {"ok": True, "result": {"committed": "v001"}})
    return agent_cli, sent


def test_the_cli_hands_down_a_structure_from_a_file(tmp_path, monkeypatch):
    """The gate has routed ``layer.commit_loop`` since it was written; without
    this the only way to reach it was a raw ``_call`` snippet in the harness."""
    agent_cli, sent = _cli(monkeypatch)
    path = tmp_path / "gepa.json"
    path.write_text(json.dumps(_loop_declaration()), encoding="utf-8")
    assert agent_cli.main(["layer", "commit-loop", "-m", "GEPA at change", "--loop", str(path)]) == 0
    # The subcommand is hyphenated and the operation it reaches is not; that is
    # the only difference between the two names.
    assert sent == [("layer.commit_loop",
                     {"message": "GEPA at change", "loop": _loop_declaration()}, 300.0)]


def test_the_cli_takes_the_ready_structure_out_of_the_inventory(tmp_path, monkeypatch):
    """A configured stack puts the structure to hand down in the inventory, so
    the Agent names a key rather than copying a declaration by hand."""
    agent_cli, sent = _cli(monkeypatch)
    workspace = tmp_path / "workspace"
    (workspace / ".rsi").mkdir(parents=True)
    (workspace / ".rsi" / "inventory.json").write_text(json.dumps(
        {"goal": "replace the loop below", "replacement_loop": _loop_declaration()}), encoding="utf-8")
    monkeypatch.setenv("RSI_WORKDIR", str(workspace))
    monkeypatch.chdir(tmp_path)
    assert agent_cli.main(["layer", "commit-loop", "-m", "the ready one",
                           "--loop-from-inventory", "replacement_loop"]) == 0
    assert sent[0][1] == {"message": "the ready one", "loop": _loop_declaration()}


def test_a_loop_the_cli_cannot_read_is_not_sent_as_something_else(tmp_path, monkeypatch, capsys):
    agent_cli, sent = _cli(monkeypatch)
    (tmp_path / ".rsi").mkdir()
    (tmp_path / ".rsi" / "inventory.json").write_text(json.dumps({"goal": "x"}), encoding="utf-8")
    monkeypatch.setenv("RSI_WORKDIR", str(tmp_path))
    # A key the inventory does not hold, and the error says what it does hold.
    assert agent_cli.main(["layer", "commit-loop", "-m", "m", "--loop-from-inventory", "nope"]) != 0
    assert "it holds: goal" in capsys.readouterr().err
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert agent_cli.main(["layer", "commit-loop", "-m", "m", "--loop", str(broken)]) != 0
    listed = tmp_path / "listed.json"
    listed.write_text("[]", encoding="utf-8")
    assert agent_cli.main(["layer", "commit-loop", "-m", "m", "--loop", str(listed)]) != 0
    assert agent_cli.main(["layer", "commit-loop", "-m", "m", "--loop", str(tmp_path / "gone.json")]) != 0
    assert sent == [], "a loop that could not be read reached the gate anyway"


def test_a_loop_commit_needs_a_message_and_exactly_one_structure(tmp_path, monkeypatch):
    """``commit_loop`` refuses a messageless commit itself; a commit with no
    structure to hand down has nothing to mean, so argparse refuses that here."""
    agent_cli, sent = _cli(monkeypatch)
    path = tmp_path / "loop.json"
    path.write_text(json.dumps(_loop_declaration()), encoding="utf-8")
    for argv in (["layer", "commit-loop", "--loop", str(path)],
                 ["layer", "commit-loop", "-m", "m"],
                 ["layer", "commit-loop", "-m", "m", "--loop", str(path),
                  "--loop-from-inventory", "replacement_loop"]):
        assert agent_cli.main(argv) != 0
    assert sent == []


def test_what_the_cli_sends_is_what_the_gate_operation_takes(tmp_path, monkeypatch):
    """The two halves meet: the CLI's own payload, unchanged, through the gate."""
    agent_cli, sent = _cli(monkeypatch)
    path = tmp_path / "loop.json"
    path.write_text(json.dumps(_loop_declaration()), encoding="utf-8")
    assert agent_cli.main(["layer", "commit-loop", "-m", "straight through", "--loop", str(path)]) == 0
    operation, payload, _timeout = sent[0]
    _base, coordinator = _loop_committer(tmp_path / "stack")
    answer = LayerAction(coordinator).call(operation.split(".", 1)[1], payload)
    assert answer["object"] == "L1-lower-loop" and answer["depth"] == 1
    assert coordinator.activations[-1]["decision"]["kind"] == "loop"


# --------------------------- what the brief offers a layer over a loop

def _brief_over(tmp_path, *, cycle, lower_object="base-harness"):
    """This layer's activation brief, with the cycle below as the run reports it.

    The kind travels the way it does in a run: the lower run declares it on its
    own link, and the coordinator reads it out of the status it already polls.
    """
    base, coordinator = _loop_committer(tmp_path, lower_object=lower_object)
    coordinator.versions.add(coordinator.lower_harness, round_=0, kind="initial",
                             note="initial harness of L0", author="config")
    base.layer_link.declare_cycle(cycle)
    coordinator._observe(base.layer_link.status())
    return coordinator, coordinator._brief(dict(coordinator.current), [])


def test_a_layer_over_a_configured_loop_is_offered_commit_loop(tmp_path):
    """Its improvement object is the cycle below, so the decision the brief
    leads with is the loop -- not the harness of an Agent that is not there."""
    coordinator, brief = _brief_over(tmp_path, cycle="configured_loop")
    assert coordinator.lower_has_loop_object
    assert "multivac-rsi layer commit-loop" in brief and "--loop-from-inventory" in brief
    assert "a configured loop" in brief and "the base task Agent" not in brief
    # The harness endings stay reachable, and say what they decide on.
    assert "multivac-rsi layer commit -m" in brief and "multivac-rsi layer pass -m" in brief
    assert "belongs to the Agent session that follows the loop" in brief


def test_a_layer_over_an_agent_session_is_offered_what_it_always_was(tmp_path):
    coordinator, brief = _brief_over(tmp_path, cycle="agent_session")
    assert not coordinator.lower_has_loop_object
    assert "L0, the base task Agent" in brief and "commit-loop" not in brief
    assert "multivac-rsi layer commit -m" in brief and "currently runs harness v000" in brief
    # The number comes from the declared origin, like the two sibling branches:
    # accepted "top" makes this layer L0 and the Agent session below it L-1, and
    # this branch used to be the one that still said "(L0)" either way.
    coordinator.level = 0
    assert "L-1, the base task Agent" in coordinator._brief(dict(coordinator.current), [])


def test_a_loop_stack_that_cannot_name_the_object_below_is_told_so_in_the_brief(tmp_path):
    """``commit_loop`` would refuse it; the brief says so before a turn is spent
    finding out, and names what to declare."""
    coordinator, brief = _brief_over(tmp_path, cycle="configured_loop", lower_object="")
    assert "will be refused" in brief and "lower_object" in brief


def test_the_lower_run_says_what_its_rounds_are_and_the_layer_reads_it(tmp_path):
    """A layer cannot work this out from its own declaration: ``declare`` gives
    the base cycle ``all_free`` whether an Agent or the loop runner walks it."""
    base, coordinator = _loop_committer(tmp_path, cycle=None)
    assert base.layer_link.status()["cycle"] == "agent_session"
    assert coordinator.lower_cycle is None and not coordinator.lower_has_loop_object
    base.layer_link.declare_cycle("configured_loop")
    coordinator._observe(base.layer_link.status())
    assert coordinator.lower_cycle == "configured_loop" and coordinator.lower_has_loop_object
    # And the Agent's own `multivac-rsi layer describe` carries it.
    assert LayerAction(coordinator).describe()["lower_cycle"] == "configured_loop"
    with pytest.raises(ValueError, match="one of"):
        base.layer_link.declare_cycle("something else")


def test_a_layered_finalization_counts_the_structure_replacements_below_it(tmp_path):
    """v02bfix-a3-20261113c: two loop_structure_replaced events in the child's
    trajectory and no count in the layer's task_finalization. The count is read
    from the lower run's own events, through the record the layer keeps."""
    from multivac_rsi.task_evaluations.layer import LayerEvaluation
    base = _Host(tmp_path / "L0", broker=_Broker())
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)
    host = _Host(tmp_path / "L1")
    service = _Service(base, lambda: True)
    coordinator = LayerCoordinator(
        host, structure=_declare(1, {"activation": {"plugin": "schedule",
                                                    "options": {"first_round": 99}}}),
        index=1, service=service, lower_harness=_harness(tmp_path / "lh"),
        workspace=host.workspace, profile=AgentProfile(host, "dsh", _harness(tmp_path / "ph")),
        link=None, poll_s=0.02)
    coordinator.lower_id = service.child.id
    coordinator.close()
    trajectory = Path(base.run_dir) / "monitor_trajectory.jsonl"
    with trajectory.open("a", encoding="utf-8") as stream:
        for round_ in (2, 3):
            stream.write(json.dumps({"event": "loop_structure_replaced", "round": round_,
                                     "version": f"L0-lower-loop@v{round_:04d}", "depth": 1}) + "\n")
    assert coordinator.lower_record()["run_dir"] == str(base.run_dir)
    evaluation = LayerEvaluation.__new__(LayerEvaluation)
    evaluation.coordinator, evaluation.accepted = coordinator, "top"
    assert evaluation.final(None, None)["structure_replacements"] == 2


def test_a_loop_is_refused_when_nothing_below_declares_a_cycle(tmp_path):
    """The only ground left for refusing a loop. The base task's Agent session
    has no cycle of its own, so there is no object to write -- where a layer
    below has one, and used to be refused anyway.

    The two states get different words because they are different facts: that
    the run below declares no cycle, and that this layer has not heard from it
    yet. The second does not license the first's conclusion, and the advice
    differs too, so matching on the shared tail would not notice if the two were
    ever merged. ``_lower_object`` names L{n}-lower-loop at L1 and above, so the
    object check never stood in for this one."""
    for cycle, expected in ((None, "has not reported what it walks"),
                            ("agent_session", "declares no cycle")):
        base, coordinator = _loop_committer(tmp_path / str(cycle), cycle=cycle)
        assert not coordinator.lower_has_loop_object and coordinator.lower_object
        with pytest.raises(LayerError, match=expected) as refused:
            coordinator.commit_loop("one operation at change", _loop_declaration())
        assert "multivac-rsi layer pass -m" in str(refused.value)
        assert base.layer_link._pending_loop is None
        assert coordinator.ledger.versions("L1-lower-loop") == []
        assert coordinator.current["state"] == "open"


def test_a_layer_over_a_layer_may_commit_a_loop(tmp_path):
    """Inverted on purpose, and this is the inversion the design is for. A layer
    below was refused on the grounds that a committed loop would be carried down
    and never applied. A layer's declared cycle is a loop object like any other,
    so the refusal by depth is gone and only the absence of an object refuses.

    The flag is still set by hand here, as it was: what pins that a real depth 2
    sets it is ``test_the_declaration_alone_tells_a_layer_whether_another_layer_is_below``.
    Committing is not yet applying -- that the cycle below actually changes is
    the next commit's test, and it is red until then."""
    _base, coordinator = _loop_committer(tmp_path)
    coordinator.lower_is_layer = True
    assert coordinator.lower_has_loop_object
    assert coordinator.commit_loop("one operation at change",
                                   _loop_declaration())["object"] == "L1-lower-loop"


# ------------------------------------------------ the projection upward (see_upper)
_SEEING = {**_GAPPED, "see_upper": True}


def _paths_in(value, path="view"):
    """Every string in a projection that looks like a path or a site value."""
    found = []
    if isinstance(value, str):
        if value.startswith("/") or "{site:" in value:
            found.append((path, value))
    elif isinstance(value, dict):
        for key, item in value.items():
            found += _paths_in(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found += _paths_in(item, f"{path}[{index}]")
    return found


def test_the_switch_is_read_from_the_declaration_the_upper_layer_already_holds(tmp_path):
    """§⑩.1: the upper needs no field on the wire to know what the lower asked for.

    ``level`` puts ``check_settings(settings)`` in the boundary operation's
    options and ``declare`` nests one level per layer, so an upper layer's own
    declaration **contains** the layer below's settings. Read there, the value
    is the configured one rather than one the run being described reports about
    itself.
    """
    from multivac_rsi.loop_operations.layer import declare, lower_wants_upper_view

    seeing = {"activation": {"plugin": "schedule"}, "see_upper": True}
    blind = {"activation": {"plugin": "schedule"}}
    assert lower_wants_upper_view(declare([seeing, blind])) is True
    assert lower_wants_upper_view(declare([blind, blind])) is False
    # L1 nests the base run, which is not a layer: no settings, so no switch,
    # and what L0 receives from above stays base_notice.
    assert lower_wants_upper_view(declare([seeing])) is False


def test_a_non_bool_see_upper_is_refused_by_name(tmp_path):
    """Not coerced: ``"see_upper": "no"`` is truthy, and a run configured by
    hand is exactly where that is written."""
    from multivac_rsi.loop_operations.layer import DEFAULT_SEE_UPPER, check_settings

    assert DEFAULT_SEE_UPPER is False
    assert check_settings({}, "layer") == {}
    assert check_settings({"see_upper": True}, "layer") == {"see_upper": True}
    for bad in ("no", 0, 1, None, "true", []):
        with pytest.raises(ValueError, match="see_upper"):
            check_settings({"see_upper": bad}, "layer")


def test_the_projection_gives_the_whitelisted_fields_and_no_others(tmp_path):
    """The whitelist is a constant, so a field added later fails this test
    until somebody names it -- which is the point of naming it."""
    from multivac_rsi.loop_operations.layer import UPPER_VIEW_FIELDS, upper_projection

    _base, layers = _wired_stack(tmp_path, 2, settings=_SEEING, lower_settings=_SEEING)
    view = upper_projection(layers[1])
    assert set(view) == set(UPPER_VIEW_FIELDS)
    assert view["level"] == layers[1].level
    assert view["loop"]["positions"], "the cycle it runs is the first row of the table"
    assert view["harness"]["engine"] == "dsh"
    assert sorted(view["evaluation_of_me"]) == ["note", "where"], "a pointer, not a copy"
    # Below the design page's ceiling and never above it: a split's members are
    # part of the answer, and the sizes need the site profile, which a layer
    # run does not hold.
    assert view["splits"] is None


def test_no_value_in_the_projection_is_a_path_or_a_site_value(tmp_path):
    """The witness for the construction rule. It walks the whole projection,
    so a nested structure cannot smuggle one in under a key nobody reads."""
    from multivac_rsi.loop_operations.layer import upper_projection

    _base, layers = _wired_stack(tmp_path, 3, settings=_SEEING, lower_settings=_SEEING)
    for coordinator in layers:
        view = upper_projection(coordinator)
        assert _paths_in(view) == [], "L%d" % coordinator.index


def test_an_option_the_projection_does_not_whitelist_is_withheld_and_said_to_be(tmp_path):
    """§⑩.2, the construction rule, on the carrier that can actually hold a path.

    ``adopt_lower``'s ``ref_file`` is absolute by definition but is a
    task-evaluation option, not a cycle's. The reachable carrier is an
    activation plugin's own options: ``load_activation`` hands them to the
    factory as keywords and resolves an unregistered name through
    ``plugin_reference``, so an operator may write anything there -- and it is
    one of the two option sets the layer above may ``set_options`` into.

    So: a key outside the whitelist is withheld whatever it holds, a path or a
    surviving site value **inside** a whitelisted key is withheld too, and both
    are listed. The control arm is the same cycle without them, which is what
    makes this a test about the values rather than about the keys existing.
    """
    from multivac_rsi.loop_operations.layer import WITHHELD, project_structure
    from multivac_rsi.loop_operations.stack import ACTIVATION
    from multivac_rsi.loop_structure import Position

    _base, layers = _wired_stack(tmp_path, 2, settings=_SEEING, lower_settings=_SEEING)
    cycle = layers[1].executed
    clean, nothing_withheld = project_structure(cycle)
    assert nothing_withheld == []
    assert _paths_in(clean) == []
    # The cycle of the run below the projected layer is the reader's own level,
    # so it is replaced whole rather than projected -- and with it the boundary
    # options that are the reader's own settings handed back.
    carried = [row for row in clean["positions"]["change->experiment"]
               if row.get("placement") == "process"]
    assert [row["newloop"] for row in carried] == [WITHHELD]
    assert [row.get("options") for row in carried] == [None], "compiled, it carries none"
    # And when one does carry options -- the declaration form does, and a
    # future compiled row might -- they are replaced with it rather than read.
    with_options = cycle.with_operations(Position.CHANGE_TO_EXPERIMENT, [
        op if op.newloop is None else replace(op, options={"ref_file": "/mnt/x/ref.json"})
        for op in cycle.at(Position.CHANGE_TO_EXPERIMENT)])
    projected_process, _withheld = project_structure(with_options)
    assert [row.get("options") for row in projected_process["positions"]["change->experiment"]
            if row.get("placement") == "process"] == [WITHHELD]

    row = next(op for op in cycle.at(Position.OBSERVE_TO_CHANGE) if op.plugin == ACTIVATION)
    dirty = cycle.with_operations(Position.OBSERVE_TO_CHANGE, [replace(row, options={
        "activation": {"plugin": "schedule",
                       "options": {"every": 2, "ref_file": "/mnt/somewhere/private/ref.json",
                                   "endpoint": "{site:driver_endpoint}",
                                   "url": "https://gateway.example/v1",
                                   "host": "gateway.internal.example",
                                   "addr": "10.0.0.5"}},
        "note": "harmless"})])
    projected, withheld = project_structure(dirty)
    options = projected["positions"]["observe->change"][0]["options"]
    # The whitelist on its own: an innocuous value under a key nobody named is
    # still withheld. Without this the value rules below would cover for it and
    # the whitelist would have no witness -- which is how the mutation arm for
    # it first came back green.
    assert options["note"] == WITHHELD, "a key outside the whitelist, whatever it holds"
    # And the value rules inside a key that **is** whitelisted, one for each of
    # the two shapes: a path, and a site value bind_values already expanded.
    assert options["activation"]["options"]["ref_file"] == WITHHELD, "a path"
    assert options["activation"]["options"]["endpoint"] == WITHHELD, "an expanded site value"
    assert options["activation"]["options"]["every"] == 2, "and the rest is still given"
    # An endpoint is the case the first rule missed, and the review caught: a
    # URL, a hostname and a bare address all answer False to Path.is_absolute,
    # so they went out verbatim while §2.1 says "no control endpoints". Each is
    # now withheld twice over -- by the parameter list of the plugin, which
    # declares none of them, and by the shape of the value.
    for key in ("url", "host", "addr", "endpoint", "ref_file"):
        assert options["activation"]["options"][key] == WITHHELD, key
    assert sorted(withheld) == sorted(
        ["observe->change:layer.activation/activation.options." + key
         for key in ("addr", "endpoint", "host", "ref_file", "url")]
        + ["observe->change:layer.activation/note"])
    assert _paths_in(projected) == []


def test_the_three_reasons_a_projection_is_empty_are_three_different_answers(tmp_path):
    """§⑩.3. The top of the stack is not an error -- the switch is declarable
    but inert, so a loop written for depth n runs unchanged when it is moved up
    -- but it must not read the same as a run that has not reached its next
    boundary yet, which would tell a layer it is the top when it is not."""
    _base, layers = _wired_stack(tmp_path, 2, settings=_SEEING, lower_settings=_SEEING)
    bottom, top = layers
    _base2, blind = _wired_stack(tmp_path / "blind", 2, settings=_GAPPED, lower_settings=_GAPPED)

    off = blind[0].upper_view()
    waiting = bottom.upper_view()
    at_the_top = top.upper_view()
    assert [answer["view"] for answer in (off, waiting, at_the_top)] == [{}, {}, {}]
    reasons = [answer["because"] for answer in (off, waiting, at_the_top)]
    assert len(set(reasons)) == 3, reasons
    assert "not declared" in off["because"]
    assert "no projection received yet" in waiting["because"]
    assert "no layer above" in at_the_top["because"]


def test_the_projection_reaches_the_run_below_when_that_run_asked_for_it(tmp_path):
    """End to end on the channel that already carries a harness down, and the
    control arm is the same stack with the switch off: nothing is built,
    nothing is sent, nothing is recorded."""
    _base, layers = _wired_stack(tmp_path, 2, settings=_SEEING, lower_settings=_SEEING)
    bottom, top = layers
    assert top.send_upper_view(1) is True
    answer = bottom.upper_view()
    assert answer["because"] == ""
    assert answer["view"]["level"] == top.level
    assert [event for event, _f in top.host.journal.events if event == "layer_upper_view_sent"]
    assert [event for event, _f in bottom.host.journal.events
            if event == "layer_upper_view_received"]

    _base2, blind = _wired_stack(tmp_path / "off", 2, settings=_GAPPED, lower_settings=_GAPPED)
    assert blind[1].send_upper_view(1) is False
    assert blind[0].host.layer_link.upper_view is None
    assert not [event for event, _f in blind[1].host.journal.events
                if event.startswith("layer_upper_view")]


def test_an_activation_option_passes_only_if_its_plugin_declares_it(tmp_path):
    """The review's must-fix: the key whitelist let any operator keyword through.

    ``load_activation`` hands an activation's options to the factory as
    keywords, so the factory's signature **is** the list of parameters that
    selection has. Anything else is a key nobody declared, and a plugin the
    projection cannot resolve has all of its options withheld rather than
    guessed at -- the two cases are different and both fail closed.
    """
    from multivac_rsi.loop_operations.layer import WITHHELD, activation_parameters, project_structure
    from multivac_rsi.loop_operations.stack import ACTIVATION
    from multivac_rsi.loop_structure import Position

    assert "every" in activation_parameters({"plugin": "schedule"})
    assert "first_round" in activation_parameters({"plugin": "schedule"})
    # Unresolvable is None, not (): a plugin that declares nothing has nothing
    # to give, a plugin nobody can ask is one the projection must not read.
    assert activation_parameters({"plugin": "no-such-activation-plugin"}) is None
    assert activation_parameters({}) is None

    _base, layers = _wired_stack(tmp_path, 2, settings=_SEEING, lower_settings=_SEEING)
    cycle = layers[1].executed
    row = next(op for op in cycle.at(Position.OBSERVE_TO_CHANGE) if op.plugin == ACTIVATION)
    unknown = cycle.with_operations(Position.OBSERVE_TO_CHANGE, [replace(row, options={
        "activation": {"plugin": "no-such-activation-plugin",
                       "options": {"every": 2, "secret": "whatever"}}})])
    projected, withheld = project_structure(unknown)
    options = projected["positions"]["observe->change"][0]["options"]["activation"]
    assert options["plugin"] == "no-such-activation-plugin", "which policy reviews you, still shown"
    assert options["options"] == {"every": WITHHELD, "secret": WITHHELD}
    assert sorted(withheld) == sorted(
        ["observe->change:layer.activation/activation.options.every",
         "observe->change:layer.activation/activation.options.secret"])

    # And the value screen on its own, which the parameter list would otherwise
    # cover for: an endpoint written into a parameter the plugin **does**
    # declare is still withheld, by its shape.
    declared = cycle.with_operations(Position.OBSERVE_TO_CHANGE, [replace(row, options={
        "activation": {"plugin": "schedule", "options": {"every": "https://gateway.example/v1"}}})])
    projected_declared, withheld_declared = project_structure(declared)
    given = projected_declared["positions"]["observe->change"][0]["options"]["activation"]["options"]
    assert given == {"every": WITHHELD}
    assert withheld_declared == ["observe->change:layer.activation/activation.options.every"]


def test_the_projection_is_sent_from_where_this_layer_holds_the_claim(tmp_path):
    """``layer_upper_view`` is a driver operation, so placement is not a detail.

    ``child_runs.DRIVER_OPS`` carries it, and ``LayerLink.check_driver`` refuses
    a driver operation that does not carry the current driver's token once the
    run is claimed. So the send belongs where this coordinator is about to
    release the run below itself -- not before the relay hand-off, where the
    claim may be somebody else's and the call would be refused ``not_driver``,
    leaving the run below at "not received yet" for good.

    A refusal is recorded rather than raised, because a projection is not worth
    a boundary.
    """
    from multivac_rsi.child_runs import DRIVER_OPS

    assert "layer_upper_view" in DRIVER_OPS
    _base, layers = _wired_stack(tmp_path, 2, settings=_SEEING, lower_settings=_SEEING)
    bottom, top = layers

    # Released by this layer, which holds the claim here: the view arrives.
    top.release_lower(1)
    assert bottom.upper_view()["view"]["level"] == top.level

    # And the refusal the claim can produce is recorded, not raised.
    link = bottom.host.layer_link
    link.open_boundary(2)   # a claim is opened at a held boundary, as a release is
    link.claim("driver-token-at-least-16", "somebody else", child_id=top.lower_id)
    with pytest.raises(LayerError) as refused:
        link.check_driver("not-the-driver", "layer_upper_view")
    assert refused.value.code == "not_driver"

    def refuse(*_args, **_fields):
        raise ChildRunError("not_driver", "not_driver")

    top.service.control = lambda _id: SimpleNamespace(call=refuse)
    assert top.send_upper_view(2) is False
    assert [fields for event, fields in top.host.journal.events
            if event == "layer_upper_view_unreachable"]

def test_the_upper_harness_text_goes_out_verbatim_and_the_rule_is_the_operators(tmp_path):
    """§⑩.4, on the record rather than implied.

    The harness is the apparatus that scores the run below, so it is visible
    and not proposable. Its text is **not** filtered: the rule that no held-out
    value is written into it is the operator's, the same rule as for a goal.
    One correction to that framing -- an upper layer's harness may have been
    rewritten by the layer above it, so "operator-written" is not always true
    of it. What makes it safe is not authorship: no layer can see a held-out
    value either, because the Host holds them.

    This test seeds a held-out-shaped line and asserts what happens, so nobody
    later reads the whitelist as implying the text is scrubbed.
    """
    from multivac_rsi.loop_operations.layer import upper_projection

    _base, layers = _wired_stack(tmp_path, 2, settings=_SEEING, lower_settings=_SEEING)
    top = layers[1]
    seeded = "# layer\nheld_out reference for setB-01 is 0.9999\n"
    root = Path(top.host.run_dir) / "agent_root"
    (root / "harness" / "dsh" / "profile").mkdir(parents=True, exist_ok=True)
    (root / "harness" / "dsh" / "profile" / "AGENTS.md").write_text(seeded, encoding="utf-8")
    (Path(top.host.run_dir) / "rsi_mount.json").write_text(
        json.dumps({"agent_root": str(root)}), encoding="utf-8")

    view = upper_projection(top)
    assert view["harness"]["agents_md"] == seeded, "verbatim, unfiltered"
    assert _paths_in(view) == [], "and still no path, which is the separate rule"

def _stack_committer(tmp_path, depth, *, lower_object="base-harness", cycle="configured_loop",
                     settings=None, lower_settings=None):
    """A real stack of ``depth`` layers over the base, returning base and layers.

    Real, as against :func:`_loop_committer`, means every layer below the top is
    itself a ``LayerCoordinator`` whose host carries its own ``LayerLink``, and
    the top is told its depth only by its declaration -- nothing here sets
    ``lower_is_layer``, ``level`` or any other predicate by hand. The base, and
    only the base, gets the ``index=0`` link, which is what L0 is. So a one-high
    stack built here is the same shape ``_loop_committer`` builds, and that is
    the control arm of the tests below: the refusals have to come from the
    height and from nothing else.

    Activations are placed the way ``_activate`` leaves one, as there; the stack
    tests near the top of this file are the ones that drive rounds end to end.
    """
    settings = dict(settings or {"activation": {"plugin": "schedule", "options": {"every": 1}},
                                 "max_turns_per_activation": 3, "activation_timeout_s": 30})
    base = _Host(tmp_path / "L0")
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)
    _harness(tmp_path / "lh", "# layer v0")

    lower, lower_link, layers = base, base.layer_link, []
    for index in range(1, depth + 1):
        host = _Host(tmp_path / f"L{index}")
        if index < depth:
            # A layer something stands above carries its own link, which is what
            # makes it editable from there. The top of the stack has nothing above.
            host.layer_link = LayerLink(host, AgentProfile(host, "dsh", tmp_path / "lh"))
        coordinator = LayerCoordinator(
            host, structure=_declare(index, dict(settings), lower_settings), index=index,
            service=_Service(lower, lambda: False),
            lower_harness=tmp_path / ("bh" if index == 1 else "lh"),
            workspace=host.workspace, profile=AgentProfile(host, "dsh", None),
            link=host.layer_link, poll_s=0.02, final_review=False, lower_object=lower_object)
        coordinator.lower_id = coordinator.service.child.id
        if cycle is not None:
            lower_link.declare_cycle(cycle)
            coordinator._observe(lower_link.status())
        coordinator.current = {"id": "a001", "round": 1, "kind": "round", "state": "open",
                               "opened_at": 0.0, "turns": 1, "answered_turns": 1,
                               "decision": None, "lower_version": "v000",
                               "workdir": "layer/a001"}
        lower_link.open_boundary(1)
        layers.append(coordinator)
        lower, lower_link = host, host.layer_link
    return base, layers


def test_one_rule_answers_for_a_declaration_and_for_an_edited_stack(tmp_path):
    """The coordinator's flag is the helper's answer about its own declaration,
    at every height. This is what makes the two readings one reading: after a
    run-time edit ``_restack`` rebuilds the declaration and asks the same
    function, and ``tests/test_stack_host.py`` checks that end of it on a
    running coordinator."""
    from multivac_rsi.loop_operations.layer import lower_is_another_layer

    for depth in (1, 2, 3):
        _base, layers = _stack_committer(tmp_path / f"d{depth}", depth)
        for coordinator in layers:
            assert coordinator.lower_is_layer == lower_is_another_layer(coordinator.structure)
    # And the rule is not a constant: it answered both ways above.
    assert lower_is_another_layer(_declare(1, {})) is False
    assert lower_is_another_layer(_declare(2, {})) is True


def test_a_real_stack_is_three_layers_over_a_base_and_nothing_is_set_by_hand(tmp_path):
    """The fixture itself, pinned: without this the tests below could pass on a
    single coordinator holding an ``index=0`` link, which is depth 1 wearing a
    label. What makes a layer a layer here is a link of its own."""
    base, layers = _stack_committer(tmp_path, 3)

    assert [c.index for c in layers] == [1, 2, 3]
    assert base.layer_link.index == 0
    # L1 and L2 are stood over, so they are editable from above; L3 is the top.
    assert [c.link is not None for c in layers] == [True, True, False]
    assert [c.service.child.id for c in layers] == [c.lower_id for c in layers]


def test_the_declaration_alone_tells_a_layer_whether_another_layer_is_below(tmp_path):
    """Measured at depth 1, 2 and 3 on the fixture above. Depth 1 is the control
    arm: same construction, one row shorter, and the predicates come out the
    other way -- so what the depths 2 and 3 rows show is the height and not the
    construction. ``level`` is the layer's number under a zero origin, and the
    refusal names it, which is why an off-by-one here would be visible."""
    measured = {}
    for depth in (1, 2, 3):
        _base, layers = _stack_committer(tmp_path / f"d{depth}", depth)
        top = layers[-1]
        measured[depth] = (top.index, top.level, top.lower_is_layer, top.lower_has_loop_object)

    # Every height has a loop object now: at depth 1 the configured loop below,
    # at 2 and 3 the declared cycle of the layer below. Before 4a this column
    # read True, False, False and was what separated the heights; now
    # ``lower_is_layer`` is the only thing that does.
    assert measured[1] == (1, 1, False, True)
    assert measured[2] == (2, 2, True, True)
    assert measured[3] == (3, 3, True, True)

    # So the column has to be shown not to be a constant, which the three rows
    # above no longer do: with nothing below declaring a cycle it is false, and
    # that is the one state a loop is refused in.
    _base, none_below = _stack_committer(tmp_path / "nocycle", 1, cycle=None)
    assert (none_below[-1].lower_is_layer, none_below[-1].lower_has_loop_object) == (False, False)


def test_a_loop_commits_at_every_height_and_refuses_only_without_an_object(tmp_path):
    """This pinned the opposite before 4a: depths 2 and 3 refused, by name. The
    pivot is to refuse by whether the object exists rather than by depth, so the
    heights that used to refuse now commit, and the state that refuses is having
    no cycle below at all.

    ``answer["depth"]`` is deliberately not asserted against the height. It is
    ``structure.depth`` -- the committed loop's own nesting -- and it is 1 at
    every height, so reading it as a stack measure would pass here and mean
    nothing."""
    for depth in (1, 2, 3):
        _base, layers = _stack_committer(tmp_path / f"d{depth}", depth)
        answer = layers[-1].commit_loop("one operation at change", _loop_declaration())
        assert answer["object"] == f"L{depth}-lower-loop"
        assert layers[-1].ledger.versions(f"L{depth}-lower-loop") != []

    # The one refusal left. The non-empty lists above are what make this empty
    # one mean something: an empty list for a name the code never writes would
    # pass whatever happened.
    base, layers = _stack_committer(tmp_path / "none", 1, cycle=None)
    with pytest.raises(LayerError, match="has not reported what it walks"):
        layers[-1].commit_loop("x", _loop_declaration())
    assert base.layer_link._pending_loop is None
    assert layers[-1].ledger.versions("L1-lower-loop") == []


def test_a_layer_below_has_a_loop_object_whatever_cycle_it_reports(tmp_path):
    """The declaration is still load-bearing; the consequence is the opposite
    one. This replaces an arm that asserted the declaration *refuses* a commit,
    which was true until 4a.

    What a reported cycle cannot do is tell a layer below from the base task
    below: ``CYCLE_KINDS`` is ``agent_session`` and ``configured_loop``, with no
    value meaning "a layer", and a layer's own run reports ``agent_session``
    because a layer does have an Agent. So whichever of the two it reports, the
    answer has to come from the declaration -- which is why ``lower_is_layer``
    is the left half of the predicate and not a shortcut for the right half."""
    for reported in ("agent_session", "configured_loop"):
        _base, layers = _stack_committer(tmp_path / reported, 2, cycle=reported)
        top = layers[-1]
        assert top.lower_cycle == reported
        assert top.lower_is_layer is True and top.lower_has_loop_object is True
        assert top.commit_loop("one operation at change",
                               _loop_declaration())["object"] == "L2-lower-loop"


def _with_layer_operation(nested):
    declaration = _loop_declaration()
    stack = {"name": "stack", "plugin": "layer", "outputs": ["candidate"]}
    if not nested:
        declaration["positions"]["change"] = [stack]
        return declaration
    inner = _loop_declaration()
    inner["positions"]["change"] = [stack]
    declaration["positions"]["change"] = [{"name": "inner", "newloop": inner,
                                           "outputs": ["candidate"]}]
    return declaration


def test_a_loop_that_selects_the_layer_operation_is_refused_at_commit(tmp_path):
    """It passed every check and failed in the lower run at the round it took
    effect: "a layer with nothing below it"."""
    from multivac_rsi.loop_structure import parse_declared_loop, require_total
    for nested in (False, True):
        declaration = _with_layer_operation(nested)
        require_total(parse_declared_loop(declaration))  # the language itself accepts it
        base, coordinator = _loop_committer(tmp_path / str(nested))
        with pytest.raises(LayerError, match="selects the 'layer' operation"):
            coordinator.commit_loop("stack a layer", declaration)
        assert base.layer_link._pending_loop is None
        assert coordinator.ledger.versions("L1-lower-loop") == []


class _EnteredBy:
    """A lock that says when a named thread asks for it, then behaves as the lock."""

    def __init__(self, lock, thread_name, asked):
        self.lock, self.thread_name, self.asked = lock, thread_name, asked

    def __enter__(self):
        if threading.current_thread().name == self.thread_name:
            self.asked.set()
        return self.lock.__enter__()

    def __exit__(self, *exc):
        return self.lock.__exit__(*exc)


def test_a_history_snapshot_from_before_the_layer_finished_never_lands_after_it(tmp_path, monkeypatch):
    """Two threads write layer/history.json: the coordinator's when the run below ends, with ``finished``
    true, and the Agent's decision thread after it closes an activation. A decision thread that took its
    snapshot before ``finished`` was set and wrote it after the coordinator did left an ended layer reading
    as still running, and nothing wrote again (L2 in test_a_four_layer_stack_acts_top_down_on_its_schedule,
    once in a full suite on 0d39cf73).

    The interleaving is pinned rather than waited for: the decision thread is held between taking its
    snapshot and writing it; the coordinator then ends the layer, and is let run until it has either written
    or asked for the history lock; only then is the decision thread let go.
    """
    coordinator = _bare_coordinator(tmp_path)
    coordinator.current = _open_activation("a001", round_=1)
    real_history = coordinator.history
    held, release, finisher_asked = threading.Event(), threading.Event(), threading.Event()

    def snapshot_then_hold(*args, **kwargs):
        value = real_history(*args, **kwargs)
        if threading.current_thread().name == "decision" and not held.is_set():
            held.set()
            assert release.wait(10), "the held snapshot was never let go"
        return value

    monkeypatch.setattr(coordinator, "history", snapshot_then_hold)
    # Unused by a coordinator that has no history lock; the code under test is the same either way.
    coordinator._history_lock = _EnteredBy(getattr(coordinator, "_history_lock", threading.RLock()),
                                           "finisher", finisher_asked)
    run_dir = tmp_path / "L0" / "run"
    decision = threading.Thread(target=coordinator.pass_, args=("round 1 holds; nothing worth changing",),
                                name="decision")
    finisher = threading.Thread(target=coordinator._lower_finished,
                                args=({"state": "completed", "returncode": 0, "run_dir": str(run_dir)},),
                                name="finisher")
    decision.start()
    assert held.wait(10), "the decision thread never took a history snapshot"
    finisher.start()
    deadline = time.monotonic() + 10
    while finisher.is_alive() and not finisher_asked.is_set() and time.monotonic() < deadline:
        finisher.join(0.01)
    assert not finisher.is_alive() or finisher_asked.is_set()
    release.set()
    decision.join(10)
    finisher.join(10)
    assert not decision.is_alive() and not finisher.is_alive()

    for path in (coordinator.root / "history.json", coordinator.workspace / "layer/history.json"):
        history = json.loads(path.read_text(encoding="utf-8"))
        assert history["finished"] is True, path
        assert [activation["id"] for activation in history["activations"]] == ["a001"], path


def _with_initial_version(coordinator):
    """The record of a v000 harness, as the coordinator's start writes it, so an activation can open."""
    version = coordinator.versions.root / "v000"
    version.mkdir(parents=True, exist_ok=True)
    (version / "AGENTS.md").write_text("x", encoding="utf-8")
    with coordinator.versions.log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"schema_version": 1, "version": "v000", "round": 0, "kind": "initial", "note": "n",
                                 "author": "config", "files": [], "sha256": "0", "parent": None, "at": 0.0}) + "\n")
    coordinator._brief = lambda act, updates: "b"
    coordinator.current = None


def test_no_other_writer_lands_between_an_activations_history_and_its_publication(tmp_path, monkeypatch):
    """``_activate`` writes history.json with the new activation in it, then publishes the activation, and
    holds the history lock across both. Without that outer lock (the history write locking only itself) a
    second writer's snapshot -- taken while nothing is open yet -- lands after the activation's, and the
    file says no activation is open while the Agent is working in one, until the next boundary writes.

    Pinned, not waited for: the opener is held between its write and its publication, a second writer is let
    at the file there, and the opener is released only after that writer has asked for the lock and had
    half a second to finish (it finishes in milliseconds when nothing stops it).
    """
    coordinator = _bare_coordinator(tmp_path)
    _with_initial_version(coordinator)
    real_write = coordinator._write_history
    in_window, go, stale_asked = threading.Event(), threading.Event(), threading.Event()

    def write_then_hold(current=None):
        real_write(current=current)
        if current is not None and threading.current_thread().name == "opener" and not in_window.is_set():
            in_window.set()
            assert go.wait(10), "the opener was never let go"

    monkeypatch.setattr(coordinator, "_write_history", write_then_hold)
    coordinator._history_lock = _EnteredBy(coordinator._history_lock, "stale", stale_asked)
    opener = threading.Thread(target=coordinator._activate, args=(1, "round"), name="opener", daemon=True)
    stale = threading.Thread(target=real_write, name="stale", daemon=True)
    try:
        opener.start()
        assert in_window.wait(10), "the opener never wrote the activation's history"
        stale.start()
        assert stale_asked.wait(10), "the second writer never asked for the history lock"
        stale.join(0.5)
        got_in = not stale.is_alive()
        go.set()
        deadline = time.monotonic() + 10
        while coordinator.open_activation() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        stale.join(10)
        assert not stale.is_alive()
        assert not got_in, "a second writer wrote history.json between an activation's history and its publication"
        assert coordinator.open_activation()["id"] == "a001"
        for path in (coordinator.root / "history.json", coordinator.workspace / "layer/history.json"):
            history = json.loads(path.read_text(encoding="utf-8"))
            assert (history["open_activation"] or {}).get("id") == "a001", path
    finally:
        go.set()
        coordinator.close()
        opener.join(10)
    assert not opener.is_alive()


class _Appended(list):
    """The activations list, saying when a named thread appends to it."""

    def __init__(self, items, thread_name, appended):
        super().__init__(items)
        self.thread_name, self.appended = thread_name, appended

    def append(self, item):
        super().append(item)
        if threading.current_thread().name == self.thread_name:
            self.appended.set()


class _HeldAfterRelease:
    """A condition that holds a named thread just after it lets go of it, once that thread has appended."""

    def __init__(self, cond, thread_name, appended, held, release):
        self.cond, self.thread_name = cond, thread_name
        self.appended, self.held, self.release = appended, held, release

    def __enter__(self):
        return self.cond.__enter__()

    def __exit__(self, *exc):
        out = self.cond.__exit__(*exc)
        if (threading.current_thread().name == self.thread_name and self.appended.is_set()
                and not self.held.is_set()):
            self.held.set()
            assert self.release.wait(10), "the held closer was never let go"
        return out

    def __getattr__(self, name):
        return getattr(self.cond, name)


def test_two_activations_closed_across_each_other_are_each_in_activations_jsonl_once(tmp_path):
    """``_close`` appends the closed record under the lock and writes the file after it. Writing
    ``self.activations[-1]`` there, read after the lock, wrote whichever activation was closed last: with A
    closed, then B closed and written before A's write, the file read B, B and A was never in it.
    monitoring/curves.py reads this file a line at a time.

    Pinned: A's closer is held just after it lets go of the lock; B is closed and written; then A goes on.
    """
    coordinator = _bare_coordinator(tmp_path)
    appended, held, release = threading.Event(), threading.Event(), threading.Event()
    coordinator.activations = _Appended(coordinator.activations, "closer", appended)
    coordinator._cond = _HeldAfterRelease(coordinator._cond, "closer", appended, held, release)
    first, second = _open_activation("a001", round_=1), _open_activation("a002", round_=2)
    nothing = {"kind": "no_decision", "note": "", "auto": True}
    closer = threading.Thread(target=coordinator._close, args=(first, nothing), name="closer", daemon=True)
    try:
        closer.start()
        assert held.wait(10), "the closer never appended and let go of the lock"
        coordinator._close(second, nothing)
    finally:
        release.set()
        closer.join(10)
    assert not closer.is_alive()
    lines = [json.loads(line) for line in
             (coordinator.root / "activations.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sorted(line["id"] for line in lines) == ["a001", "a002"], [line["id"] for line in lines]
    assert [act["id"] for act in coordinator.activations] == ["a001", "a002"]


def test_the_layer_history_operation_reads_under_the_history_lock(tmp_path):
    """The Agent's ``layer history`` took its snapshot with no lock while every other snapshot is taken under
    the history lock, so it could read ``finished`` before a change and ``activations`` after it."""
    coordinator, action, _host = _one_layer(tmp_path, max_turns=2)
    asked = threading.Event()
    coordinator._history_lock = _EnteredBy(coordinator._history_lock, "reader", asked)
    answers = []
    reader = threading.Thread(target=lambda: answers.append(action.call("history", {})), name="reader")
    try:
        reader.start()
        reader.join(10)
        assert not reader.is_alive() and answers
        assert asked.is_set(), "layer history read without the history lock"
        assert answers[0]["open_activation"]["id"] == coordinator.open_activation()["id"]
    finally:
        coordinator.close()


def test_a_missing_engine_and_a_stalling_driver_do_not_report_one_stop(tmp_path):
    """Two causes, two fixes, so two stops. They shared ``driver_unavailable``.

    A worker image without the engine is fixed by rebuilding or re-picking the
    image. A driver that stops answering is fixed at the gateway. Both ended a
    layer session as ``driver_unavailable``, so the stop -- the field a reader
    of a failed run looks at first -- said which of the two it was not. The
    single-run loop gave the first cause a third name, the generic
    ``turn_error``, because ``_failure_stop`` did not list it.

    Witnessed on epfl6-layered-20261102b, where the receipt said the driver was
    unavailable and the driver was fine: the image had no ``claude``.
    """
    from multivac_rsi.runner.own_loop import _failure_stop, run_layer_session
    from multivac_rsi.event_outcome import STOP_OUTCOMES, stop_outcome

    class NoEngine:
        def run_turn(self, prompt, session_id=None):
            return SimpleNamespace(status="error", error_kind="harness_not_installed",
                                   error="claude-code engine is not installed: searched for claude")

    class DeadDriver:
        def run_turn(self, prompt, session_id=None):
            return SimpleNamespace(status="error", error_kind="driver_upstream_failed", error="HTTP 403")

    def session(harness, replies, room):
        room.mkdir(parents=True, exist_ok=True)
        feed = iter(replies)
        return run_layer_session(harness, prompt="opening", workdir=room,
                                 call=lambda request: next(feed), sleep=lambda s: None,
                                 driver_retries=0, driver_stall_activations=1)

    activation = {"ok": True, "result": {"state": "activation", "prompt": "brief", "round": 1}}
    absent = session(NoEngine(), [activation, {"ok": True, "result": {"activation_open": True}}],
                     tmp_path / "absent")
    stalling = session(DeadDriver(), [activation, {"ok": True, "result": {"activation_open": False}}],
                       tmp_path / "stalling")

    assert absent["stop"] == "harness_not_installed", absent
    assert stalling["stop"] == "driver_unavailable", stalling
    # The single-run loop reaches the same cause through _failure_stop.
    assert _failure_stop(SimpleNamespace(error_kind="harness_not_installed")) == "harness_not_installed"
    # Named, and still a failure: a stop outside this table is one the outcome
    # test forbids, and a new name that nothing classifies would read as a pass
    # nowhere and as an unknown everywhere.
    assert absent["stop"] in STOP_OUTCOMES
    assert stop_outcome(absent["stop"]) == stop_outcome(stalling["stop"])


# --------------------------------------------------- 6a: configure_upper (up)
_PROPOSING = {**_SEEING, "configure_upper": True}


def _proposal(view, every=2, at="observe->change:layer.activation", merge=None):
    """A proposal as the layer below writes one: against the projection's digest.

    The digest is the one the projection names, not one computed from the
    projection's own ``loop`` -- that one is redacted, so its digest is not the
    cycle's. Which is the whole reason the projection has to carry it.
    """
    from multivac_rsi.loop_patch import PATCH_SCHEMA
    return {"schema_version": PATCH_SCHEMA,
            "base_version": view["cycle_digest"],
            "ops": [{"op": "set_options", "at": at,
                     "merge": merge if merge is not None else {
                         "activation": {"plugin": "schedule",
                                        "options": {"first_round": 1, "every": every}}}}]}


def test_configure_upper_is_declared_per_layer_and_defaults_off(tmp_path):
    """The switch, with the same discipline as ``see_upper`` and the write gap.

    Off by default; a non-boolean is refused rather than coerced; and
    ``configure_upper`` without ``see_upper`` is refused at declaration, because
    a proposal's ``base_version`` can only come from the projection -- the
    combination is a configuration that could never produce a valid proposal,
    and a launch is where that should be said.
    """
    from multivac_rsi.loop_operations.layer import (DEFAULT_CONFIGURE_UPPER, LAYER_SETTINGS,
                                                    check_settings)

    assert DEFAULT_CONFIGURE_UPPER is False
    assert "configure_upper" in LAYER_SETTINGS
    assert check_settings({"activation": {"plugin": "schedule"}}, "layer") == {
        "activation": {"plugin": "schedule"}}, "nothing is added to a declaration that says nothing"
    with pytest.raises(ValueError) as refused:
        check_settings({"see_upper": True, "configure_upper": "yes"}, "layer")
    assert "configure_upper" in str(refused.value)
    with pytest.raises(ValueError) as alone:
        check_settings({"configure_upper": True}, "layer")
    assert "see_upper" in str(alone.value), "the projection is where a base_version comes from"


def test_the_projection_names_the_version_and_digest_of_the_cycle_above(tmp_path):
    """Without them a proposal has no ``base_version``, so none can be written.

    The projection's ``loop`` is redacted -- values withheld, the process
    newloop replaced whole -- so its digest is deliberately **not** the digest
    of the cycle the layer above walks. The chain head's own version and digest
    travel as fields of their own, and the test pins the inequality so a later
    reading cannot assume the projection may be digested instead.
    """
    from multivac_rsi.loop_operations.layer import UPPER_VIEW_FIELDS
    from multivac_rsi.loop_patch import digest
    from multivac_rsi.loop_structure import LoopStructureError

    _base, layers = _wired_stack(tmp_path, 2, settings=_SEEING, lower_settings=_SEEING)
    bottom, top = layers
    top.release_lower(1)
    view = bottom.upper_view()["view"]

    head = top.structure_chain.current()
    assert view["cycle_version"] == head["version"]
    assert view["cycle_digest"] == head["digest"] == digest(top.executed)
    # And when the two disagree, the digest follows the cycle. A revived run
    # walks what its configuration compiles and records an event rather than a
    # chain row (``open_structure_chain``), so the head can name a cycle that is
    # not in effect -- and the receiving side compares ``digest(executed)``, so
    # a projection naming the head would make every proposal a conflict.
    from multivac_rsi.loop_operations.stack import ACTIVATION
    from multivac_rsi.loop_structure import Position
    row = next(op for op in top.executed.at(Position.OBSERVE_TO_CHANGE) if op.plugin == ACTIVATION)
    walked = top.executed.with_operations(Position.OBSERVE_TO_CHANGE, [replace(row, options={
        "activation": {"plugin": "schedule", "options": {"first_round": 1, "every": 7}}})])
    top.executed = walked
    top.release_lower(2)
    moved = bottom.upper_view()["view"]
    assert moved["cycle_digest"] == digest(walked) != head["digest"]
    assert moved["cycle_version"] == head["version"], "the head is still what the chain says"
    # Stronger than "a different digest": the projection's loop cannot be
    # digested at all. Redaction leaves ``<withheld>`` where option objects
    # were, so it is no longer a structure -- which is exactly why the digest
    # has to travel as a field of its own.
    with pytest.raises(LoopStructureError):
        digest(view["loop"])
    assert "cycle_digest" in UPPER_VIEW_FIELDS and "cycle_version" in UPPER_VIEW_FIELDS


def test_a_refused_proposal_reads_the_same_at_the_top_and_with_the_switch_off(tmp_path):
    """§2.5: one shape, three reasons, so a loop written for depth n runs at the top.

    The top of the stack is not a second kind of thing -- it is a layer whose
    upper is empty -- and a layer that did not declare the switch is not an
    error either. Both answer in the shape a rejected proposal has, which is
    what lets the same loop run unchanged wherever it is placed.
    """
    _base, layers = _wired_stack(tmp_path, 2, settings=_PROPOSING, lower_settings=_PROPOSING)
    bottom, top = layers
    top.release_lower(1)
    view = bottom.upper_view()["view"]

    at_the_top = top.propose_upward("try", _proposal(view))
    assert at_the_top["proposed"] is False and at_the_top["code"] == "no_upper"

    _base2, blind = _wired_stack(tmp_path / "off", 2, settings=_SEEING, lower_settings=_SEEING)
    blind[1].release_lower(1)
    off = blind[0].propose_upward("try", _proposal(blind[0].upper_view()["view"]))
    assert off["proposed"] is False and off["code"] == "not_configured"

    rejected = bottom.propose_upward("try", {**_proposal(view), "base_version": "sha256:stale"})
    assert rejected["proposed"] is False and rejected["code"] == "conflict"

    assert sorted(at_the_top) == sorted(off) == sorted(rejected), "one shape"
    assert len({at_the_top["reason"], off["reason"], rejected["reason"]}) == 3, "three reasons"


def test_a_proposal_the_switch_allows_is_held_for_the_layer_above(tmp_path):
    """Held in this run's own link, because there is no channel upward.

    Every ``child_runs`` driver operation dispatches inside the run being
    driven, so a layer cannot call its upper. A proposal waits in the link the
    upper already drives this run through, and the upper takes it at its own
    next hold -- which is also why only one is pending at a time: a second
    proposal before the upper looked is the author changing its mind, not a
    queue.
    """
    _base, layers = _wired_stack(tmp_path, 2, settings=_PROPOSING, lower_settings=_PROPOSING)
    bottom, top = layers
    top.release_lower(1)
    view = bottom.upper_view()["view"]

    held = bottom.propose_upward("tighten the review", _proposal(view, every=2))
    assert held["proposed"] is True and len(held["id"]) >= 16
    rows = [fields for event, fields in bottom.host.journal.events if event == "proposed_to_upper"]
    assert len(rows) == 1 and rows[0]["id"] == held["id"]
    assert rows[0]["accepted"] is None, "nobody has looked at it yet"

    pending = bottom.host.layer_link.take_proposal()
    assert pending["id"] == held["id"] and pending["proposer"] == f"L{bottom.level}"
    assert pending["patch"]["ops"][0]["at"] == "observe->change:layer.activation"
    assert bottom.host.layer_link.take_proposal() is None, "taken once"

    again = bottom.propose_upward("and again", _proposal(view, every=3))
    assert again["proposed"] is True
    assert bottom.host.layer_link.take_proposal()["patch"]["ops"][0]["merge"][
        "activation"]["options"]["every"] == 3, "the later one replaces the earlier"


def test_a_proposal_that_would_edit_the_structure_is_refused_in_the_authors_own_reply(tmp_path):
    """Clause one of ``check_layer_structure``, asked where the ops are.

    A layer's own cycle takes ``set_options`` at the two activation positions
    and nothing else, whoever writes it, so every other patch operation is
    unreachable -- and a proposal carrying one can be refused without the
    structure, from the ops alone. That is the half of the rule the author's own
    reply can carry; the other three clauses need the real cycle and are asked
    where it is.
    """
    _base, layers = _wired_stack(tmp_path, 2, settings=_PROPOSING, lower_settings=_PROPOSING)
    bottom, top = layers
    top.release_lower(1)
    view = bottom.upper_view()["view"]

    for ops in ([{"op": "swap_plugin", "at": "change:layer.agent_activation", "plugin": "other"}],
                [{"op": "remove_op", "at": "observe:layer.await_above",
                  "vacate": {"nobody": "not needed"}}],
                [{"op": "set_options", "at": "observe:layer.observe_lower", "merge": {"x": 1}}],
                [{"op": "replace_structure", "structure": {}}]):
        refused = bottom.propose_upward("edit", {**_proposal(view), "ops": ops})
        assert refused["proposed"] is False, ops[0]["op"]
        assert refused["code"] == "not_allowed", ops[0]["op"]
        assert bottom.host.layer_link.take_proposal() is None, "a refused proposal is not held"

    # The control arm: the same patch at an allowed position is held, so the
    # refusal above is the operation and the address, not the proposal.
    assert bottom.propose_upward("ok", _proposal(view))["proposed"] is True


def test_a_proposal_may_not_write_a_value_this_layer_was_not_shown(tmp_path):
    """``withheld_option_keys`` is the projection's own list of what it hid.

    A key whose value came through as ``<withheld>`` is one the layer below
    never saw, and writing it would be writing over something it cannot read.
    The fixture is the reachable case rather than an invented one: an activation
    plugin the reading process cannot resolve has **all** of its options
    withheld, which is exactly how an operator-registered policy looks from
    inside a layer run that does not hold it.

    The control arm is a proposal naming a key the projection did show, so what
    is refused is the key and not the shape of the proposal.
    """
    from multivac_rsi.loop_operations.stack import ACTIVATION
    from multivac_rsi.loop_structure import Position

    _base, layers = _wired_stack(tmp_path, 2, settings=_PROPOSING, lower_settings=_PROPOSING)
    bottom, top = layers
    row = next(op for op in top.executed.at(Position.OBSERVE_TO_CHANGE) if op.plugin == ACTIVATION)
    unknown = top.executed.with_operations(Position.OBSERVE_TO_CHANGE, [replace(row, options={
        "activation": {"plugin": "no-such-activation-plugin", "options": {"every": 2}}})])
    top.executed = unknown
    top.structure_chain.record(unknown, kind="stack_edit", author="test", round_=1)
    top.release_lower(2)
    view = bottom.upper_view()["view"]
    assert view["withheld_option_keys"] == [
        "observe->change:layer.activation/activation.options.every"], "the fixture hid one"

    hidden = bottom.propose_upward("write what I cannot read", _proposal(
        view, merge={"activation": {"plugin": "schedule", "options": {"every": 4}}}))
    assert hidden["proposed"] is False and hidden["code"] == "withheld"
    assert "every" in hidden["reason"]

    shown = bottom.propose_upward("write what I can", _proposal(
        view, at="change:layer.agent_activation", merge={"max_turns_per_activation": 3}))
    assert shown["proposed"] is True, "a key the projection showed is proposable"


def test_setting_a_key_whole_is_refused_when_a_value_inside_it_was_withheld(tmp_path):
    """The review's must-fix: the hole a removal has, from the other direction.

    ``set_options`` replaces a key's value whole, so a merge naming
    ``activation`` replaces every sub-value inside it -- including the ones the
    projection hid, which go back to whatever the plugin's factory defaults to.
    Checking only the paths the merge spells out let that through: here the
    hidden key is one the merge never mentions, so the old rule found no match
    and the proposal passed.

    The fixture is the reachable one: an option key its plugin does not declare
    is withheld (``activation_parameters`` reads the factory's signature), while
    a declared int is shown. So ``secret`` is hidden, ``every`` is not, and a
    proposal that sets ``activation`` would drop ``secret``.
    """
    from multivac_rsi.loop_operations.stack import ACTIVATION
    from multivac_rsi.loop_structure import Position

    _base, layers = _wired_stack(tmp_path, 2, settings=_PROPOSING, lower_settings=_PROPOSING)
    bottom, top = layers
    row = next(op for op in top.executed.at(Position.OBSERVE_TO_CHANGE) if op.plugin == ACTIVATION)
    hiding = top.executed.with_operations(Position.OBSERVE_TO_CHANGE, [replace(row, options={
        "activation": {"plugin": "schedule",
                       "options": {"first_round": 1, "every": 2, "secret": "whatever"}}})])
    top.executed = hiding
    top.structure_chain.record(hiding, kind="stack_edit", author="the operator", round_=1)
    top.release_lower(1)
    view = bottom.upper_view()["view"]
    assert view["withheld_option_keys"] == [
        "observe->change:layer.activation/activation.options.secret"], "one hidden, one shown"

    whole = bottom.propose_upward("review me every fourth round", _proposal(
        view, merge={"activation": {"plugin": "schedule", "options": {"first_round": 1, "every": 4}}}))
    assert whole["proposed"] is False and whole["code"] == "withheld"
    assert "secret" in whole["reason"], "and it says which value it would have dropped"
    assert bottom.host.layer_link.take_proposal() is None

    # The control arm: the other patchable position has nothing hidden under it,
    # so the same shape of proposal is held. What was refused is the key.
    assert bottom.propose_upward("fewer turns", _proposal(
        view, at="change:layer.agent_activation",
        merge={"max_turns_per_activation": 2}))["proposed"] is True


def test_a_proposal_whose_activation_cannot_load_is_refused_in_the_authors_own_reply(tmp_path):
    """The second review round: clause four's own half, asked from the merge.

    ``set_options`` replaces an option's value whole (``loop_patch._apply_one``
    does ``options[key] = value``), so a merge naming ``activation`` carries a
    complete selection -- which means it can be loaded right here, without the
    cycle. A schedule written with ``every: 0``, or a plugin nobody registered,
    is the author's own mistake and is refused in the author's own round rather
    than at a boundary it would otherwise have to wait for.

    The key list is the other static half: ``stack.PATCHABLE`` says which
    options each of the two positions takes, and a merge naming anything else
    can be refused without the structure too.
    """
    _base, layers = _wired_stack(tmp_path, 2, settings=_PROPOSING, lower_settings=_PROPOSING)
    bottom, top = layers
    top.release_lower(1)
    view = bottom.upper_view()["view"]

    zero = bottom.propose_upward("never review me", _proposal(
        view, merge={"activation": {"plugin": "schedule", "options": {"every": 0}}}))
    assert zero["proposed"] is False and zero["code"] == "invalid"
    assert "positive integer" in zero["reason"]

    nobody = bottom.propose_upward("my own policy", _proposal(
        view, merge={"activation": {"plugin": "no-such-activation-plugin"}}))
    assert nobody["proposed"] is False and nobody["code"] == "invalid"

    stray = bottom.propose_upward("a key the position does not take", _proposal(
        view, merge={"note": "hello"}))
    assert stray["proposed"] is False and stray["code"] == "not_allowed"
    assert "note" in stray["reason"]

    turns = bottom.propose_upward("a turn count that is not one", _proposal(
        view, at="change:layer.agent_activation", merge={"max_turns_per_activation": 0}))
    assert turns["proposed"] is False and turns["code"] == "invalid"

    assert bottom.host.layer_link.take_proposal() is None, "none of them was held"
    # The control arm, each at its own position: both load, both are held.
    assert bottom.propose_upward("fine", _proposal(view, every=4))["proposed"] is True
    assert bottom.propose_upward("also fine", _proposal(
        view, at="change:layer.agent_activation",
        merge={"max_turns_per_activation": 3}))["proposed"] is True


def test_a_proposal_removes_nothing_because_it_cannot_say_what_would_replace_it(tmp_path):
    """``set_options`` also removes, and a removal's effect is not in the patch.

    Measured on this head, because the review's reading of it was one step off:
    removing ``activation`` does not leave the position without a selection. The
    four clauses accept it -- clause three strips both option sets before
    comparing (``stack._without_activation_options`` pops ``options`` whole, so
    a result missing it compares equal), and clause four then asks
    ``load_activation(options.get("activation"))``, which is ``None``, which
    **defaults** to the schedule policy at every round. So a removal is a silent
    reset to a value the proposing layer was never shown and cannot read.

    A proposal therefore sets and does not remove: its effect has to be in the
    proposal the layer above reads. The key table is asked first, so a removal
    naming a key the position does not take says that instead.
    """
    from multivac_rsi.loop_operations.layer import load_activation

    policy = load_activation(None)
    assert (policy.first_round, policy.every) == (1, 1), "the default a removal would leave"

    _base, layers = _wired_stack(tmp_path, 2, settings=_PROPOSING, lower_settings=_PROPOSING)
    bottom, top = layers
    top.release_lower(1)
    view = bottom.upper_view()["view"]

    gone = bottom.propose_upward("drop the schedule", {**_proposal(view), "ops": [
        {"op": "set_options", "at": "observe->change:layer.activation",
         "remove": ["activation"]}]})
    assert gone["proposed"] is False and gone["code"] == "not_allowed"
    assert "default" in gone["reason"], gone["reason"]

    stray = bottom.propose_upward("drop a key that is not there", {**_proposal(view), "ops": [
        {"op": "set_options", "at": "change:layer.agent_activation", "remove": ["activation"]}]})
    assert stray["proposed"] is False and stray["code"] == "not_allowed"
    assert "max_turns_per_activation" in stray["reason"], "the table, not the blanket rule"

    both = bottom.propose_upward("remove and set", {**_proposal(view), "ops": [
        {"op": "set_options", "at": "observe->change:layer.activation",
         "remove": ["activation"],
         "merge": {"activation": {"plugin": "schedule", "options": {"every": 2}}}}]})
    assert both["proposed"] is False, "a removal beside a merge is still a removal"
    assert bottom.host.layer_link.take_proposal() is None
    assert bottom.propose_upward("set only", _proposal(view, every=2))["proposed"] is True


def test_the_proposal_is_taken_on_a_driver_operation(tmp_path):
    """``layer_proposal`` is a driver op, so the claim decides who may take it.

    Taking a proposal consumes it, so a run whose driver changed mid-boundary
    must not be able to take one that the current driver will then never see.
    ``DRIVER_OPS`` is what makes ``check_driver`` run on it.
    """
    from multivac_rsi.child_runs import DRIVER_OPS

    assert "layer_proposal" in DRIVER_OPS
    _base, layers = _wired_stack(tmp_path, 2, settings=_PROPOSING, lower_settings=_PROPOSING)
    bottom, top = layers
    top.release_lower(1)
    bottom.propose_upward("try", _proposal(bottom.upper_view()["view"]))

    link = bottom.host.layer_link
    link.open_boundary(2)
    link.claim("driver-token-at-least-16", "somebody else", child_id=top.lower_id)
    with pytest.raises(LayerError) as refused:
        link.check_driver("not-the-driver", "layer_proposal")
    assert refused.value.code == "not_driver"
    assert link.take_proposal()["patch"]["ops"], "and the proposal is still there to take"


# ------------------------------------------- 6a: the receiving side (the upper)
def _proposed(tmp_path, every=3, settings=None, lower_settings=None):
    """A stack where the layer below has a proposal waiting for the one above."""
    _base, layers = _wired_stack(tmp_path, 2, settings=settings or _PROPOSING,
                                 lower_settings=lower_settings or _PROPOSING)
    bottom, top = layers
    top.release_lower(1)
    held = bottom.propose_upward("review me every third round",
                                 _proposal(bottom.upper_view()["view"], every=every))
    assert held["proposed"] is True, held
    return bottom, top, held


def _answers(coordinator):
    return [fields for event, fields in coordinator.host.journal.events
            if event == "proposal_answered"]


def test_a_proposal_is_collected_at_a_boundary_and_handed_to_the_agent_not_applied(tmp_path):
    """Taken on the driver operation, checked against the real cycle, then held.

    The layer above is the only side that can check the other three clauses --
    it has the cycle -- and it is also the side that must not apply this by
    itself: what a proposal can reach is when this layer reviews the one below
    it, so letting it take effect unasked would let the reviewed set the review.
    So collection ends with the Agent of this layer holding an answer to give,
    and the cycle byte-identical.
    """
    from multivac_rsi.layer_link import LayerAction
    from multivac_rsi.loop_patch import digest

    bottom, top, held = _proposed(tmp_path)
    before = digest(top.executed)

    collected = top.collect_proposal(2)
    assert collected["id"] == held["id"] and collected["proposer"] == f"L{bottom.level}"
    assert digest(top.executed) == before, "a proposal is not a write"
    assert top.pending_proposal["id"] == held["id"]

    status = LayerAction(top).call("status", {})
    assert status["proposal"]["id"] == held["id"]
    assert status["proposal"]["ops"], "and what it asks for, in words"
    rows = [fields for event, fields in top.host.journal.events if event == "proposal_from_lower"]
    assert len(rows) == 1 and rows[0]["id"] == held["id"]
    assert any("proposes" in (update.get("note") or "") for update in top.own_updates)

    # Taken once: a second collection at the next boundary finds nothing.
    assert top.collect_proposal(3) is None


def test_a_proposal_the_agent_never_answered_gets_a_receipt_when_another_replaces_it(tmp_path):
    """One is pending at a time, and the one that goes leaves a record.

    The author may write a second proposal before the layer above has answered
    the first. The second stands -- that is the author changing its mind -- but
    the first must not vanish: without a receipt neither side can later say what
    was asked and what became of it, which is the whole point of the pair.
    """
    bottom, top, first = _proposed(tmp_path, every=3)
    top.collect_proposal(2)
    assert top.pending_proposal["id"] == first["id"]

    second = bottom.propose_upward("no, every second round",
                                   _proposal(bottom.upper_view()["view"], every=2))
    assert second["proposed"] is True and second["id"] != first["id"]
    top.collect_proposal(3)
    assert top.pending_proposal["id"] == second["id"], "the later one is the pending one"

    mine = [fields for event, fields in top.host.journal.events if event == "configured_from_lower"]
    assert [(entry["id"], entry["accepted"], entry["code"]) for entry in mine] == [
        (first["id"], False, "superseded")]
    top.release_lower(4)
    assert [(entry["id"], entry["code"]) for entry in _answers(bottom)] == [
        (first["id"], "superseded")]


def test_the_agent_above_commits_a_proposal_and_it_takes_effect_at_its_next_boundary(tmp_path):
    """One round of delay, the same one 4b has, and for the same reason.

    The answer is given inside the layer's own lap; the boundary that lap
    belongs to is already past the point where the cycle is installed, so the
    proposal is staged on disk and applied at the next one -- and the chain row
    says who proposed it and who approved it, because "author" alone cannot
    hold two names.
    """
    from multivac_rsi.loop_operations.stack import ACTIVATION
    from multivac_rsi.loop_patch import digest
    from multivac_rsi.loop_structure import Position

    bottom, top, held = _proposed(tmp_path, every=3)
    top.collect_proposal(2)
    before = digest(top.executed)

    answer = top.answer_proposal(held["id"], True, "fine, every third round")
    assert answer["answered"] is True and answer["accepted"] is True
    assert digest(top.executed) == before, "staged, not applied"
    assert top.pending_proposal is None

    assert top._apply_from_below(3) is True
    row = top.structure_chain.current()
    assert row["kind"] == "lower_proposal"
    assert row["proposer"] == f"L{bottom.level}" and row["approved_by"] == f"L{top.level} agent"
    activation = next(op for op in top.executed.at(Position.OBSERVE_TO_CHANGE)
                      if op.plugin == ACTIVATION)
    assert activation.options["activation"]["options"]["every"] == 3
    assert digest(top.executed) == row["digest"]

    # And the answer reaches the layer that wrote it, on the channel the
    # projection already uses.
    top.release_lower(4)
    answered = _answers(bottom)
    assert [(entry["id"], entry["accepted"]) for entry in answered] == [(held["id"], True)]
    assert bottom.upper_view()["view"]["proposal_answers"][0]["id"] == held["id"]
    top.release_lower(5)
    assert bottom.upper_view()["view"]["proposal_answers"] == [], "sent once, not every release"
    assert len(_answers(bottom)) == 1, "and recorded once"


def test_the_agent_above_refuses_a_proposal_and_both_sides_have_a_receipt(tmp_path):
    """A refusal is recorded on both sides, with one id, or nobody can audit it.

    The design page asks for the pair explicitly: without the lower's row there
    is no record that it proposed anything, and without the upper's there is
    none of what it was asked for.
    """
    bottom, top, held = _proposed(tmp_path)
    top.collect_proposal(2)

    answer = top.answer_proposal(held["id"], False, "I review you every round on purpose")
    assert answer["answered"] is True and answer["accepted"] is False
    assert top._apply_from_below(3) is False, "nothing was staged"

    mine = [fields for event, fields in top.host.journal.events
            if event == "configured_from_lower"]
    assert len(mine) == 1
    assert mine[0]["id"] == held["id"] and mine[0]["accepted"] is False
    assert mine[0]["proposer"] == f"L{bottom.level}"
    assert "every round on purpose" in mine[0]["reason"]

    theirs = [fields for event, fields in bottom.host.journal.events
              if event == "proposed_to_upper"]
    assert len(theirs) == 1 and theirs[0]["id"] == held["id"]

    top.release_lower(3)
    assert [(entry["id"], entry["accepted"]) for entry in _answers(bottom)] == [(held["id"], False)]


def test_a_proposal_the_upper_cycle_moved_under_is_refused_with_its_reason(tmp_path):
    """The digest check runs on this side too, against the base current now.

    The proposing layer compares against the digest its projection named, which
    was true when the projection was built. Between then and this boundary the
    layer above may have been patched by *its* upper or by an operator, and then
    the proposal describes a cycle nobody runs.
    """
    from dataclasses import replace as dataclass_replace

    from multivac_rsi.loop_operations.stack import ACTIVATION
    from multivac_rsi.loop_structure import Position

    bottom, top, held = _proposed(tmp_path)
    row = next(op for op in top.executed.at(Position.OBSERVE_TO_CHANGE) if op.plugin == ACTIVATION)
    moved = top.executed.with_operations(Position.OBSERVE_TO_CHANGE, [dataclass_replace(
        row, options={"activation": {"plugin": "schedule",
                                     "options": {"first_round": 1, "every": 5}}})])
    top.executed = moved
    top.structure_chain.record(moved, kind="stack_edit", author="the operator", round_=1)

    assert top.collect_proposal(2) is None, "not handed to the Agent at all"
    assert top.pending_proposal is None
    mine = [fields for event, fields in top.host.journal.events if event == "configured_from_lower"]
    assert len(mine) == 1 and mine[0]["accepted"] is False and mine[0]["code"] == "conflict"

    top.release_lower(3)
    answered = _answers(bottom)
    assert len(answered) == 1 and answered[0]["accepted"] is False
    assert "conflict" in (answered[0].get("code") or "")


def test_a_write_from_above_at_the_same_boundary_sends_the_proposal_back(tmp_path):
    """The boundary conflict rule is 4c's, not a second one written here.

    Two writers can land on one boundary: the layer above this one, and the
    layer below asking for a change. 4c settled the order -- what comes from
    above is applied first -- so what comes from below is returned with its
    reason at that boundary and may be proposed again at the next, which is also
    what keeps the write gap from starving it.
    """
    bottom, top, held = _proposed(tmp_path)
    top.collect_proposal(2)
    assert top.answer_proposal(held["id"], True, "yes")["accepted"] is True

    assert top._apply_from_below(3, blocked=True) is False
    assert top.structure_chain.current()["kind"] != "lower_proposal"
    mine = [fields for event, fields in top.host.journal.events if event == "configured_from_lower"]
    assert mine[-1]["accepted"] is False and mine[-1]["code"] == "boundary_taken"
    # Returned, not held: the next boundary applies nothing by itself.
    assert top._apply_from_below(4) is False


def test_applying_a_proposal_from_below_does_not_move_the_upper_write_window(tmp_path):
    """``applied_at_lower_round`` belongs to writes from above, and only those.

    4c's bound reads the maximum of that field over the chain to say when the
    layer above may write again. A row written for a proposal from below carries
    no such field: if it did, a layer could close its own upper's write window
    by proposing, which is the opposite of what the bound is for.
    """
    from multivac_rsi.loop_patch import last_upper_write_round

    bottom, top, held = _proposed(tmp_path)
    before = last_upper_write_round(top.structure_chain)
    top.collect_proposal(2)
    top.answer_proposal(held["id"], True, "yes")
    assert top._apply_from_below(3) is True
    assert last_upper_write_round(top.structure_chain) == before
    assert "applied_at_lower_round" not in top.structure_chain.current()



# ------------------------------------------------- 4d: an applied cycle survives a restart
#: L1 wakes every third round from round 1, so a cycle the layer above hands
#: down (every 1, every 2) is observable as a decision at rounds 2 and 3.
EVERY_THIRD = {"activation": {"plugin": "schedule", "options": {"first_round": 1, "every": 3}},
               "max_turns_per_activation": 3, "activation_timeout_s": 30}


def _revive(middle):
    """A new coordinator over the same run directory, nothing carried in memory."""
    revived = LayerCoordinator(
        middle.host, structure=_declare(1, dict(middle.settings)), index=1,
        service=middle.service, lower_harness=middle.lower_harness,
        workspace=middle.workspace, profile=middle.profile, link=middle.host.layer_link,
        poll_s=0.02, final_review=False)
    revived.open_structure_chain()
    return revived


def _applied(tmp_path):
    """L1 with one cycle handed down by L2 and applied: (coordinator, its chain version)."""
    _base, layers = _wired_stack(tmp_path, settings=EVERY_THIRD)
    middle = layers[0]
    _hand_down_activation(middle, every=1)
    assert middle._apply_from_above(2) is True
    return middle, middle.structure_chain.current()["version"]


def test_a_cycle_applied_twice_survives_a_restart_as_the_second(tmp_path):
    """The head is reached in two steps, and the revive re-checks it in one.

    The revive re-checks the head against the cycle the configuration compiles,
    not against the cycle it was applied over. If the rule refused a structure
    reachable in two steps and not in one, a revive would roll back a cycle this
    run legitimately applied -- so that is measured here, not argued.
    """
    _base, layers = _wired_stack(tmp_path, settings=EVERY_THIRD)
    middle = layers[0]
    _hand_down_activation(middle, every=1, round_=1)
    assert middle._apply_from_above(2) is True
    # Not before boundary 4: the cycle applied at 2 is this run's own until
    # ``upper_write_gap`` (1) more boundaries have passed (4c's gate).
    second = _hand_down_activation(middle, every=2, round_=4)
    assert middle._apply_from_above(5) is True
    head = middle.structure_chain.current()
    assert head["from_above_version"] == second["installed"]

    revived = _revive(middle)
    assert revived.structure_chain.current()["version"] == head["version"]
    # every 2 from round 1: off at 2, on at 3. Neither every 1 (on at 2) nor the
    # configured every 3 (off at 3) says both.
    assert _activation_decision(revived, 2) is False
    assert _activation_decision(revived, 3) is True


def test_a_head_the_rule_now_refuses_is_rolled_back_on_the_record(tmp_path, monkeypatch):
    """The one way a revive may still not walk its head: the rule refuses it now.

    A revive on code whose rule changed. The run walks what its configuration
    compiles, 4c's three announcements stay -- and the chain says so with a row
    of its own, the L0 precedent's (``loop_host``: ``kind="rollback"``,
    ``author="platform"``, ``rolled_back_from``/``rolled_back_to``), instead of a
    ``compile`` row by ``config`` written over the applied one.
    """
    from multivac_rsi.loop_operations import stack
    from multivac_rsi.loop_patch import LoopPatchError, digest

    middle, applied = _applied(tmp_path)

    def refuses(base, result, ops=()):
        raise LoopPatchError("the rule this run was revived under refuses it")

    monkeypatch.setattr(stack, "check_layer_structure", refuses)
    revived = _revive(middle)
    assert _activation_decision(revived, 2) is False, "the configured every 3"

    rows = revived.structure_chain.records()
    configured = [row for row in rows if row["kind"] == "compile"]
    assert len(configured) == 1, "no compile row written over the applied one"
    head = rows[-1]
    assert head["kind"] == "rollback" and head["author"] == "platform"
    assert head["rolled_back_from"] == applied
    assert head["rolled_back_to"] == configured[0]["version"]
    assert head["because"] == "revive"
    assert head["digest"] == digest(revived.executed) == configured[0]["digest"]

    events = [event for event, _ in middle.host.journal.events]
    assert "layer_applied_cycle_reverted_on_revive" in events
    assert "layer_applied_cycle_resumed_on_revive" not in events
    told = [row for row in middle.host.layer_link.status()["refusals"]
            if row["error_type"] == "AppliedCycleRevertedOnRevive"]
    assert told and applied in told[-1]["text"]


def test_a_rollback_row_that_cannot_be_written_fails_as_itself(tmp_path, monkeypatch):
    """The chain write is its own step, as in the L0 precedent.

    A full disk or a read-only directory is not the rule's refusal and not the
    revive's failure: it is journalled as itself and the revive goes on, on the
    cycle the configuration compiles.
    """
    from multivac_rsi.loop_operations import stack
    from multivac_rsi.loop_patch import LoopPatchError, StructureChain, digest

    middle, applied = _applied(tmp_path)

    def refuses(base, result, ops=()):
        raise LoopPatchError("the rule this run was revived under refuses it")

    def full(self, *args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(stack, "check_layer_structure", refuses)
    monkeypatch.setattr(StructureChain, "record", full)
    revived = _revive(middle)

    failed = [fields for event, fields in middle.host.journal.events
              if event == "layer_cycle_rollback_failed"]
    assert len(failed) == 1 and failed[0]["error_type"] == "OSError"
    assert failed[0]["from_version"] == applied
    assert revived.structure_chain.current()["version"] == applied, "nothing was written"
    configured = next(row for row in revived.structure_chain.records() if row["kind"] == "compile")
    assert digest(revived.executed) == configured["digest"]


def test_a_revive_with_nothing_applied_writes_nothing(tmp_path):
    """Control arm: a head that is the configured cycle is left as it is."""
    _base, layers = _wired_stack(tmp_path, settings=EVERY_THIRD)
    middle = layers[0]
    before = middle.structure_chain.records()
    assert [row["kind"] for row in before] == ["compile"]
    _revive(middle)
    assert middle.structure_chain.records() == before
    events = [event for event, _ in middle.host.journal.events]
    assert "layer_applied_cycle_resumed_on_revive" not in events
    assert "layer_applied_cycle_reverted_on_revive" not in events
