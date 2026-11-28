"""Step 5b: executing ``insert_layer`` / ``remove_layer`` on the root's own lower run.

Insert: the new layer is started from the template only, told to adopt the
root's lower run with a token the root drew, and the root lends that run's
lease to the token while it is held -- the run below is not released and not
restarted. Remove: the root takes the lease of the run below back as its
owner, stops the removed layer as its owner, and drives the run below again.
"""
from __future__ import annotations

import json
import os
import stat
import time

import pytest

from multivac_rsi.child_runs import ChildControlClient, ChildControlServer, ChildRunError, ChildRunService
from multivac_rsi.layer_link import AgentProfile, LayerError, LayerLink
from multivac_rsi.loop_operations.layer import LayerCoordinator, lower_is_another_layer
from multivac_rsi.loop_operations.stack import StackTree
from multivac_rsi.loop_patch import LoopPatchError, StructureChain, queue_operator_patch
from multivac_rsi.stack_host import FlatOwnership, StackEditor, check_stack

from test_child_runs import _running, _service, parent, recorded_parent, socket_folder  # noqa: F401
from test_driver_lease import OTHER, OWNER, _LeaseControl, _LeaseService, _events, _link
from test_layers import _Broker, _harness, _Host, _declare, _one_round
from test_self_iteration import _harness as _child_harness

S1 = {"activation": {"plugin": "schedule", "options": {"first_round": 1}}}
S2 = {"activation": {"plugin": "schedule", "options": {"first_round": 2}}}
NEVER = {"activation": {"plugin": "never"}}


# ------------------------------------------------------------- reclaim
def test_the_owner_takes_a_lent_lease_back_only_while_held(tmp_path):
    host, link = _link(tmp_path)
    link.open_boundary(1)
    link.claim(OWNER, "L1", child_id="l001-abc")
    link.handoff(OWNER, OTHER, "L2", child_id="l001-abc")
    with pytest.raises(LayerError) as stranger:
        link.reclaim(OTHER)
    assert stranger.value.code == "not_owner"
    assert link.reclaim(OWNER, child_id="l001-abc") == {"driver": "L1", "from": "L2", "round": 1}
    reclaimed, = [row for row in _events(host, "driver_transferred") if row["reason"] == "reclaimed"]
    assert reclaimed == {"child_id": "l001-abc", "to": "L1", "round": 1, "reason": "reclaimed", "from": "L2"}
    with pytest.raises(LayerError):
        link.check_driver(OTHER, "layer_release")
    link.check_driver(OWNER, "layer_release")
    link.release(1, None)
    with pytest.raises(LayerError) as early:
        link.reclaim(OWNER)
    assert early.value.code == "policy"


def test_only_the_owner_process_reclaims_over_the_wire(parent, socket_folder, recorded_parent, tmp_path):
    parent.layer_link = LayerLink(parent, AgentProfile(parent, "dsh", _harness(tmp_path / "h")), index=0)
    control = {"child_id": "l001-abcdef", "purpose": "layer", "socket": str(socket_folder / "c.sock"),
               "parent_pid": recorded_parent}
    server = ChildControlServer(parent, control, workdir="/workspace", poll_s=3600).start()
    try:
        parent.layer_link.open_boundary(1)
        parent.layer_link.claim(OWNER, "L1")
        with pytest.raises(ChildRunError) as refused:
            ChildControlClient(control["socket"]).call("layer_reclaim", token=OWNER)
        assert refused.value.code == "not_owner"
    finally:
        server.close()


def test_an_adopter_takes_the_token_its_owner_lent(parent, tmp_path):
    owner = _service(parent, tmp_path, label="L1")
    child = owner.start(purpose="layer", harness=_child_harness(tmp_path / "sleep", "SLEEP"))
    _running(owner, child)
    adopter = ChildRunService.adopter(parent, label="L2", poll_s=0.05)
    adopter.adopt(owner.child_ref(child), token=OTHER)
    assert adopter.token_of(child) == OTHER
    with pytest.raises(ChildRunError) as refused:
        adopter.reclaim(child)
    assert refused.value.code == "policy"
    adopter.close()
    owner.close()


def test_a_child_takes_the_roots_extra_patch(parent, tmp_path):
    owner = _service(parent, tmp_path, label="L1")
    extra = {"agent": {"env": {"RSI_EXTRA_FROM_ROOT": "1"}}}
    child = owner.start(purpose="layer", harness=_child_harness(tmp_path / "sleep", "SLEEP"),
                        extra_patch=[extra])
    overlay = json.loads((owner.get(child).root / "overlay.json").read_text())
    assert overlay[-2] == extra and "child_control" in overlay[-1]
    owner.close()


def test_check_stack():
    assert check_stack(None) is None
    assert check_stack({"max_height": 2}) == {"host": "legacy", "max_height": 2, "layer_template": None}
    for bad in ({"host": "cloud"}, {"max_height": 0}, {"layer_template": {"config": "/x.json"}},
                {"layer_template": {"harness": "relative"}}, {"host": "platform"}, {"extra": 1}):
        with pytest.raises(ValueError):
            check_stack(bad)


# ------------------------------------------------------------- the editor, on fakes
class _Kid:
    def __init__(self, child_id):
        self.id, self.state, self.adopted, self.socket = child_id, "running", False, None


class _Owned:
    """A service that owns some children and records what it is asked."""

    def __init__(self, *ids, fail_start=None, fail_handoff=False):
        self.kids = {child_id: _Kid(child_id) for child_id in ids}
        self.calls, self.fail_start, self.fail_handoff = [], fail_start, fail_handoff
        self.label = "L1"

    def get(self, child_id):
        if child_id not in self.kids:
            raise ChildRunError("unknown child of this run", "policy")
        return self.kids[child_id]

    def start(self, *, purpose, harness, extra_patch=None):
        if self.fail_start:
            raise ChildRunError("the run's GPU budget cannot carve another child budget", self.fail_start)
        self.calls.append(("start", purpose, str(harness), extra_patch))
        self.kids["l002-new"] = _Kid("l002-new")
        return "l002-new"

    def child_ref(self, child_id):
        return {"child_id": child_id, "pid": 4242, "root": f"/runs/children/{child_id}", "owner": "L1"}

    def handoff(self, child_id, *, to_token, to):
        if self.fail_handoff:
            raise ChildRunError("not held", "policy")
        self.calls.append(("handoff", child_id, to_token, to))

    def reclaim(self, child_id):
        self.calls.append(("reclaim", child_id))

    def stop(self, child_id, *, reason="parent"):
        self.calls.append(("stop", child_id, reason))
        self.kids[child_id].state = "stopped"

    def close(self):
        pass


class _Root:
    def __init__(self, tmp_path, service):
        self.host = _Host(tmp_path / "root")
        self.service, self.lower_id, self.driver_label = service, "l001-top", "L2"
        self.retargets = []

    def retarget(self, child_id, round_, *, claimed, harness=None):
        self.retargets.append((child_id, round_, claimed))
        self.harnesses = getattr(self, "harnesses", []) + [harness]
        self.lower_id = child_id


def _legacy(max_height=3):
    # Root L2 (root-is-top) over L1 (which the root started) over the base run.
    return StackTree([("l001-top", S1, True), ("base", {}, False)], mode="legacy",
                     root_settings=S2, max_height=max_height)


def _insert(**extra):
    return {"op": "insert_layer", "above": "L1", "layer": "template", "settings": S2, **extra}


def test_insert_starts_from_the_template_and_lends_the_held_run(tmp_path):
    primary, grown = _Owned("l001-top"), _Owned()
    root = _Root(tmp_path, FlatOwnership(primary, grown))
    editor = StackEditor(_legacy(), template_service=grown, template={"harness": "/tpl/harness"})
    done, = editor.apply(root, 2, [_insert()], author="operator")
    (_, purpose, harness, extra), = grown.calls
    assert purpose == "layer" and harness == "/tpl/harness"
    options = extra[0]["task_setup"]["options"]["evaluation"]["options"]
    # The new layer's stack is the one below it plus itself; agent config is
    # the template's only, and it never inherits the root's own stack.
    assert options["layers"] == [S1, S2] and options["stack"] is None
    assert options["layer_harness"] == "/runs/children/l001-top/harness"
    ref_file = options["adopt_lower"]["ref_file"]
    assert stat.S_IMODE(os.stat(ref_file).st_mode) == 0o600
    lent = json.loads(open(ref_file).read())
    assert lent["ref"]["child_id"] == "l001-top" and lent["label"] == "L2"
    # What is below the new layer, from the live stack, for its brief and inventory.
    assert lent["stack"] == {"self": "L2", "height": 3, "paths": ["L2", "L2/L1", "L2/L1/L0"],
                             "below": {"label": "L1", "child_id": "l001-top", "kind": "layer"}}
    assert str(root.harnesses[-1]) == "/tpl/harness"
    assert primary.calls == [("handoff", "l001-top", lent["token"], "L2")]
    assert root.retargets == [("l002-new", 2, False)]
    assert done["event"] == "layer_added" and done["adopted"] == "l001-top"
    assert [key for key, _s, _o in editor.tree.rows] == ["l002-new", "l001-top", "base"]
    assert editor.tree.levels()["root"] == {"index": 3, "level": 3}
    editor.close()


def test_a_budget_refusal_spawns_nothing_and_lends_nothing(tmp_path):
    primary, grown = _Owned("l001-top"), _Owned(fail_start="budget")
    root = _Root(tmp_path, FlatOwnership(primary, grown))
    editor = StackEditor(_legacy(), template_service=grown, template={"harness": "/tpl/harness"})
    with pytest.raises(LoopPatchError) as refused:
        editor.apply(root, 2, [_insert()], author="operator")
    assert refused.value.code == "budget"
    assert primary.calls == [] and root.retargets == [] and len(editor.tree.rows) == 2


def test_a_failed_lend_stops_the_new_layer(tmp_path):
    primary, grown = _Owned("l001-top", fail_handoff=True), _Owned()
    root = _Root(tmp_path, FlatOwnership(primary, grown))
    editor = StackEditor(_legacy(), template_service=grown, template={"harness": "/tpl/harness"})
    with pytest.raises(LoopPatchError) as refused:
        editor.apply(root, 2, [_insert()], author="operator")
    assert refused.value.code == "conflict"
    assert ("stop", "l002-new", "layer_insert_failed") in grown.calls and root.retargets == []


def test_no_template_no_insert(tmp_path):
    root = _Root(tmp_path, _Owned("l001-top"))
    with pytest.raises(LoopPatchError) as refused:
        StackEditor(_legacy()).apply(root, 2, [_insert()], author="operator")
    assert refused.value.code == "not_allowed"


def test_removal_hands_the_token_down_and_stops_through_the_owner(tmp_path):
    primary, grown = _Owned("l001-top"), _Owned()
    root = _Root(tmp_path, FlatOwnership(primary, grown))
    editor = StackEditor(_legacy(), template_service=grown, template={"harness": "/tpl/harness"})
    editor.apply(root, 1, [_insert()], author="operator")
    done, = editor.apply(root, 3, [{"op": "remove_layer", "at": "L2"}], author="operator")
    assert primary.calls[-1] == ("reclaim", "l001-top")
    assert grown.calls[-1] == ("stop", "l002-new", "layer_removed")
    assert root.retargets[-1] == ("l001-top", 3, True)
    assert done == {"event": "layer_removed", "round": 3, "child_id": "l002-new", "label": "L2",
                    "at": "L2", "lower": "l001-top", "adopted_by": "L2", "author": "operator"}
    assert [key for key, _s, _o in editor.tree.rows] == ["l001-top", "base"]


# ------------------------------------------------------------- on a real coordinator
class _ReclaimControl(_LeaseControl):
    def call(self, op, **fields):
        if op == "layer_reclaim":
            return self.host.layer_link.reclaim(fields["token"], child_id="lx-L0")
        return super().call(op, **fields)


class _Base(_LeaseService):
    """The root's own lower run (the base run here), with the owner's token."""

    def get(self, child_id):
        if child_id != self.child.id:
            raise ChildRunError("unknown child of this run", "policy")
        return self.child

    def child_ref(self, child_id):
        return {**super().child_ref(child_id), "root": str(self.lower.run_dir.parent)}

    def control(self, child_id):
        return _ReclaimControl(self.lower, self.token)

    def reclaim(self, child_id):
        return self.control(child_id).call("layer_reclaim", token=self.token)

    def stop(self, child_id, *, reason="parent"):
        raise AssertionError("the base run is never stopped by a stack edit")


class _NewLayerControl:
    def __init__(self, layer):
        self.layer = layer

    def call(self, op, **fields):
        self.layer.ops.append(op)
        if op == "status":
            if not self.layer.held:
                raise ChildRunError("not up yet", "not_running")
            return {"layer": {"boundary": {"state": "held", "round": self.layer.held}, "rounds": []}}
        return {"ok": True}


class _Template(_Owned):
    def __init__(self):
        super().__init__()
        self.held, self.ops = 0, []

    def control(self, child_id):
        return _NewLayerControl(self)

    def claim(self, child_id, *, holder=None):
        return self.control(child_id).call("layer_claim")

    def token_of(self, child_id):
        return "n" * 32


def _wait(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_insert_then_remove_on_a_running_coordinator(tmp_path):
    """Root-is-top L1 over the base run: insert above the base run at round 1,
    remove at round 2's hold of the new layer. The base run is never released
    by the edit and never restarted, and the root drives it again after."""
    broker = _Broker()
    base = _Host(tmp_path / "L0", broker=broker)
    base.layer_link = LayerLink(base, AgentProfile(base, "dsh", _harness(tmp_path / "bh")), index=0)
    host = _Host(tmp_path / "L1")
    primary = _Base(base, lambda: False, token=OWNER, label="L1")
    template = _Template()
    coordinator = LayerCoordinator(host, structure=_declare(1, NEVER), index=1,
                                   service=FlatOwnership(primary, template), lower_harness=tmp_path / "bh",
                                   workspace=host.workspace, profile=AgentProfile(host, "dsh", None),
                                   link=None, poll_s=0.02)
    tree = StackTree([("lower", {}, True)], mode="legacy", root_settings=NEVER, max_height=2)
    coordinator.stack_editor = StackEditor(tree, template_service=template,
                                           template={"harness": str(tmp_path / "bh")})
    coordinator.start()
    coordinator.stack_editor.tree.rows[0] = (coordinator.lower_id, {}, True)
    chain = StructureChain(host.run_dir / "loop/structures")
    insert = {"schema_version": "multivac_rsi.loop_patch.v1", "base_version": chain.current()["digest"],
              "ops": [{"op": "insert_layer", "above": "L0", "layer": "template", "settings": S2}]}
    queue_operator_patch(host.run_dir / "loop", insert)
    _one_round(base, broker, base.run_dir / "monitor_trajectory.jsonl")
    recomputed = lambda n: sum(event == "stack_levels_recomputed" for event, _ in host.journal.events) >= n  # noqa: E731
    assert _wait(lambda: recomputed(1))
    # Lent, not released: the base run is still held at round 1, driven by L1 (the new layer).
    status = base.layer_link.status()
    assert status["boundary"] == {**status["boundary"], "state": "held", "round": 1}
    assert status["driver"]["holder"] == "L1" and status["driver"]["owner"] == "L1"
    added, = [fields for event, fields in host.journal.events if event == "layer_added"]
    assert added["child_id"] == "l002-new" and added["adopted"] == "lx-L0" and added["height"] == 2
    levels = [fields for event, fields in host.journal.events if event == "stack_levels_recomputed"]
    assert levels[-1]["index"] == 2 and levels[-1]["paths"] == ["L1", "L1/L0"]
    assert (coordinator.index, coordinator.level) == (2, 2)
    # A layer stands below now, so the flag that decides whether a committed
    # loop could ever be applied has to have moved with the edit -- and it has
    # to be the rebuilt declaration's answer, not the one this run started from.
    assert coordinator.lower_is_layer is True
    assert coordinator.lower_is_layer == lower_is_another_layer(coordinator.structure)
    assert chain.records()[-1]["kind"] == "stack_edit"
    # The root's own brief follows its new lower run: the layer it holds a
    # harness for is the inserted one, and the next activation says so.
    assert [row["kind"] for row in coordinator.versions.records()] == ["initial", "stack_edit"]
    brief = coordinator._brief({"round": 2, "id": "a", "kind": "round", "workdir": "w"},
                               list(coordinator.own_updates))
    assert "The layer below you is L1, the layer Agent" in brief
    assert "your lower run is L1 (a layer, run l002-new)" in brief
    assert "layer added: L1 (l002-new)" in brief
    # The new layer comes up and holds at round 1 (it saw the base held): the
    # root claims it, and this time an operator removal is waiting.
    remove = {"schema_version": "multivac_rsi.loop_patch.v1", "base_version": chain.current()["digest"],
              "ops": [{"op": "remove_layer", "at": "L1"}]}
    queue_operator_patch(host.run_dir / "loop", remove)
    template.held = 1
    assert _wait(lambda: recomputed(2))
    assert "layer_claim" in template.ops
    assert ("stop", "l002-new", "layer_removed") in template.calls
    # The root drives the base run again, with its own token, and releases round 1.
    assert _wait(lambda: base.layer_link.status()["boundary"]["state"] != "held")
    lease = [fields.get("reason") for event, fields in base.journal.events if event == "driver_transferred"]
    assert lease == ["handoff", "reclaimed"]
    removed, = [fields for event, fields in host.journal.events if event == "layer_removed"]
    assert removed["lower"] == "lx-L0" and removed["height"] == 1
    assert (coordinator.index, coordinator.level) == (1, 1)
    # And back again, which is the half a one-way test would miss: the base run
    # is below once more, so a loop becomes committable again. Both directions
    # on one running coordinator, so neither answer can be a constant.
    assert coordinator.lower_is_layer is False
    assert coordinator.lower_is_layer == lower_is_another_layer(coordinator.structure)
    # Driving the base run again, the root holds the version the base run ran.
    records = coordinator.versions.records()
    assert [row["kind"] for row in records] == ["initial", "stack_edit", "stack_edit"]
    assert records[-1]["sha256"] == records[0]["sha256"]
    brief = coordinator._brief({"round": 2, "id": "b", "kind": "round", "workdir": "w"}, [])
    assert "your lower run is L0 (the base run, run lx-L0)" in brief
    assert [event for event, _ in base.journal.events].count("layer_boundary_released") == 1
    coordinator.close()


def test_a_stack_patch_on_a_run_without_a_stack_is_refused(tmp_path):
    from test_layers import _stack_of_one
    coordinator, base, host, broker, _ = _stack_of_one(tmp_path, settings=NEVER)
    coordinator.start()
    chain = StructureChain(host.run_dir / "loop/structures")
    queue_operator_patch(host.run_dir / "loop", {
        "schema_version": "multivac_rsi.loop_patch.v1", "base_version": chain.current()["digest"],
        "ops": [{"op": "insert_layer", "above": "L0", "layer": "template", "settings": S2}]})
    _one_round(base, broker, base.run_dir / "monitor_trajectory.jsonl")
    assert _wait(lambda: coordinator.handled_round == 1)
    refused, = [fields for event, fields in host.journal.events if event == "loop_patch_refused"]
    assert refused["code"] == "not_allowed"
    coordinator.close()


def test_the_cli_queues_a_stack_edit_for_a_layer_run_only(tmp_path, capsys):
    from multivac_rsi import agent_cli
    from multivac_rsi.loop_operations.layer import declare
    from multivac_rsi.loop_operations.stack import compile_stack
    from multivac_rsi.loop_structure import LoopStructure

    path = tmp_path / "p.json"
    for name, structure, ok in (("layer", compile_stack(declare([S1]), index=1, propagate_up=False), True),
                                ("loop", LoopStructure.all_free(), False)):
        run_dir = tmp_path / name
        row = StructureChain(run_dir / "loop/structures").ensure_initial(structure)
        path.write_text(json.dumps({"base_version": row["digest"], "ops": [
            {"op": "insert_layer", "above": "L0", "layer": "template", "settings": S2}]}))
        code = agent_cli.main(["run", "patch-loop", str(run_dir), str(path), "-m", "grow"])
        out = json.loads(capsys.readouterr().out)
        assert (code == 0) is ok and out["ok"] is ok


# ------------------------------------------------------------- the stack host (5c)
def _host_evaluation(tmp_path, **kw):
    from multivac_rsi.task_evaluations.layer import LayerEvaluation
    base = tmp_path / "base.json"
    base.write_text("{}")
    stack = {"host": "platform", "max_height": 2, "layer_template": {"harness": str(tmp_path / "tpl")}}
    return LayerEvaluation(base_config=str(base), layers=[S1], stack=stack, **kw)


def test_a_stack_host_is_a_root_without_an_agent_above_the_top(tmp_path):
    from multivac_rsi.loop_operations.layer import declare
    from multivac_rsi.loop_patch import digest
    from multivac_rsi.task_evaluations.layer import HOST_SETTINGS
    ev = _host_evaluation(tmp_path)
    assert ev.agentless and (ev.index, ev.level, ev.origin) == (2, 2, 0)
    assert ev.final_review is False and ev.propagate_up is False
    assert digest(ev.structure) == digest(declare([S1, HOST_SETTINGS]))
    top = _host_evaluation(tmp_path, accepted="top")
    assert (top.origin, top.level) == (1, 1)
    for bad in ({"adopt_lower": {"ref_file": str(tmp_path / "r.json")}},
                {"driver_relay": {"take_round": 1, "return_round": 2}}):
        with pytest.raises(ValueError):
            _host_evaluation(tmp_path, **bad)
    from multivac_rsi.task_evaluations.layer import LayerEvaluation
    assert getattr(LayerEvaluation(base_config=str(tmp_path / "base.json"), layers=[S1]), "agentless") is False


def test_the_shipped_stack_host_config_starts_one_high_from_its_template(tmp_path):
    from types import SimpleNamespace
    from multivac_rsi.task_evaluations.layer import LayerEvaluation
    config = (__import__("pathlib").Path(__file__).parents[1]
              / "examples/run_configs/stack_host_loop_epfl_lut6_synthesis.json")
    raw = json.loads(config.read_text().replace("{config_dir}", str(config.parent)))
    options = raw["task_setup"]["options"]["evaluation"]["options"]
    ev = LayerEvaluation(**options)
    assert ev.agentless and ev.stack["max_height"] == 2
    host = SimpleNamespace(run_config=SimpleNamespace(source_path=config, source_overlay=()),
                           run_dir=tmp_path / "run")
    service = ev._template_service(host, ev.layers)
    try:
        own = service.patches[-1]["task_setup"]["options"]["evaluation"]["options"]
        assert own == {"layers": options["layers"], "stack": None}
        wrapped, editor = ev._stack_editor(host, service)
        assert editor.tree.paths() == ["L1", "L1/L0"] and editor.tree.height == 1
        assert editor.template_service is service and wrapped.primary is service
        assert editor.tree.check({"op": "insert_layer", "above": "L1", "settings": S2},
                                 author="operator")["position"] == 0
    finally:
        service.close()


class _Coordinator:
    def __init__(self):
        import threading
        self._cond, self._stop, self.finished, self.stack_editor = threading.Condition(), threading.Event(), False, None

    def lower_record(self):
        return {"state": "completed"}


def test_run_host_returns_when_the_top_layer_has_ended(tmp_path):
    import threading
    ev = _host_evaluation(tmp_path)
    ev.coordinator = _Coordinator()

    def finish():
        time.sleep(0.2)
        with ev.coordinator._cond:
            ev.coordinator.finished = True
            ev.coordinator._cond.notify_all()
    threading.Thread(target=finish).start()
    assert ev.run_host(None) == {"ok": True, "stop": "stack_finished", "host": "platform", "height": None}


def test_run_agentless_binds_on_the_host_workspace_and_runs_the_plugin(tmp_path):
    from types import SimpleNamespace
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    bound = []
    setup = SimpleNamespace(writable=[("layer", 0o777)], context="ctx",
                            plugin=SimpleNamespace(run_host=lambda context: {"ok": True, "ctx": context}),
                            _bind_evaluation=lambda host, package, mount, resume: bound.append((mount, resume)))
    host = SimpleNamespace(workspace=tmp_path / "ws")
    (tmp_path / "ws").mkdir()
    assert ConfiguredTaskSetup.run_agentless(setup, host, "pkg") == {"ok": True, "ctx": "ctx"}
    assert bound == [(tmp_path / "ws", False)] and (tmp_path / "ws/layer").is_dir()


def test_the_main_path_runs_an_agentless_plugin_instead_of_a_session():
    import inspect
    from multivac_rsi import run_config
    source = inspect.getsource(run_config)
    hook = source.index('agentless = getattr(getattr(setup, "plugin", None), "agentless", False) is True')
    assert source.index("setup.run_agentless(host, package)") > hook
    # Nothing after the hook starts a session or a worker for it.
    assert "if agentless:\n            pass\n        elif config.transport" in source


def test_a_stack_host_drives_as_host(tmp_path):
    from test_layers import _stack_of_one
    coordinator, *_ = _stack_of_one(tmp_path, settings=NEVER)
    assert coordinator.driver_label == "L1"
    coordinator.host_mode = "platform"
    assert coordinator.driver_label == "host"


# ------------------------------------------------------------- an inserted layer's own brief
TEMPLATE_INVENTORY = {"package_id": "rsi_layer", "iteration_stop": {"mode": "attempts"},
                      "goal": "The run below you (L0) is not an Agent session: it is a configured loop",
                      "lower_cycle": "configured_loop", "lower_object": "epfl6-solver-harness",
                      "replacement_loop": {"positions": {}}, "commit_loop_recipe": "multivac-rsi layer commit-loop"}


def _inserted(tmp_path):
    from multivac_rsi.task_evaluations.layer import LayerEvaluation
    ref = tmp_path / "lent.json"
    ref.write_text(json.dumps({"ref": {"child_id": "l001-top", "root": str(tmp_path)}, "token": "t" * 32,
                               "label": "L2", "stack": {
                                   "self": "L2", "height": 2, "paths": ["L2", "L2/L1", "L2/L1/L0"],
                                   "below": {"label": "L1", "child_id": "l001-top", "kind": "layer"}}}))
    (tmp_path / "base.json").write_text("{}")
    harness = tmp_path / "h"
    harness.mkdir()
    return LayerEvaluation(base_config=str(tmp_path / "base.json"), layers=[S1, S2],
                           layer_harness=str(_harness(harness)), adopt_lower={"ref_file": str(ref)})


def test_an_inserted_layer_is_told_what_is_below_it_not_the_templates_text(tmp_path):
    ev = _inserted(tmp_path)
    inventory = ev.inventory(None, dict(TEMPLATE_INVENTORY))
    assert inventory["lower_cycle"] == "layer" and inventory["lower_object"] == "L1-harness"
    assert "configured loop" not in json.dumps(inventory)
    assert "replacement_loop" not in inventory and "commit_loop_recipe" not in inventory
    assert inventory["package_id"] == "rsi_layer" and inventory["iteration_stop"] == {"mode": "attempts"}
    assert "L1 (l001-top), another layer" in inventory["goal"]
    parts = ev.opening_brief(None, "PACKAGE BRIEF\n", ["# Protocol for a layer over a configured loop"])
    assert parts[0] == "PACKAGE BRIEF" and "configured loop" not in "\n".join(parts)
    assert "above L1 (l001-top)" in parts[1] and "L2/L1/L0" in parts[1]


def test_a_layer_that_was_not_inserted_keeps_its_configured_brief(tmp_path):
    from multivac_rsi.task_evaluations.layer import LayerEvaluation
    (tmp_path / "base.json").write_text("{}")
    ev = LayerEvaluation(base_config=str(tmp_path / "base.json"), layers=[S1])
    assert ev.inventory(None, dict(TEMPLATE_INVENTORY)) == TEMPLATE_INVENTORY
    assert ev.opening_brief(None, "P", ["x"]) == ["x"]


def test_the_configured_setup_gives_the_plugin_the_last_word(tmp_path):
    import inspect
    from types import SimpleNamespace
    from multivac_rsi.task_setups import configured
    plugin = SimpleNamespace(inventory=lambda c, inv: {**inv, "derived": c},
                             opening_brief=lambda c, pkg, parts: [pkg, *parts, c])
    assert configured.plugin_inventory(plugin, "ctx", {"a": 1}) == {"a": 1, "derived": "ctx"}
    assert configured.plugin_opening_brief(plugin, "ctx", "P", ["x"]) == ["P", "x", "ctx"]
    assert configured.plugin_inventory(SimpleNamespace(), None, {"a": 1}) == {"a": 1}
    source = inspect.getsource(configured.ConfiguredTaskSetup.prepare_agent)
    assert "plugin_inventory(self.plugin" in source and "plugin_opening_brief(self.plugin" in source
    assert source.index("plugin_inventory(") < source.index('(rsi / "inventory.json").write_text')



# ------------------------------------------- 4d: a stack edit does not drop a cycle silently
def _root_with_a_tree(tmp_path):
    """The top layer, its chain open, with a stack tree the way a stack host gives it one."""
    from test_layers import EVERY_THIRD, _stack_of_one
    coordinator, _base, host, _broker, _ = _stack_of_one(tmp_path, settings=EVERY_THIRD)
    tree = StackTree([("lower", {}, True)], mode="legacy", root_settings=EVERY_THIRD, max_height=2)
    coordinator.stack_editor = StackEditor(tree)
    coordinator.open_structure_chain()
    return coordinator, host


def _patched_by_the_operator(coordinator, host):
    """An operator's patch of the top layer's own cycle, applied at round 1."""
    from test_layers import _activation_patch
    queue_operator_patch(host.run_dir / "loop", _activation_patch(coordinator, every=1))
    coordinator._apply_operator_patches(1)
    head = coordinator.structure_chain.current()
    assert head["kind"] == "patch", head
    return head["version"]


ADDED = [{"event": "layer_added", "round": 2, "label": "L2", "child_id": "l002-new"}]


def test_a_stack_edit_says_which_applied_cycle_it_dropped(tmp_path):
    """``_restack`` recompiles from the declaration, whatever the edit was.

    Nothing ever writes an applied cycle into the declaration -- an operator's
    patch and a cycle handed down both write ``executed`` only -- so a stack
    edit recompiled over the cycle in effect and recorded a ``stack_edit`` row
    that did not mention it. The cycle is still not carried across the edit:
    the stack's shape (index, depth) is what the edit changed, and the dropped
    cycle was written against the old one. What changes is that the record says
    so -- on the chain row, in the journal, and in the Agent's next brief.
    """
    from multivac_rsi.loop_patch import digest

    coordinator, host = _root_with_a_tree(tmp_path)
    applied = _patched_by_the_operator(coordinator, host)
    row = coordinator._restack(2, "operator", ADDED)

    assert row["kind"] == "stack_edit"
    assert row["dropped_version"] == applied
    assert row["digest"] == digest(coordinator.executed)
    dropped = [fields for event, fields in host.journal.events
               if event == "layer_applied_cycle_dropped_on_restack"]
    assert len(dropped) == 1
    assert dropped[0]["dropped_version"] == applied
    assert dropped[0]["dropped_author"] == "operator"
    assert dropped[0]["version"] == row["version"]
    assert any(applied in update["note"] for update in coordinator.own_updates)
    coordinator.stack_editor.close()


def test_a_stack_edit_then_a_revive_rolls_back_to_the_configured_cycle(tmp_path):
    """A stack edit does not survive a revive, and the revive says so.

    A revive rebuilds the stack tree from the configuration
    (``_stack_editor``: "its tree as configured") -- an edit made while the run
    was up is not persisted. So the chain head is a ``stack_edit`` row written
    for a shape the revived run no longer has, and walking it would be wrong.
    The revive re-checks the head against the configured cycle; when the rule
    refuses it, the revive walks the configured cycle and writes a rollback row
    (``because="revive"``) with 4c's announcements -- not silently. Known
    limitation, not fixed here: the edited stack shape itself is lost.
    """
    from test_layers import EVERY_THIRD
    from multivac_rsi.loop_patch import digest

    coordinator, host = _root_with_a_tree(tmp_path)
    # A layer inserted below the root, as StackEditor inserts one: this
    # run's own index moves from 1 to 2, so its recompiled cycle differs.
    editor = coordinator.stack_editor
    editor.tree = editor.tree.inserted(0, "l002-new", dict(EVERY_THIRD))
    edited = coordinator._restack(2, "operator", ADDED)
    assert coordinator.index == 2
    editor.close()

    revived = LayerCoordinator(
        host, structure=_declare(1, dict(EVERY_THIRD)), index=1,
        service=coordinator.service, lower_harness=coordinator.lower_harness,
        workspace=coordinator.workspace, profile=coordinator.profile, link=None,
        poll_s=0.02, final_review=False)
    revived.stack_editor = StackEditor(StackTree(
        [("lower", {}, True)], mode="legacy", root_settings=EVERY_THIRD, max_height=2))
    revived.open_structure_chain()

    rows = revived.structure_chain.records()
    configured = next(row for row in rows if row["kind"] == "compile")
    assert edited["digest"] != configured["digest"], "premise: the edit changed the cycle"
    head = rows[-1]
    assert head["kind"] == "rollback" and head["author"] == "platform"
    assert head["because"] == "revive"
    assert head["rolled_back_from"] == edited["version"]
    assert head["rolled_back_to"] == configured["version"]
    assert digest(revived.executed) == configured["digest"]
    events = [event for event, _ in host.journal.events]
    assert "layer_applied_cycle_reverted_on_revive" in events
    assert "layer_applied_cycle_resumed_on_revive" not in events
    revived.stack_editor.close()


def test_a_stack_edit_with_nothing_applied_says_nothing_was_dropped(tmp_path):
    """Control arm: the cycle in effect is the one the declaration compiles."""
    coordinator, host = _root_with_a_tree(tmp_path)
    row = coordinator._restack(2, "operator", ADDED)
    assert row["kind"] == "stack_edit" and "dropped_version" not in row
    assert not [event for event, _ in host.journal.events
                if event == "layer_applied_cycle_dropped_on_restack"]
    coordinator.stack_editor.close()
