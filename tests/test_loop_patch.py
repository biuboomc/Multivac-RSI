"""Typed loop patches: the ops, atomicity, the base version, and the chain.

``commit_loop`` resends a whole structure; a patch (``multivac_rsi.loop_patch.v1``)
edits one operation, one plugin, one position, against a named version. These
tests ask the questions that make it an edit rather than a guess: does each op
do exactly its change, is a half-applied patch impossible, is a patch written
against another version refused while the run goes on, is the result held to
the same checks as a launch, and does every version a run walked end up in
``loop/structures`` with ``steps.jsonl`` naming which one each step ran under.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.layer_link import LayerAction, LayerError, LayerLink
from multivac_rsi.loop_patch import (LoopPatchError, StructureChain, apply_patch, check_committed,
                                digest, queue_operator_patch, read_patch)
from multivac_rsi.loop_structure import LoopStructure, parse_declared_loop


def structure() -> LoopStructure:
    """FlashRSI's coarse evolve, as the epfl6 L0 configuration declares it."""
    return parse_declared_loop({
        "schema_version": "multivac_rsi.loop_structure.v1",
        "positions": {
            "observe->change": {"nobody": "inside evolve"},
            "change": [{"name": "evolve", "plugin": "evolve = package:ops.py:mutate",
                        "outputs": ["population", "candidate"],
                        "covers": {"observe": ["population"], "change": ["candidate"],
                                   "experiment": ["candidate"]},
                        "options": {"population": 2, "file": "run.sh"}}],
            "change->experiment": {"nobody": "no guard"},
            "experiment->observe": {"nobody": "no archive"}}})


def patch(*ops, base=None, of=None):
    return {"schema_version": "multivac_rsi.loop_patch.v1",
            "base_version": base or digest(of or structure()), "ops": list(ops)}


def op_at(result: LoopStructure, position: str, index: int = 0):
    return result.operation_at(position, index)


# ------------------------------------------------------------------ the ops

def test_set_options_merges_and_removes_one_operations_options():
    out = apply_patch(structure(), patch({"op": "set_options", "at": "change:evolve",
                                          "merge": {"population": 3}, "remove": ["file"]}))
    assert dict(op_at(out.structure, "change").options) == {"population": 3}
    assert out.ops == [{"op": "set_options", "at": "change:evolve"}]


def test_swap_plugin_changes_the_selection_and_nothing_else():
    out = apply_patch(structure(), patch({"op": "swap_plugin", "at": "change#0",
                                          "plugin": "evolve = package:ops.py:restage"}))
    after = op_at(out.structure, "change")
    assert after.plugin == "evolve = package:ops.py:restage"
    assert after.options == op_at(structure(), "change").options
    assert after.covers == op_at(structure(), "change").covers


def test_replace_insert_remove_and_set_position():
    guard = {"name": "check", "plugin": "check = package:ops.py:noop", "inputs": ["candidate"],
             "outputs": ["validation"]}
    out = apply_patch(structure(), patch(
        {"op": "insert_op", "position": "change->experiment", "operation": guard},
        {"op": "replace_op", "at": "change->experiment:check",
         "operation": {**guard, "options": {"strict": True}}},
        {"op": "set_position", "position": "experiment->observe",
         "declaration": [{"name": "record", "plugin": "record = package:ops.py:record",
                          "inputs": ["gate"], "outputs": ["verdict"]}]}))
    assert [o.name for o in out.structure.at("change->experiment")] == ["check"]
    assert op_at(out.structure, "change->experiment").options == {"strict": True}
    assert op_at(out.structure, "experiment->observe").name == "record"
    # The vacancy an insert replaced is gone: one position, one declaration.
    assert "change->experiment" not in {p.value for p in out.structure.unoccupied}
    removed = apply_patch(out.structure, patch(
        {"op": "remove_op", "at": "change->experiment:check",
         "vacate": {"nobody": "the guard did not pay for itself"}}, of=out.structure))
    assert removed.structure.reason_for("change->experiment") == "the guard did not pay for itself"


def test_replace_structure_is_a_whole_structure_through_the_same_parse():
    other = parse_declared_loop({"schema_version": "multivac_rsi.loop_structure.v1", "positions": {
        "observe": {"nobody": "x"}, "observe->change": {"nobody": "x"},
        "change": [{"name": "mutate", "plugin": "mutate = package:ops.py:mutate",
                    "outputs": ["candidate"]}],
        "change->experiment": {"nobody": "x"}, "experiment": {"framework": "x"},
        "experiment->observe": {"nobody": "x"}}})
    out = apply_patch(structure(), patch({"op": "replace_structure", "structure": other.to_dict()}))
    assert digest(out.structure) == digest(other)
    # The structure schema has no field for rounds, driver or budget, so a
    # replacement cannot reach them either.
    with pytest.raises(LoopPatchError, match="declares what nothing reads"):
        apply_patch(structure(), patch({"op": "replace_structure",
                                        "structure": {**other.to_dict(), "rounds": 9}}))


def test_a_nested_address_walks_into_an_in_process_newloop():
    inner = {"schema_version": "multivac_rsi.loop_structure.v1", "positions": {
        "observe": {"nobody": "x"}, "observe->change": {"nobody": "x"},
        "change": [{"name": "inner", "plugin": "inner = package:ops.py:mutate",
                    "outputs": ["candidate"], "options": {"k": 1}}],
        "change->experiment": {"nobody": "x"}, "experiment": {"framework": "x"},
        "experiment->observe": {"nobody": "x"}}}
    outer = parse_declared_loop({"schema_version": "multivac_rsi.loop_structure.v1", "positions": {
        "observe": {"nobody": "x"}, "observe->change": {"nobody": "x"},
        "change": [{"name": "nest", "newloop": inner, "outputs": ["candidate"]}],
        "change->experiment": {"nobody": "x"}, "experiment": {"framework": "x"},
        "experiment->observe": {"nobody": "x"}}})
    out = apply_patch(outer, patch({"op": "set_options", "at": "change:nest/change:inner",
                                    "merge": {"k": 2}}, of=outer))
    assert op_at(op_at(out.structure, "change").newloop, "change").options == {"k": 2}


def test_define_op_is_refused_rather_than_ignored_without_a_definition_store():
    with pytest.raises(LoopPatchError) as caught:
        apply_patch(structure(), patch({"op": "define_op", "name": "x", "definition": {}}))
    assert caught.value.code == "unsupported" and caught.value.op_index == 0


# --------------------------------------------------------------- atomicity

def test_a_patch_applies_all_or_nothing_and_names_the_op_that_failed():
    before = structure().to_dict()
    with pytest.raises(LoopPatchError) as caught:
        apply_patch(structure(), patch(
            {"op": "set_options", "at": "change:evolve", "merge": {"population": 3}},
            {"op": "swap_plugin", "at": "change:nothing_here", "plugin": "x"}))
    assert caught.value.op_index == 1
    assert structure().to_dict() == before


@pytest.mark.parametrize("ops,match", [
    # The last operation removed with no declaration left behind.
    ([{"op": "remove_op", "at": "change:evolve"}], "unspoken"),
    # An input nothing produces.
    ([{"op": "insert_op", "position": "change->experiment",
       "operation": {"name": "g", "plugin": "g = package:ops.py:noop", "inputs": ["nope"]}}],
     "nothing here produces"),
    # The Agent declared at the framework's own position.
    ([{"op": "replace_op", "at": "change:evolve",
       "operation": {"name": "evolve", "plugin": "evolve = package:ops.py:mutate",
                     "outputs": ["candidate"]}},
      {"op": "set_position", "position": "experiment", "declaration": {"performer": "agent"}}],
     "framework"),
])
def test_a_result_the_launch_checks_would_refuse_is_refused(ops, match):
    with pytest.raises(LoopPatchError, match=match):
        apply_patch(structure(), patch(*ops))


def test_a_committed_layer_operation_is_refused_by_the_result_check():
    with_layer = apply_patch(structure(), patch({"op": "swap_plugin", "at": "change:evolve",
                                                 "plugin": "layer"})).structure
    with pytest.raises(LoopPatchError, match="'layer' operation"):
        check_committed(with_layer, resolve=False)


def test_read_patch_requires_a_base_version_and_known_ops():
    with pytest.raises(LoopPatchError, match="base_version"):
        read_patch({"schema_version": "multivac_rsi.loop_patch.v1", "ops": [{"op": "set_options"}]})
    with pytest.raises(LoopPatchError, match="unknown patch op"):
        read_patch(patch({"op": "rewrite_everything"}))
    with pytest.raises(LoopPatchError, match="nothing reads"):
        read_patch({**patch({"op": "set_options", "at": "change:evolve", "merge": {}}), "rounds": 4})


def test_the_digest_is_of_the_structure_not_of_its_spelling():
    raw = structure().to_dict()
    respelled = json.loads(json.dumps(raw, sort_keys=False))
    assert digest(LoopStructure.from_dict(respelled)) == digest(structure())
    assert digest(structure()).startswith("sha256:")


# ------------------------------------------------------- the lower run's link

class Journal:
    def __init__(self):
        self.rows = []

    def append(self, event, **fields):
        self.rows.append((event, fields))

    def named(self, event):
        return [fields for one, fields in self.rows if one == event]


def linked(tmp_path):
    journal = Journal()
    host = SimpleNamespace(trajectory_journal=lambda: journal, run_dir=tmp_path / "run")
    link = LayerLink(host, SimpleNamespace(version="v000"), index=0)
    chain = StructureChain(tmp_path / "run/loop/structures")
    chain.ensure_initial(structure())
    link.attach_structure(chain)
    return link, chain, journal


def test_a_patch_is_applied_only_while_the_boundary_is_held(tmp_path):
    link, _chain, _journal = linked(tmp_path)
    good = patch({"op": "set_options", "at": "change:evolve", "merge": {"population": 3}})
    with pytest.raises(LayerError, match="only while this layer holds"):
        link.apply_patch(good, "n")
    link.open_boundary(1)
    answer = link.apply_patch(good, "n", "L1")
    assert answer["next_version"] == "v0001"
    link.release(1, None)
    assert link.boundary["loop"]["kind"] == "patch"
    assert link.boundary["loop"]["author"] == "L1"


def test_a_stale_base_version_is_a_conflict_and_changes_nothing(tmp_path):
    link, chain, journal = linked(tmp_path)
    link.open_boundary(1)
    stale = patch({"op": "set_options", "at": "change:evolve", "merge": {"population": 3}},
                  base="sha256:" + "0" * 64)
    with pytest.raises(LayerError) as caught:
        link.apply_patch(stale, "n", "L1")
    assert caught.value.code == "conflict"
    assert digest(structure()) in str(caught.value)
    assert link._pending_loop is None
    assert journal.named("loop_patch_refused")[0]["code"] == "conflict"
    # The status a layer reads shows the digest to write against.
    assert link.status()["structure"]["digest"] == chain.current()["digest"]


def test_a_second_patch_at_one_boundary_is_written_against_the_first(tmp_path):
    link, _chain, _journal = linked(tmp_path)
    link.open_boundary(1)
    first = link.apply_patch(patch({"op": "set_options", "at": "change:evolve",
                                    "merge": {"population": 3}}), "n")
    # Against the running structure it is now stale: the pending one is the base.
    with pytest.raises(LayerError) as caught:
        link.apply_patch(patch({"op": "set_options", "at": "change:evolve",
                                "merge": {"population": 4}}), "n")
    assert caught.value.code == "conflict"
    link.apply_patch(patch({"op": "set_options", "at": "change:evolve", "merge": {"population": 4}},
                           base=first["digest"]), "n")
    assert link._pending_loop["loop"]["positions"]["change"][0]["options"]["population"] == 4


def test_commit_loop_reaches_the_link_as_a_replace_structure(tmp_path):
    link, _chain, _journal = linked(tmp_path)
    link.open_boundary(1)
    link.apply_loop(structure().to_dict(), "L1-lower-loop@v0000", "same again")
    pending = link._pending_loop
    assert pending["kind"] == "replace" and pending["version"] == "L1-lower-loop@v0000"


# ------------------------------------------------------- the round loop

def run_with_releases(tmp_path, monkeypatch, releases, *, rounds=3, queue=None):
    """A configured loop run whose boundaries hand down ``releases[round]``."""
    from tests.test_loop_host import launch_config
    from multivac_rsi.run_config import run_from_config

    def released(host, journal, round_):
        if queue is not None and round_ in queue:
            queue[round_](host)
        return releases.get(round_, {})
    monkeypatch.setattr("multivac_rsi.loop_host.await_the_layer_above", released)
    config = launch_config(tmp_path, monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1", "rounds": rounds,
        "positions": {
            "change": [{"name": "mutate", "plugin": "mutate = package:ops.py:vary",
                        "outputs": ["candidate"], "options": {"population": 2}}],
            "experiment->observe": [{"name": "record", "plugin": "record = package:ops.py:record",
                                     "inputs": ["gate"], "outputs": ["verdict"]}]},
        "available": ["gate"]}})
    # A candidate that differs every round, so the monitor's refusal of an
    # identical payload does not end the run before the boundaries under test.
    with (tmp_path / "package/ops.py").open("a", encoding="utf-8") as stream:
        stream.write(VARY)
    return config, run_from_config


VARY = """

def vary(call):
    name = "cand-r%d.txt" % call["round"]
    (call["workspace"] / name).write_text("round %d population %s" % (
        call["round"], call["options"].get("population")), encoding="utf-8")
    return {"candidate": name}
"""


def handed_patch(config, ops, *, base_structure, author="L1"):
    result = apply_patch(base_structure, {"schema_version": "multivac_rsi.loop_patch.v1",
                                          "base_version": digest(base_structure), "ops": ops})
    return {"version": "", "kind": "patch", "author": author, "note": "test",
            "loop": result.structure.to_dict(), "ops": result.ops,
            "patch": {"ops": ops}}, result.structure


def test_patches_leave_a_version_chain_and_steps_name_their_version(tmp_path, monkeypatch):
    config, run = run_with_releases(tmp_path, monkeypatch, {})
    v0 = config.loop_structure()
    one, s1 = handed_patch(config, [{"op": "set_options", "at": "change:mutate",
                                     "merge": {"population": 3}}], base_structure=v0)
    two, _s2 = handed_patch(config, [{"op": "set_options", "at": "change:mutate",
                                      "merge": {"population": 4}}], base_structure=s1)
    monkeypatch.setattr("multivac_rsi.loop_host.await_the_layer_above",
                        lambda host, journal, round_: {"loop": {1: one, 2: two}[round_]})
    report = run(config)
    chain = StructureChain(config.run_dir / "loop/structures")
    rows = chain.records()
    assert [(r["version"], r["parent"], r["kind"]) for r in rows] == [
        ("v0000", None, "compile"), ("v0001", "v0000", "patch"), ("v0002", "v0001", "patch")]
    assert rows[0]["digest"] == digest(v0) and rows[1]["digest"] == digest(s1)
    assert chain.structure("v0002").operation_at("change", 0).options["population"] == 4
    steps = [json.loads(line) for line in
             (config.run_dir / "loop/steps.jsonl").read_text().splitlines()]
    by_round = {}
    for row in steps:
        by_round.setdefault(row["step"].split("/")[1], set()).add(row["structure_version"])
    assert by_round == {"1": {"v0000"}, "2": {"v0001"}, "3": {"v0002"}}
    assert [row["plugin"] for row in steps if row.get("operation") == "mutate"][:1] == [
        "mutate = package:ops.py:vary"]
    events = [json.loads(line) for line in
              (config.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    patched = [e for e in events if e.get("event") == "loop_structure_patched"]
    assert [(e["round"], e["version"], e["parent"]) for e in patched] == [
        (2, "v0001", "v0000"), (3, "v0002", "v0001")]
    assert patched[0]["ops"] == ["set_options change:mutate"]
    assert report["loop"]["structure_replacements"] == []
    assert [p["version"] for p in report["loop"]["structure_patches"]] == ["v0001", "v0002"]


def test_a_replacement_still_journals_loop_structure_replaced_and_is_a_version(tmp_path, monkeypatch):
    from tests.test_configured_loop_layer_boundary import handed
    config, run = run_with_releases(tmp_path, monkeypatch, {}, rounds=2)
    record = handed({"change": [{"name": "mutate", "plugin": "mutate = package:ops.py:mutate",
                                 "outputs": ["candidate"]}]}, version="L1-lower-loop@v0000")
    monkeypatch.setattr("multivac_rsi.loop_host.await_the_layer_above",
                        lambda host, journal, round_: {"loop": record})
    run(config)
    events = [json.loads(line) for line in
              (config.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    replaced = [e for e in events if e.get("event") == "loop_structure_replaced"]
    assert len(replaced) == 1 and replaced[0]["structure_version"] == "v0001"
    rows = StructureChain(config.run_dir / "loop/structures").records()
    assert [r["kind"] for r in rows] == ["compile", "replace"]
    assert rows[1]["ledger_version"] == "L1-lower-loop@v0000"


def test_an_operator_patch_applies_at_the_boundary_and_a_stale_one_is_refused(tmp_path, monkeypatch):
    """``multivac-rsi run patch-loop`` queues; the run applies or refuses, and goes on."""
    from multivac_rsi import agent_cli

    def operator(host):
        chain = StructureChain(Path(host.run_dir) / "loop/structures")
        good = tmp_path / "good.json"
        good.write_text(json.dumps({"ops": [{"op": "set_options", "at": "change:mutate",
                                             "merge": {"population": 5}}]}))
        assert agent_cli.main(["run", "patch-loop", str(host.run_dir), str(good),
                               "--base-version", chain.current()["digest"], "-m", "wider"]) == 0
        # Queued directly, so the controller is the one that refuses it.
        queue_operator_patch(Path(host.run_dir) / "loop", {
            "schema_version": "multivac_rsi.loop_patch.v1", "base_version": "sha256:" + "f" * 64,
            "ops": [{"op": "set_options", "at": "change:mutate", "merge": {"population": 9}}]})

    config, run = run_with_releases(tmp_path, monkeypatch, {}, rounds=2, queue={1: operator})
    report = run(config)
    assert report["loop"]["rounds_run"] == 2
    events = [json.loads(line) for line in
              (config.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    patched = [e for e in events if e.get("event") == "loop_structure_patched"]
    refused = [e for e in events if e.get("event") == "loop_patch_refused"]
    assert [(e["author"], e["version"]) for e in patched] == [("operator", "v0001")]
    assert [e["code"] for e in refused] == ["conflict"]
    chain = StructureChain(config.run_dir / "loop/structures")
    assert chain.structure("v0001").operation_at("change", 0).options["population"] == 5
    assert len(list((config.run_dir / "loop/patches/applied").glob("*.outcome.json"))) == 1
    assert len(list((config.run_dir / "loop/patches/refused").glob("*.outcome.json"))) == 1


def test_the_operator_command_refuses_a_stale_patch_before_queueing(tmp_path, capsys):
    from multivac_rsi import agent_cli
    run_dir = tmp_path / "run"
    StructureChain(run_dir / "loop/structures").ensure_initial(structure())
    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps(patch({"op": "set_options", "at": "change:evolve",
                                       "merge": {"population": 3}}, base="sha256:" + "1" * 64)))
    assert agent_cli.main(["run", "patch-loop", str(run_dir), str(stale)]) == 1
    said = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert said["code"] == "conflict" and said["current_version"] == "v0000"
    assert not (run_dir / "loop/patches/inbox").exists()


# ------------------------------------------------------ the layer above

def committer(tmp_path, monkeypatch):
    """A layer over a configured loop, an activation open, the lower link holding."""
    from tests.test_layers import _Control, _Service, _loop_committer

    class Control(_Control):
        def call(self, op, **fields):
            if op == "layer_apply_patch":
                return self.host.layer_link.apply_patch(fields["patch"], fields["note"],
                                                        fields.get("author", "layer_above"))
            return super().call(op, **fields)

    monkeypatch.setattr(_Service, "control", lambda self, child_id: Control(self.lower))
    base, coordinator = _loop_committer(tmp_path)
    coordinator.versions.add(tmp_path / "bh", round_=0, kind="initial", note="initial",
                             author="config")
    chain = StructureChain(base.run_dir / "loop/structures")
    chain.ensure_initial(structure())
    base.layer_link.attach_structure(chain)
    coordinator._observe(base.layer_link.status())
    return base, coordinator, chain


def test_a_layer_commits_a_patch_and_a_stale_one_leaves_its_activation_open(tmp_path, monkeypatch):
    base, coordinator, chain = committer(tmp_path, monkeypatch)
    action = LayerAction(coordinator)
    assert "commit_patch" in action.OPERATIONS
    stale = patch({"op": "set_options", "at": "change:evolve", "merge": {"population": 3}},
                  base="sha256:" + "0" * 64)
    with pytest.raises(LayerError) as caught:
        action.call("commit_patch", {"message": "wider", "patch": stale})
    assert caught.value.code == "conflict"
    assert coordinator.current["state"] == "open", "a refused patch must not end the activation"
    refused = [f for e, f in coordinator.host.journal.events if e == "loop_patch_refused"]
    assert refused and refused[0]["code"] == "conflict"
    # The brief names the digest to write against.
    assert chain.current()["digest"] in coordinator._brief(coordinator.current, [])
    good = patch({"op": "set_options", "at": "change:evolve", "merge": {"population": 3}})
    answer = action.call("commit_patch", {"message": "wider", "patch": good})
    assert answer["structure_version"] == "v0001"
    decision = coordinator.activations[-1]["decision"]
    assert decision["kind"] == "patch" and decision["version"] == answer["committed"]
    assert base.layer_link._pending_loop["kind"] == "patch"
    assert coordinator.ledger.versions("L1-lower-loop")[0].author == "L1"



def test_the_brief_names_every_kind_of_definition_a_patch_may_carry(tmp_path, monkeypatch):
    """A layer is told about script ops too: code run in its own CPU-only, offline lease."""
    from multivac_rsi.op_definitions import KINDS
    _base, coordinator, _chain = committer(tmp_path, monkeypatch)
    brief = coordinator._brief(coordinator.current, [])
    assert all(kind in brief for kind in KINDS) and "plugin script" in brief
    assert "evaluate_level" in brief and "unbilled" in brief

def test_the_cli_sends_a_patch_with_the_base_version_it_was_given(tmp_path, monkeypatch):
    from multivac_rsi import agent_cli
    sent = []
    monkeypatch.setattr(agent_cli, "_call",
                        lambda op, payload=None, timeout_s=120.0: sent.append((op, payload))
                        or {"ok": True, "result": {"committed": "x"}})
    inventory = tmp_path / ".rsi/inventory.json"
    inventory.parent.mkdir()
    inventory.write_text(json.dumps({"wider": {"ops": [{"op": "set_options", "at": "change:evolve",
                                                        "merge": {"population": 3}}]}}))
    monkeypatch.setenv("RSI_WORKDIR", str(tmp_path))
    assert agent_cli.main(["layer", "commit-patch", "-m", "wider", "--patch-from-inventory", "wider",
                           "--base-version", "sha256:abc"]) == 0
    op, payload = sent[0]
    assert op == "layer.commit_patch"
    assert payload["patch"]["base_version"] == "sha256:abc"
    assert payload["patch"]["schema_version"] == "multivac_rsi.loop_patch.v1"


# ------------------------------------------------------- what reads the record

def test_the_layered_result_and_the_run_facts_count_the_patches(tmp_path):
    from multivac_rsi.run_facts import cycle
    from tests.test_layer_structure_replacements import _sealed

    run = tmp_path / "child/run"
    run.mkdir(parents=True)
    rows = [{"ts": "2026-11-13T01:00:00Z", "event": "loop_started", "operations": ["evolve"]}]
    rows += [{"ts": "2026-11-13T01:05:00Z", "event": "loop_structure_patched", "round": r,
              "version": f"v{r - 1:04d}", "parent": f"v{r - 2:04d}", "author": "L1",
              "ops": ["set_options change:evolve"]} for r in (2, 3)]
    (run / "monitor_trajectory.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    sealed = _sealed(tmp_path, run)
    assert sealed["structure_patches"] == 2 and sealed["structure_replacements"] == 0
    facts = cycle(run)
    assert [(p["round"], p["version"], p["parent"]) for p in facts["patches"]] == [
        (2, "v0001", "v0000"), (3, "v0002", "v0001")]
    assert facts["patches"][0]["ops"] == ["set_options change:evolve"]
