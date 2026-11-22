"""Step 7: the run records show how a loop and a stack changed.

``run_facts.structure`` reads what the journals and ``loop/`` files already
hold -- every layer's structure version chain with its diff, the stack's edits
and recomputed levels, who adopted and drove whom, op definitions with their
review and script leases, refused patches, and the op table from steps.jsonl --
and both consoles show it. The fixture is shaped on v02lay-s5-20261114a: a
stack host that inserted L2 at round 1 and removed it at round 3.
"""
from __future__ import annotations

import json
from pathlib import Path

from multivac_rsi.run_facts import structure, structure_diff

V0 = {"positions": {"change": [{"name": "agent", "plugin": "layer.agent_activation", "options": {"a": 1}}],
                    "observe": [{"name": "observe", "plugin": "layer.observe_lower"}]}}
V1 = {"positions": {"change": [{"name": "agent", "plugin": "layer.agent_activation", "options": {"a": 2}}],
                    "observe": [{"name": "observe", "plugin": "layer.observe_lower"},
                                {"name": "sweep", "plugin": "script", "options": {"definition": "s@x"}}]}}


def _lines(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + "not json\n")


def _host(tmp_path):
    host = tmp_path / "host"
    _lines(host / "monitor_trajectory.jsonl", [
        {"ts": "2026-11-14T12:15:49Z", "event": "child_run_started", "child_id": "l001-081af6", "pid": 1},
        {"ts": "2026-11-14T12:28:20Z", "event": "layer_added", "round": 1, "child_id": "l002-946a35",
         "label": "L2", "above": "L1", "author": "operator", "height": 2, "version": "v0001"},
        {"ts": "2026-11-14T12:28:20Z", "event": "stack_levels_recomputed", "round": 1, "index": 3,
         "height": 2, "layers": ["L2", "L1"], "paths": ["L2", "L1"]},
        {"ts": "2026-11-14T12:30:00Z", "event": "loop_patch_refused", "round": 2, "author": "L2",
         "code": "not_allowed", "op_index": 0, "error": "L2 may edit only below itself"},
        {"ts": "2026-11-14T13:03:31Z", "event": "layer_removed", "round": 3, "child_id": "l002-946a35",
         "label": "L2", "at": "L2", "author": "operator", "height": 1, "version": "v0002"},
        {"ts": "2026-11-14T13:03:31Z", "event": "stack_levels_recomputed", "round": 3, "index": 2,
         "height": 1, "layers": ["{'key': 'l001-081af6', 'index': 1, 'level': 1}",
                                 {"key": "base", "index": 0, "level": 0}], "paths": ["L1"]}])
    _lines(host / "loop/structures/versions.jsonl", [
        {"version": "v0000", "digest": "sha256:aaa", "parent": None, "kind": "compile", "author": "config",
         "round": 0, "note": "declared"},
        {"version": "v0001", "digest": "sha256:bbb", "parent": "v0000", "kind": "stack_edit",
         "author": "operator", "round": 1, "note": "layer_added L2"}])
    (host / "loop/structures/v0000.json").write_text(json.dumps(V0))
    (host / "loop/structures/v0001.json").write_text(json.dumps(V1))
    child = host / "children/l001-081af6/run"
    _lines(child / "monitor_trajectory.jsonl", [
        {"ts": "2026-11-14T12:28:20Z", "event": "driver_transferred", "child_id": "l001-081af6",
         "from": "host", "to": "L2", "round": 1, "reason": "handoff"},
        {"ts": "2026-11-14T13:03:31Z", "event": "driver_transferred", "child_id": "l001-081af6",
         "from": "L2", "to": "host", "round": 3, "reason": "reclaimed"},
        {"ts": "2026-11-14T12:40:00Z", "event": "loop_op_defined", "round": 2, "name": "sweep",
         "ref": "sweep@sha256:" + "1" * 64, "kind": "script", "author": "L1", "new": True},
        {"ts": "2026-11-14T12:40:00Z", "event": "loop_op_reviewed", "round": 2,
         "ref": "sweep@sha256:" + "1" * 64, "rule": "opdef-path-scan", "flags": []},
        {"ts": "2026-11-14T12:40:01Z", "event": "loop_structure_patched", "round": 2, "version": "v0001",
         "author": "L1", "ops": ["define_op sweep", "insert_op observe:sweep"]}])
    _lines(child / "loop/script_leases.jsonl", [
        {"round": 2, "definition": "sweep@sha256:" + "1" * 64, "lease_id": "lease-000000000001",
         "role": "env", "cpu": 2, "gpu": 0, "network": "none", "mounts": [], "phases": 2,
         "exit_codes": [0, 0], "ok": True}])
    _lines(child / "loop/steps.jsonl", [
        {"step": "round/2/observe/1", "operation": "sweep", "plugin": "script",
         "definition": "sweep@sha256:" + "1" * 64, "structure_version": "v0001", "options_digest": "ab12cd34"},
        {"step": "round/2/observe/0", "operation": "observe"}])
    _lines(host / "children/l002-946a35/run/monitor_trajectory.jsonl", [
        {"ts": "2026-11-14T12:28:51Z", "event": "child_adopted", "child_id": "l001-081af6",
         "owner": "host", "adopter": "L2", "pid": 2}])
    return host


def test_the_diff_between_two_versions_names_what_moved():
    assert structure_diff(V0, V1) == [
        {"position": "change", "change": "options", "operation": "agent"},
        {"position": "observe", "change": "added", "operation": "sweep", "plugin": "script"}]
    assert structure_diff(V1, V0)[-1] == {"position": "observe", "change": "removed",
                                          "operation": "sweep", "plugin": "script"}


def test_the_records_replay_a_stack_host_run(tmp_path):
    facts = structure(_host(tmp_path))
    (host_layer,) = [layer for layer in facts["layers"] if layer["run"] == "(this run)"]
    assert [(v["version"], v["kind"], v["parent"]) for v in host_layer["versions"]] == [
        ("v0000", "compile", ""), ("v0001", "stack_edit", "v0000")]
    assert host_layer["versions"][1]["diff"][1]["operation"] == "sweep"
    assert [(e["round"], e["op"], e["label"], e["version"], e["author"]) for e in facts["stack_edits"]] == [
        (1, "insert", "L2", "v0001", "operator"), (3, "remove", "L2", "v0002", "operator")]
    assert [(t["round"], t["height"], t["layers"]) for t in facts["topology"]] == [
        (1, 2, ["L2", "L1"]), (3, 1, ["L1 l001-081af6", "L0 base"])]
    assert [(d["event"], d["run"], d.get("from"), d.get("to"), d.get("reason"), d.get("adopter"))
            for d in facts["drivers"]] == [
        ("driver_transferred", "l001-081af6", "host", "L2", "handoff", None),
        ("child_adopted", "l002-946a35", None, None, None, "L2"),
        ("driver_transferred", "l001-081af6", "L2", "host", "reclaimed", None)]
    assert [(r["round"], r["code"], r["author"]) for r in facts["refused"]] == [(2, "not_allowed", "L2")]
    (defined,) = facts["definitions"]
    assert defined["kind"] == "script" and defined["flags"] == [] and defined["run"] == "l001-081af6"
    (lease,) = facts["script_leases"]
    assert lease["cpu"] == 2 and lease["gpu"] == 0 and lease["mounts"] == [] and lease["network"] == "none"
    (op,) = facts["operations"]
    assert (op["round"], op["position"], op["plugin"], op["structure_version"], op["options_digest"]) == (
        2, "observe", "script", "v0001", "ab12cd34")
    assert op["definition"].startswith("sweep@sha256:")
    assert facts["patches"][0]["ops"] == ["define_op sweep", "insert_op observe:sweep"]
    assert facts["flagged"] == []


def test_a_flagged_definition_or_an_oversized_lease_is_surfaced(tmp_path):
    host = _host(tmp_path)
    child = host / "children/l001-081af6/run"
    with (child / "monitor_trajectory.jsonl").open("a") as stream:
        stream.write(json.dumps({"event": "loop_op_reviewed", "ref": "sweep@sha256:" + "1" * 64,
                                 "flags": [{"rule": "opdef-path-scan", "names": "checker"}]}) + "\n")
    with (child / "loop/script_leases.jsonl").open("a") as stream:
        stream.write(json.dumps({"definition": "x", "cpu": 8, "gpu": 0, "mounts": []}) + "\n")
    flagged = structure(host)["flagged"]
    assert len(flagged) == 2 and flagged[0]["flags"][0]["names"] == "checker" and flagged[1]["cpu"] == 8


def test_a_run_with_no_loop_records_has_empty_sections(tmp_path):
    (tmp_path / "plain").mkdir()
    facts = structure(tmp_path / "plain")
    assert facts["layers"] == [] and facts["stack_edits"] == [] and facts["drivers"] == []
    assert facts["flagged"] == []


def test_the_steps_rows_carry_an_options_digest(tmp_path, monkeypatch):
    from tests.test_loop_patch import run_with_releases
    config, run = run_with_releases(tmp_path, monkeypatch, {}, rounds=1)
    run(config)
    rows = [json.loads(line) for line in (config.run_dir / "loop/steps.jsonl").read_text().splitlines()]
    planned = [row for row in rows if row.get("plugin")]
    assert planned and all(len(row["options_digest"]) == 16 for row in planned)
