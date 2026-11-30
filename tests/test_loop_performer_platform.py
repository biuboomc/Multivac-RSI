from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi import activity, run_facts
from multivac_rsi.loop_structure import (
    FRAMEWORK_OWNED_POSITION,
    LoopStructure,
    LoopStructureError,
    Operation,
    Performer,
    Position,
    Step,
    is_platform_performer,
    parse_declared_loop,
)
from multivac_rsi.run_config import run_from_config
from test_loop_host import AGENT_REPORT, PROBE_LEVEL, setup_config, total


def test_performer_platform_enum_and_fail_closed_rules():
    assert Performer.PLATFORM.value == "platform"
    assert is_platform_performer("platform") is True
    assert is_platform_performer("framework") is True
    assert is_platform_performer(Performer.PLATFORM) is True
    assert is_platform_performer("agent") is False

    # Performer.PLATFORM forbids plugin and newloop
    with pytest.raises(LoopStructureError, match="platform"):
        Operation(name="eval", performer=Performer.PLATFORM, plugin="foo")

    inner = LoopStructure.all_free()
    with pytest.raises(LoopStructureError, match="platform"):
        Operation(name="eval", performer=Performer.PLATFORM, newloop=inner)

    # Users cannot declare performer="platform" in positions operation lists
    with pytest.raises(LoopStructureError, match="platform"):
        Operation.from_dict({"name": "eval", "performer": "platform"})

    with pytest.raises(LoopStructureError, match="platform"):
        parse_declared_loop({
            "positions": total({"change": [{"name": "eval", "performer": "platform"}]})
        })

    # Cannot declare {"performer": "platform"} position shorthand either
    with pytest.raises(LoopStructureError):
        parse_declared_loop({
            "positions": total({"experiment": {"performer": "platform"}})
        })

    # Step with Performer.PLATFORM is valid and serializes "platform"
    step = Step(round=1, position=FRAMEWORK_OWNED_POSITION, index=1, operation="evaluate", performer=Performer.PLATFORM)
    assert step.to_dict()["performer"] == "platform"


def test_loop_host_emits_platform_performer_and_avoids_step_id_collision_on_coarse_op(tmp_path, monkeypatch):
    coarse_ops = """
def evolve(call):
    workspace = call["workspace"]
    (workspace / "coarse.txt").write_text("coarse-cand", encoding="utf-8")
    return {
        "population": {"ok": True},
        "candidate": "coarse.txt",
        "probes": {"ok": True},
        "selection": {"winner": "coarse.txt"},
    }
"""
    from multivac_rsi.run_config import RunConfig
    path, raw = setup_config(tmp_path)
    (tmp_path / "package" / "coarse_ops.py").write_text(coarse_ops, encoding="utf-8")
    raw["invocation_levels"] = [dict(PROBE_LEVEL)]
    raw["loop"] = {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "positions": {
            "observe->change": {"nobody": "coarse"},
            "change": [{
                "name": "evolve",
                "plugin": "evolve = package:coarse_ops.py:evolve",
                "outputs": ["population", "candidate", "probes", "selection"],
                "covers": {
                    "observe": ["population"],
                    "change": ["candidate", "selection"],
                    "experiment": ["probes"],
                },
            }],
            "change->experiment": {"nobody": "coarse"},
            "experiment->observe": {"nobody": "coarse"},
        },
    }
    path.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {})
    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", lambda host, spec: dict(AGENT_REPORT))
    config = RunConfig.load(path)

    report = run_from_config(config)
    assert {k: report.get(k) for k in AGENT_REPORT} == AGENT_REPORT

    rows = [
        json.loads(line)
        for line in (config.run_dir / "loop/steps.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    platform_rows = [row for row in rows if row.get("performer") == "platform"]
    assert len(platform_rows) == 1
    # Coarse op covered experiment -> round/1/experiment/0 was credited to coarse op, so platform gate step is index 1
    assert platform_rows[0]["step"] == "round/1/experiment/1"
    assert "note" not in platform_rows[0]

    # Step IDs in steps.jsonl and satisfied credits must not collide
    coarse_row = next(row for row in rows if row.get("operation") == "evolve")
    credited_ids = {c["step"] for c in coarse_row["satisfied"]}
    assert "round/1/experiment/0" in credited_ids
    assert platform_rows[0]["step"] not in credited_ids


def test_readers_accept_both_legacy_framework_and_new_platform_logs(tmp_path):
    for label in ("framework", "platform"):
        run = tmp_path / f"run_{label}"
        (run / "loop").mkdir(parents=True)
        (run / "monitor_trajectory.jsonl").write_text(
            "\n".join([
                json.dumps({"ts": "2026-11-15T10:33:48Z", "event": "loop_started", "operations": ["propose"]}),
                json.dumps({"ts": "2026-11-15T10:33:49Z", "event": "loop_step_started", "step": "round/1/change/0",
                            "operation": "propose", "position": "change", "performer": "agent"}),
                json.dumps({"ts": "2026-11-15T10:34:00Z", "event": "loop_framework_evaluation",
                            "step": "round/1/experiment/0", "ok": True, "attempt_id": "att-1"}),
            ]) + "\n",
            encoding="utf-8",
        )
        (run / "loop/steps.jsonl").write_text(
            "\n".join([
                json.dumps({"step": "round/1/change/0", "operation": "propose", "position": "change",
                            "performer": "agent", "seconds": 4.0}),
                json.dumps({"step": "round/1/experiment/0", "operation": "evaluate", "position": "experiment",
                            "performer": label, "seconds": 6.0, "attempt_id": "att-1"}),
            ]) + "\n",
            encoding="utf-8",
        )
        ans = activity.read_run(run)
        steps = [r for r in ans["rows"] if r["kind"] == activity.LOOP_STEP]
        assert len(steps) == 2
        assert steps[1]["duration_s"] == 6.0
        cyc = run_facts.cycle(run)
        assert cyc["configured"] is True
        assert cyc["laps_seen"] == 1


def test_loop_structure_direct_construction_forbids_platform_performer():
    from multivac_rsi.loop_structure import LoopStructure, LoopStructureError, Operation, Performer, Position

    with pytest.raises(LoopStructureError, match="platform"):
        LoopStructure(
            operations={
                Position.OBSERVE: (Operation(name="hack", performer=Performer.PLATFORM),),
            }
        )


def test_multi_op_experiment_step_id_allocation_avoids_collisions(tmp_path, monkeypatch):
    from multivac_rsi.loop_host import _allocate_platform_step_id
    from multivac_rsi.run_config import RunConfig

    # 1. Direct helper test: 0 and 1 credited -> first platform step gets 2, second in same lap gets 3
    structure = parse_declared_loop({
        "positions": total({
            "change": [{"name": "propose", "plugin": "propose = package:multi_ops.py:propose", "outputs": ["candidate"]}],
            "experiment": [
                {"name": "exp_a", "plugin": "exp_a = package:multi_ops.py:exp_a", "inputs": ["candidate"], "outputs": ["a_out"]},
                {"name": "exp_b", "plugin": "exp_b = package:multi_ops.py:exp_b", "inputs": ["candidate"], "outputs": ["b_out"]},
            ],
        })
    })
    credited = {"round/1/experiment/0", "round/1/experiment/1"}
    first_id = _allocate_platform_step_id(1, structure, credited)
    assert first_id == "round/1/experiment/2"
    second_id = _allocate_platform_step_id(1, structure, credited)
    assert second_id == "round/1/experiment/3"

    # 2. End-to-end run_from_config with 2 ops at Position.EXPERIMENT -> platform step gets round/1/experiment/2
    multi_ops = """
def propose(call):
    (call["workspace"] / "multi.txt").write_text("multi-cand", encoding="utf-8")
    return {"candidate": "multi.txt"}

def exp_a(call):
    return {"a_out": True}

def exp_b(call):
    return {"b_out": True}
"""
    path, raw = setup_config(tmp_path)
    (tmp_path / "package" / "multi_ops.py").write_text(multi_ops, encoding="utf-8")
    raw["invocation_levels"] = [dict(PROBE_LEVEL)]
    raw["loop"] = {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "positions": {
            "observe": {"nobody": "stateless"},
            "observe->change": {"nobody": "none"},
            "change": [{"name": "propose", "plugin": "propose = package:multi_ops.py:propose", "outputs": ["candidate"]}],
            "change->experiment": {"nobody": "none"},
            "experiment": [
                {"name": "exp_a", "plugin": "exp_a = package:multi_ops.py:exp_a", "inputs": ["candidate"], "outputs": ["a_out"]},
                {"name": "exp_b", "plugin": "exp_b = package:multi_ops.py:exp_b", "inputs": ["candidate"], "outputs": ["b_out"]},
            ],
            "experiment->observe": {"nobody": "none"},
        },
    }
    path.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {})
    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", lambda host, spec: dict(AGENT_REPORT))
    config = RunConfig.load(path)

    report = run_from_config(config)
    assert {k: report.get(k) for k in AGENT_REPORT} == AGENT_REPORT

    rows = [
        json.loads(line)
        for line in (config.run_dir / "loop/steps.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    step_ids = [row["step"] for row in rows]
    assert len(step_ids) == len(set(step_ids))
    platform_rows = [row for row in rows if row.get("performer") == "platform"]
    assert len(platform_rows) == 1
    assert platform_rows[0]["step"] == "round/1/experiment/2"
    exp_rows = [row for row in rows if row.get("position") == "experiment" and row.get("performer") != "platform"]
    assert [row["step"] for row in exp_rows] == ["round/1/experiment/0", "round/1/experiment/1"]
