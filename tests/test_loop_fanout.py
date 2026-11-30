"""Red-first tests for Operation.fanout > 1 parallel branch execution and concurrency safety."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from multivac_rsi import activity, run_facts
from multivac_rsi.agent import _MeteredLLM
from multivac_rsi.budget import Budget, Ledger
from multivac_rsi.spec import BudgetSpec
from multivac_rsi.improvement_object import ObjectDeclaration, ObjectKind, ObjectPart, PartRole, VersionLedger
from multivac_rsi.loop_operations import part_edit
from multivac_rsi.loop_runner import LoopRunError, LoopRunner, RESERVED_CALL_KEYS
from multivac_rsi.loop_structure import (
    LoopStructure,
    LoopStructureError,
    Operation,
    Performer,
    Placement,
    Position,
    Step,
    newloop_operation,
    parse_declared_loop,
)
from multivac_rsi.run_config import run_from_config
from test_loop_host import AGENT_REPORT, launch_config, total


def op(name: str, **kwargs) -> Operation:
    kwargs.setdefault("plugin", name)
    return Operation(name=name, **kwargs)


def test_max_fanout_bounds_and_step_sibling_coordinate():
    from multivac_rsi.loop_structure import MAX_FANOUT

    assert MAX_FANOUT == 32
    assert op("m", fanout=MAX_FANOUT).fanout == MAX_FANOUT
    for bad in (0, -1, True, MAX_FANOUT + 1):
        with pytest.raises(LoopStructureError, match="fanout"):
            op("m", fanout=bad)
    with pytest.raises(LoopStructureError, match="fanout"):
        Operation.from_dict({"name": "m", "plugin": "pkg:m", "fanout": MAX_FANOUT + 1})
    with pytest.raises(LoopStructureError, match="fanout"):
        Operation.from_dict({"name": "m", "plugin": "pkg:m", "fanout": 0})

    plain = Step(round=2, position=Position.CHANGE, index=0, operation="m", performer=Performer.PLUGIN)
    assert plain.id == "round/2/change/0"
    assert "sibling" not in plain.to_dict()

    branch = Step(round=2, position=Position.CHANGE, index=0, operation="m",
                  performer=Performer.PLUGIN, sibling=3)
    assert branch.id == "round/2/change/0/branch/3"
    assert branch.to_dict()["sibling"] == 3
    assert activity.place(branch.id) == {"round": 2, "position": "change", "index": 0, "nested": 0}
    assert run_facts._place(branch.id) == (2, Position.CHANGE, 0, 0)

    nested_branch = Step(round=1, position=Position.OBSERVE, index=1, operation="o",
                         performer=Performer.PLUGIN, path=branch.id)
    assert nested_branch.id == "round/2/change/0/branch/3/round/1/observe/1"
    assert activity.place(nested_branch.id) == {"round": 1, "position": "observe", "index": 1, "nested": 1}
    assert run_facts._place(nested_branch.id) == (1, Position.OBSERVE, 1, 1)

    for bad_sib in (-1, True):
        with pytest.raises(LoopStructureError, match="sibling"):
            Step(round=1, position=Position.CHANGE, sibling=bad_sib)


def test_fanout_executes_concurrently_and_fans_in_deterministically():
    barrier = threading.Barrier(4, timeout=3.0)
    seen_calls = []
    lock = threading.Lock()

    def mutate(call):
        assert set(RESERVED_CALL_KEYS) <= set(call)
        k = call['branch']
        assert call["fanout"] == 4
        assert call["step"] == f"round/1/change/0/branch/{k}"
        barrier.wait()
        # Finish in reverse order to prove fan-in preserves branch order 0..3.
        time.sleep(0.03 * (3 - k))
        with lock:
            seen_calls.append(k)
        return {"candidate": f"cand-{k}.txt"}

    def select_best(call):
        cands = call["inputs"]["candidate"]
        assert cands == ["cand-0.txt", "cand-1.txt", "cand-2.txt", "cand-3.txt"]
        return {"chosen": cands[0]}

    structure = LoopStructure(operations={
        Position.CHANGE: (op("mutate", outputs=("candidate",), fanout=4),),
        Position.EXPERIMENT_TO_OBSERVE: (op("pick", inputs=("candidate",), outputs=("chosen",)),),
    })
    lap = LoopRunner(structure, operations={"mutate": mutate, "pick": select_best}).lap(1)
    assert len(seen_calls) == 4
    assert [s.step.id for s in lap.steps] == [
        "round/1/change/0/branch/0",
        "round/1/change/0/branch/1",
        "round/1/change/0/branch/2",
        "round/1/change/0/branch/3",
        "round/1/experiment->observe/0",
    ]
    assert lap.carried["candidate"] == ["cand-0.txt", "cand-1.txt", "cand-2.txt", "cand-3.txt"]
    assert lap.carried["chosen"] == "cand-0.txt"


def test_fanout_refuses_agent_human_and_process_performers():
    agent_s = LoopStructure(operations={
        Position.CHANGE: (Operation(name="a", performer=Performer.AGENT, fanout=2),)})
    with pytest.raises(LoopRunError, match="fanout"):
        LoopRunner(agent_s, operations={}).lap(1)

    human_s = LoopStructure(operations={
        Position.CHANGE: (Operation(name="h", performer=Performer.HUMAN, fanout=2),)})
    with pytest.raises(LoopRunError, match="fanout"):
        LoopRunner(human_s, operations={}).lap(1)

    proc_s = LoopStructure(operations={
        Position.CHANGE: (newloop_operation("p", LoopStructure.empty(), outputs=("x",),
                                            fanout=2, placement=Placement.PROCESS),)})
    with pytest.raises(LoopRunError, match="fanout"):
        LoopRunner(proc_s, operations={}).lap(1)


def test_fanout_drains_all_futures_raises_lowest_branch_error_without_partial_pool():
    finished = []
    lock = threading.Lock()

    def flaky(call):
        k = call['branch']
        if k == 2:
            raise ValueError("branch 2 failed fast")
        if k == 1:
            time.sleep(0.05)
            raise RuntimeError("branch 1 failed later")
        time.sleep(0.08)
        with lock:
            finished.append(k)
        return {"candidate": f"cand-{k}.txt"}

    structure = LoopStructure(operations={
        Position.CHANGE: (op("flaky", outputs=("candidate",), fanout=4),),
    })
    pool_seed = {"existing": "keep"}
    runner = LoopRunner(structure, operations={"flaky": flaky})
    with pytest.raises(RuntimeError, match="branch 1 failed later"):
        runner.lap(1, carried=pool_seed)
    # All non-failing futures must have drained before raising.
    assert sorted(finished) == [0, 3]
    assert pool_seed == {"existing": "keep"}


def test_fanout_inline_newloop_concurrent_branches():
    inner = LoopStructure(operations={
        Position.CHANGE: (op("step_a", outputs=("x",)),),
    })
    outer = LoopStructure(operations={
        Position.CHANGE: (newloop_operation("sub", inner, outputs=("x",), fanout=2),),
    })
    barrier = threading.Barrier(2, timeout=3.0)

    def step_a(call):
        barrier.wait()
        return {"x": call["step"]}

    lap = LoopRunner(outer, operations={"step_a": step_a}).lap(1)
    assert [s.step.id for s in lap.steps] == [
        "round/1/change/0/branch/0",
        "round/1/change/0/branch/1",
    ]
    assert lap.carried["x"] == [
        "round/1/change/0/branch/0/round/1/change/0",
        "round/1/change/0/branch/1/round/1/change/0",
    ]


def test_concurrency_hardening_metered_llm_and_version_ledger_and_part_edit(tmp_path):
    class SlowInnerLLM:
        def __init__(self):
            self._local = threading.local()

        def complete(self, prompt, *, system=None, max_tokens=100):
            if "A" in prompt:
                time.sleep(0.04)
                self._local.reply = {"finish_reason": "stop", "completion_tokens": 11}
                return "ans-A"
            self._local.reply = {"finish_reason": "length", "completion_tokens": 22}
            return "ans-B"

        def last_reply(self):
            return getattr(self._local, "reply", None)

    budget = Budget(BudgetSpec(wall_s=60.0, gpu_s=0.0, llm_tokens=10000), Ledger(tmp_path / "ledger.jsonl"))
    llm = _MeteredLLM(SlowInnerLLM(), budget)
    results = {}
    barrier = threading.Barrier(2, timeout=3.0)

    def call_llm(label):
        barrier.wait()
        out = llm.complete(label)
        time.sleep(0.03 if label == "B" else 0.0)
        results[label] = (out, llm.last_reply())

    t1 = threading.Thread(target=call_llm, args=("A",))
    t2 = threading.Thread(target=call_llm, args=("B",))
    t1.start(); t2.start(); t1.join(); t2.join()
    assert results["A"][0] == "ans-A" and results["A"][1]["completion_tokens"] == 11
    assert results["B"][0] == "ans-B" and results["B"][1]["completion_tokens"] == 22

    # VersionLedger concurrent reads/writes and explicit base parent under fanout
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "solver.py").write_text("base", encoding="utf-8")
    decl = ObjectDeclaration(object_id="solver", kind=ObjectKind.HARNESS,
                             parts=(ObjectPart(name="code", role=PartRole.SOLVER, location="solver.py", mutable=True),))
    ledger = VersionLedger(tmp_path / "versions")
    v0 = ledger.add(decl, decl.scan(ws), produced_by="round/0/observe/0")

    def branch_edit(call):
        target = ws / f"b{call['branch']}.py"
        target.write_text(f"v-{call['branch']}", encoding="utf-8")
        # Even without passing parent=, fanout sibling commits share v0 as base parent!
        ver = call["ledger"].add(decl, decl.scan(ws), produced_by=call["step"])
        # Concurrent reads under lock
        assert any(v.version_id == ver.version_id for v in call["ledger"].versions())
        assert call["ledger"].get(ver.version_id).parent == v0.version_id
        # part_edit.remember_staged thread-safe
        fresh = part_edit.remember_staged(call, f"digest-{call['branch']}")
        assert fresh is True
        return {"candidate": f"b{call['branch']}.py"}

    structure = LoopStructure(operations={
        Position.CHANGE: (op("bedit", outputs=("candidate",), fanout=3),),
    })
    state = {}
    LoopRunner(structure, operations={"bedit": branch_edit},
               services={"ledger": ledger, "state": state}).lap(1)
    assert len(state[part_edit.STAGED_DIGESTS]) == 3
    all_v = ledger.versions("solver")
    assert len(all_v) == 4
    assert all(v.parent == v0.version_id for v in all_v[1:])


def test_configured_loop_fanout_evaluates_siblings_and_deposits_ordered_gates(tmp_path, monkeypatch):
    ops_code = """
def gen_branch(call):
    k = call['branch']
    name = f"cand-{k}.txt"
    (call["workspace"] / name).write_text(f"variant {k}", encoding="utf-8")
    return {"candidate": name}

def observe_gates(call):
    gates = call["inputs"]["gate"]
    assert isinstance(gates, list) and len(gates) == 3
    return {"verdicts": [bool(g.get("accepted")) for g in gates]}
"""
    config = launch_config(tmp_path, monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "rounds": 1,
        "available": ["gate"],
        "positions": total({
            "change": [{"name": "gen_branch", "plugin": "gen_branch = package:ops.py:gen_branch",
                        "outputs": ["candidate"], "fanout": 3}],
            "experiment->observe": [{"name": "observe_gates",
                                     "plugin": "observe_gates = package:ops.py:observe_gates",
                                     "inputs": ["gate"], "outputs": ["verdicts"]}],
        }),
    }})
    (tmp_path / "package" / "ops.py").write_text(ops_code, encoding="utf-8")
    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", lambda host, spec: dict(AGENT_REPORT))
    report = run_from_config(config)
    assert report["ok"] is True
    assert report["loop"]["rounds_run"] == 1
    steps = [json.loads(line) for line in
             (config.run_dir / "loop/steps.jsonl").read_text(encoding="utf-8").splitlines()]
    plat_steps = [row["step"] for row in steps if row.get("performer") == "platform"]
    assert plat_steps == [
        "round/1/experiment/0/branch/0",
        "round/1/experiment/0/branch/1",
        "round/1/experiment/0/branch/2",
    ]
    assert len(list((config.run_dir / "heval/evaluation_runs").iterdir())) == 3


def test_configured_loop_fanout_with_change_to_experiment_guard(tmp_path, monkeypatch):
    ops_code = """
def gen_branch(call):
    k = call['branch']
    name = f"cand-{k}.txt"
    (call["workspace"] / name).write_text(f"guard-variant {k}", encoding="utf-8")
    return {"candidate": name}

def guard(call):
    cands = call["inputs"]["candidate"]
    assert isinstance(cands, list) and len(cands) == 2
    return {"validation": {"ok": True, "checked": len(cands)}}

def observe_gates(call):
    gates = call["inputs"]["gate"]
    assert isinstance(gates, list) and len(gates) == 2
    return {"verdicts": [g["attempt_id"] for g in gates]}
"""
    config = launch_config(tmp_path, monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "rounds": 1,
        "available": ["gate"],
        "positions": total({
            "change": [{"name": "gen_branch", "plugin": "gen_branch = package:ops.py:gen_branch",
                        "outputs": ["candidate"], "fanout": 2}],
            "change->experiment": [{"name": "guard", "plugin": "guard = package:ops.py:guard",
                                    "inputs": ["candidate"], "outputs": ["validation"]}],
            "experiment->observe": [{"name": "observe_gates",
                                     "plugin": "observe_gates = package:ops.py:observe_gates",
                                     "inputs": ["gate"], "outputs": ["verdicts"]}],
        }),
    }})
    (tmp_path / "package" / "ops.py").write_text(ops_code, encoding="utf-8")
    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", lambda host, spec: dict(AGENT_REPORT))
    report = run_from_config(config)
    assert report["ok"] is True
    steps = [json.loads(line) for line in
             (config.run_dir / "loop/steps.jsonl").read_text(encoding="utf-8").splitlines()]
    plat_steps = [row["step"] for row in steps if row.get("performer") == "platform"]
    assert plat_steps == [
        "round/1/experiment/0/branch/0",
        "round/1/experiment/0/branch/1",
    ]


def test_fanout_newloop_concurrent_inner_stage_candidate_branch_scoped_and_nested(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    src_dir = tmp_path / "src_part"
    src_dir.mkdir()
    (src_dir / "solver.py").write_text("base", encoding="utf-8")

    inner = LoopStructure(operations={
        Position.CHANGE: (op("inner_stage", outputs=("candidate",)),),
    })
    outer = LoopStructure(operations={
        Position.CHANGE: (newloop_operation("sub", inner, outputs=("candidate",), fanout=2),),
    })
    barrier = threading.Barrier(2, timeout=3.0)

    def inner_stage(call):
        barrier.wait()
        k = call["branch"]
        rel = part_edit.stage_candidate(call, src_dir, "solver.py", f"code-{k}", "cand.dir")
        return {"candidate": rel}

    lap = LoopRunner(
        outer,
        operations={"inner_stage": inner_stage},
        services={"workspace": ws},
    ).lap(1)
    assert lap.carried["candidate"] == ["branch-0/cand.dir", "branch-1/cand.dir"]
    assert (ws / "branch-0/cand.dir/solver.py").read_text(encoding="utf-8") == "code-0"
    assert (ws / "branch-1/cand.dir/solver.py").read_text(encoding="utf-8") == "code-1"

    nested_rel = part_edit.stage_candidate(
        {"workspace": ws, "step": "round/1/change/0/branch/1/round/1/change/0/branch/2", "branch": 2},
        src_dir, "solver.py", "nested-1-2", "cand.dir",
    )
    assert nested_rel == "branch-1-2/cand.dir"
    assert (ws / "branch-1-2/cand.dir/solver.py").read_text(encoding="utf-8") == "nested-1-2"
    assert (ws / "branch-1/cand.dir/solver.py").read_text(encoding="utf-8") == "code-1"


def test_configured_loop_fanout_with_fanned_out_guard_evaluates_all_siblings(tmp_path, monkeypatch):
    ops_code = """
def gen_branch(call):
    k = call['branch']
    name = f"cand-{k}.txt"
    (call["workspace"] / name).write_text(f"fanned-guard-variant {k}", encoding="utf-8")
    return {"candidate": name}

def guard_branch(call):
    k = call['branch']
    cands = call["inputs"]["candidate"]
    assert isinstance(cands, list) and len(cands) == 2
    return {"validation": {"ok": True, "branch": k}}

def observe_gates(call):
    gates = call["inputs"]["gate"]
    assert isinstance(gates, list) and len(gates) == 2
    return {"verdicts": [g["attempt_id"] for g in gates]}
"""
    config = launch_config(tmp_path, monkeypatch, {"loop": {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "rounds": 1,
        "available": ["gate"],
        "positions": total({
            "change": [{"name": "gen_branch", "plugin": "gen_branch = package:ops.py:gen_branch",
                        "outputs": ["candidate"], "fanout": 2}],
            "change->experiment": [{"name": "guard_branch", "plugin": "guard_branch = package:ops.py:guard_branch",
                                    "inputs": ["candidate"], "outputs": ["validation"], "fanout": 2}],
            "experiment->observe": [{"name": "observe_gates",
                                     "plugin": "observe_gates = package:ops.py:observe_gates",
                                     "inputs": ["gate"], "outputs": ["verdicts"]}],
        }),
    }})
    (tmp_path / "package" / "ops.py").write_text(ops_code, encoding="utf-8")
    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", lambda host, spec: dict(AGENT_REPORT))
    report = run_from_config(config)
    assert report["ok"] is True
    steps = [json.loads(line) for line in
             (config.run_dir / "loop/steps.jsonl").read_text(encoding="utf-8").splitlines()]
    plat_steps = [row["step"] for row in steps if row.get("performer") == "platform"]
    assert plat_steps == [
        "round/1/experiment/0/branch/0",
        "round/1/experiment/0/branch/1",
    ]
    assert len(list((config.run_dir / "heval/evaluation_runs").iterdir())) == 2


def test_fanout_one_of_n_after_step_output_remains_list():
    structure = LoopStructure(operations={
        Position.CHANGE: (op("noop", outputs=(), fanout=3),),
    })

    def after(outcome):
        if outcome.step.sibling == 1:
            return {"gate": "only-branch-1"}
        return None

    lap = LoopRunner(structure, operations={"noop": lambda call: {}}, after_step=after).lap(1)
    assert lap.carried["gate"] == ["only-branch-1"]


def test_base_parent_ledger_chains_second_commit_within_same_branch(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "solver.py").write_text("base", encoding="utf-8")
    decl = ObjectDeclaration(
        object_id="solver",
        kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="code", role=PartRole.SOLVER, location="solver.py", mutable=True),),
    )
    ledger = VersionLedger(tmp_path / "versions")
    v0 = ledger.add(decl, decl.scan(ws), produced_by="round/0/observe/0")
    barrier = threading.Barrier(2, timeout=3.0)

    def double_commit(call):
        k = call["branch"]
        barrier.wait()
        first = call["ledger"].add(decl, decl.scan(ws), produced_by=call["step"], note=f"first-{k}")
        barrier.wait()
        second = call["ledger"].add(decl, decl.scan(ws), produced_by=call["step"], note=f"second-{k}")
        return {"pair": (first.version_id, second.version_id)}

    structure = LoopStructure(operations={
        Position.CHANGE: (op("dcommit", outputs=("pair",), fanout=2),),
    })
    lap = LoopRunner(structure, operations={"dcommit": double_commit}, services={"ledger": ledger}).lap(1)
    for first_id, second_id in lap.carried["pair"]:
        assert ledger.get(first_id).parent == v0.version_id
        assert ledger.get(second_id).parent == first_id
