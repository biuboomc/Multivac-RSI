"""Red-first tests for --resume on configured and mixed-mode loops."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil

import pytest

from multivac_rsi.run_config import RunConfig, run_from_config
from multivac_rsi.run_resume import RunResume
from test_loop_host import AGENT_REPORT, OPS, launch_config, total
from test_loop_session import agent_change, fake_session, write_candidate
from test_run_resume import frozen


def test_lossless_state_codec_and_fail_closed_validation():
    from multivac_rsi.loop_host import decode_loop_state, encode_loop_state

    sample = {
        "staged_digests": {"abc", "def"},
        "workspace": Path("/tmp/ws/sub"),
        "pair": ("a", 2, (3, 4)),
        "pool": [{"score": 1.25, "tags": {"x", "y"}, "meta": (1, Path("rel/f.py"))}],
    }
    encoded = encode_loop_state(sample)
    raw = json.dumps(encoded)
    decoded = decode_loop_state(json.loads(raw))
    assert decoded == sample
    assert isinstance(decoded["staged_digests"], set)
    assert isinstance(decoded["workspace"], Path)
    assert isinstance(decoded["pair"], tuple)
    assert isinstance(decoded["pool"][0]["tags"], set)
    assert isinstance(decoded["pool"][0]["meta"], tuple)
    assert isinstance(decoded["pool"][0]["meta"][1], Path)

    with pytest.raises((TypeError, ValueError)):
        encode_loop_state({"bad": object()})


def test_run_resume_validate_does_not_require_dsh_checkpoint_for_pure_configured_loop(
        tmp_path, monkeypatch):
    config, resume = frozen(tmp_path, monkeypatch)
    (tmp_path / "package" / "ops.py").write_text(OPS, encoding="utf-8")
    loop_cfg = {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "rounds": 3,
        "positions": total({"change": [{"name": "vary", "plugin": "vary = package:ops.py:vary",
                                        "outputs": ["candidate"]}]}),
    }
    config = replace(config, loop=loop_cfg)
    (config.run_dir / "control/run_config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
    # Remove worker report and DSH checkpoint — purely configured loop interrupted mid-loop!
    (config.run_dir / "agent_process/report.json").unlink()
    loop_dir = config.run_dir / "loop"
    loop_dir.mkdir(exist_ok=True)
    (loop_dir / "checkpoint.json").write_text(json.dumps({"schema_version": "multivac_rsi.loop_checkpoint.v1"}),
                                             encoding="utf-8")
    pure_resume = RunResume(checkpoint=None, workspace=resume.workspace, runtime_source_root=None)
    validated = pure_resume.validate(config)
    assert validated["mode"] == "configured_loop"
    assert validated["worker_continuation"] is False


def test_run_resume_validate_still_requires_worker_checkpoint_for_mixed_mode(tmp_path, monkeypatch):
    config, resume = frozen(tmp_path, monkeypatch)
    (tmp_path / "package" / "ops.py").write_text(OPS, encoding="utf-8")
    loop_cfg = {
        "schema_version": "multivac_rsi.loop_structure.v1",
        "rounds": 2,
        "positions": total({"change": [agent_change()]}),
    }
    config = replace(config, loop=loop_cfg)
    (config.run_dir / "control/run_config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
    (config.run_dir / "agent_process/report.json").unlink()
    with pytest.raises((FileNotFoundError, ValueError)):
        resume.validate(config)


def test_configured_loop_resume_continues_from_checkpoint_without_replaying_completed_laps(
        tmp_path, monkeypatch):
    ops_code = OPS + """
def track_step(call):
    state = call["state"]
    seen = set(state.get("seen_rounds") or set())
    seen.add(call["round"])
    state["seen_rounds"] = seen
    state["last_path"] = call["workspace"] / f"round-{call['round']}.txt"
    if call["round"] == 2 and not (call["workspace"] / "resumed_marker").exists():
        (call["workspace"] / "resumed_marker").write_text("once", encoding="utf-8")
        raise RuntimeError("simulated crash in round 2")
    return {"verdict": f"ok-{call['round']}"}

def select_last(call):
    assert [lap["round"] for lap in call["laps"]] == [1, 2, 3]
    gate = call["laps"][-1]["carried"]["gate"]
    return {"attempt_id": gate["attempt_id"]}
"""
    config = launch_config(tmp_path, monkeypatch, {
        "loop": {
            "schema_version": "multivac_rsi.loop_structure.v1",
            "rounds": 3,
            "available": ["gate"],
            "selection": {"name": "select_last", "plugin": "select_last = package:ops.py:select_last"},
            "positions": total({
                "change": [{"name": "vary", "plugin": "vary = package:ops.py:vary",
                            "outputs": ["candidate"]}],
                "experiment->observe": [{"name": "track_step",
                                         "plugin": "track_step = package:ops.py:track_step",
                                         "inputs": ["gate"], "outputs": ["verdict"]}],
            }),
        }
    })
    (tmp_path / "package" / "ops.py").write_text(ops_code, encoding="utf-8")
    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", lambda host, spec: dict(AGENT_REPORT))

    # Run 1 fails in round 2 after round 1 completed and checkpointed.
    with pytest.raises(RuntimeError, match="simulated crash in round 2"):
        run_from_config(config)

    ckpt_path = config.run_dir / "loop/checkpoint.json"
    assert ckpt_path.is_file()
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert ckpt["next_round"] == 2
    assert ckpt["loop_finished"] is False
    assert len(list((config.run_dir / "heval/evaluation_runs").iterdir())) == 2

    # Resume runs rounds 2 and 3 only (round 1 is NOT re-billed!).
    resume = RunResume(checkpoint=None, workspace=None, runtime_source_root=None)
    report = run_from_config(config, resume=resume)
    assert report["ok"] is True
    assert report["loop"]["rounds_run"] == 3
    assert [lap["round"] for lap in report["loop"]["laps"]] == [1, 2, 3]
    assert report["loop"]["selection"]["selected"] is True
    # Total evaluations: 1 (round 1) + 1 (failed round 2 before crash) + 1 (resumed round 2) + 1 (round 3) = 4
    # Crucially, round 1 was NOT re-run!
    assert len(list((config.run_dir / "heval/evaluation_runs").iterdir())) == 4
    final_ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert final_ckpt["loop_finished"] is True

    # Resuming again when summary.json already exists returns summary without running another round!
    report2 = run_from_config(config, resume=resume)
    assert report2["loop"]["rounds_run"] == 3
    assert len(list((config.run_dir / "heval/evaluation_runs").iterdir())) == 4


def test_configured_loop_resume_fails_closed_on_structure_digest_mismatch(tmp_path, monkeypatch):
    ops_code = OPS + """
def fail_r2(call):
    if call["round"] == 2:
        raise RuntimeError("stop r2")
    return {"verdict": "ok"}
"""
    config = launch_config(tmp_path, monkeypatch, {
        "loop": {
            "schema_version": "multivac_rsi.loop_structure.v1",
            "rounds": 2,
            "positions": total({
                "change": [{"name": "vary", "plugin": "vary = package:ops.py:vary",
                            "outputs": ["candidate"]}],
                "experiment->observe": [{"name": "fail_r2",
                                         "plugin": "fail_r2 = package:ops.py:fail_r2",
                                         "outputs": ["verdict"]}],
            }),
        }
    })
    (tmp_path / "package" / "ops.py").write_text(ops_code, encoding="utf-8")
    with pytest.raises(RuntimeError, match="stop r2"):
        run_from_config(config)

    ckpt_path = config.run_dir / "loop/checkpoint.json"
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    ckpt["structure_digest"] = "0" * 64
    ckpt_path.write_text(json.dumps(ckpt), encoding="utf-8")

    resume = RunResume(checkpoint=None, workspace=None, runtime_source_root=None)
    with pytest.raises(ValueError, match="structure_digest"):
        run_from_config(config, resume=resume)


def test_mixed_mode_resume_between_laps_propagates_opening_sent_and_resumes_at_next_lap(
        tmp_path, monkeypatch):
    from multivac_rsi.runner.own_loop import run_position_session

    class FakeHarness:
        def __init__(self):
            self.prompts = []

        def run_turn(self, prompt, session_id="agent"):
            self.prompts.append(prompt)
            return type("TurnRes", (), {"status": "ok", "error_kind": None, "error": None})()

    # Verify run_position_session respects opening_sent=True
    harness = FakeHarness()
    calls = [
        {"ok": True, "result": {"state": "activation", "activation": "round/2/change/0",
                                "prompt": "[platform: configured loop] round 2"}},
        {"ok": True, "result": {"activation_open": False}},
        {"ok": True, "result": {"state": "finished", "selected": False, "stopped": ""}},
    ]
    res = run_position_session(
        harness,
        prompt="INITIAL BRIEF",
        workdir=tmp_path,
        call=lambda req: calls.pop(0),
        opening_sent=True,
    )
    assert res["stop"] == "loop_finished"
    assert len(harness.prompts) == 1
    assert "INITIAL BRIEF" not in harness.prompts[0]
    assert "[platform: configured loop] round 2" in harness.prompts[0]


def test_configured_loop_resume_preserves_structure_chain_mutations(tmp_path, monkeypatch):
    from multivac_rsi.loop_host import StructureChain
    from multivac_rsi.loop_structure import parse_declared_loop

    ops_code = OPS + """
def step_v1(call):
    return {"verdict": "v1"}

def step_v2(call):
    return {"verdict": "v2"}

def fail_once(call):
    marker = call["workspace"] / "crashed_r2"
    if call["round"] == 2 and not marker.exists():
        marker.write_text("1", encoding="utf-8")
        raise RuntimeError("crash before r2")
    return {"verdict": f"ok-{call['round']}"}
"""
    config = launch_config(tmp_path, monkeypatch, {
        "loop": {
            "schema_version": "multivac_rsi.loop_structure.v1",
            "rounds": 2,
            "positions": total({
                "change": [{"name": "vary", "plugin": "vary = package:ops.py:vary",
                            "outputs": ["candidate"]}],
                "experiment->observe": [{"name": "fail_once",
                                         "plugin": "fail_once = package:ops.py:fail_once",
                                         "outputs": ["verdict"]}],
            }),
        }
    })
    (tmp_path / "package" / "ops.py").write_text(ops_code, encoding="utf-8")
    with pytest.raises(RuntimeError, match="crash before r2"):
        run_from_config(config)

    # Simulate an operator/layer structure replacement recorded on disk before resume
    chain = StructureChain(config.run_dir / "loop/structures")
    new_structure = parse_declared_loop({
        "schema_version": "multivac_rsi.loop_structure.v1",
        "positions": total({
            "change": [{"name": "vary", "plugin": "vary = package:ops.py:vary",
                        "outputs": ["candidate"]}],
            "experiment->observe": [{"name": "step_v2",
                                     "plugin": "step_v2 = package:ops.py:step_v2",
                                     "outputs": ["verdict"]}],
        }),
    })
    row = chain.record(new_structure, kind="replace", author="operator", round_=2, note="updated")
    ckpt_path = config.run_dir / "loop/checkpoint.json"
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    ckpt["structure_digest"] = row["digest"]
    ckpt_path.write_text(json.dumps(ckpt), encoding="utf-8")

    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", lambda host, spec: dict(AGENT_REPORT))
    resume = RunResume(checkpoint=None, workspace=None, runtime_source_root=None)
    report = run_from_config(config, resume=resume)
    assert report["ok"] is True
    assert report["loop"]["structure_version"] == row["version"]
    steps = [json.loads(line) for line in
             (config.run_dir / "loop/steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(s.get("operation") == "step_v2" and s.get("step", "").startswith("round/2/") for s in steps)


def test_mixed_mode_resume_when_loop_already_finished_skips_mixed_loop_and_notice(
        tmp_path, monkeypatch):
    from multivac_rsi.compute.backends.local import LocalProcessBackend
    from multivac_rsi.compute.lease import LeaseSpec, Role
    from multivac_rsi.eval_broker import EvalBroker
    from multivac_rsi.task_setup import DefaultTaskSetup

    config, resume = frozen(tmp_path, monkeypatch)
    shutil.rmtree(config.run_dir)
    (tmp_path / "package" / "ops.py").write_text(OPS, encoding="utf-8")

    class Backend(LocalProcessBackend):
        def __init__(self, root):
            super().__init__(root)
            self.workspace = Path(root).parent / "rsi-20261010-retained"

        def capabilities(self):
            return replace(super().capabilities(), retained_workspace_restore=True)

        def host_mount_path(self, handle):
            return self.workspace

        def agent_mount_path(self, handle):
            return "/workspace/mount_space"

        def prepare_workspace_restore(self, path, role):
            assert path == self.workspace

        def provision(self, req):
            self.workspace.mkdir(exist_ok=True)
            return super().provision(req)

    monkeypatch.setattr("multivac_rsi.compute.resolver.ComputeBackendResolver.create",
                        lambda _, raw: Backend(raw["options"]["root"]))

    class Setup(DefaultTaskSetup):
        evaluation_binding = "worker_ready"

        def bind_worker(self, host, package, compute, lease):
            host.bind_eval_session(broker=EvalBroker.open_from_package(
                package, workroot=compute.host_mount_path(lease),
                run_dir=host.run_dir / "heval", journal=host.trajectory_journal()))

        def restore_worker(self, host, package, compute, lease):
            host.bind_eval_session(broker=EvalBroker.open_from_package(
                package, workroot=compute.host_mount_path(lease),
                run_dir=host.run_dir / "heval", journal=host.trajectory_journal(), resume=True))

    entry = type("Entry", (), {"name": "restorable", "load": lambda self: Setup})()
    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points",
                        lambda: {"multivac_rsi.task_setups": [entry]})
    config = replace(config, task_setup="restorable", loop={
        "schema_version": "multivac_rsi.loop_structure.v1",
        "rounds": 1,
        "positions": total({"change": [agent_change()]}),
    })

    seen = {"launches": 0, "loop_actions": []}

    def launch(host, spec, worker, *, stage_dir, on_ready, continuation=None, finalize_context=None):
        seen["launches"] += 1
        compute = host.host_compute()
        lease = compute.request(LeaseSpec(Role.AGENT, worker["image"], 60, gpu=0, cpu=1, mem_gb=1))
        compute.wait(lease, "READY", timeout_s=1)
        try:
            on_ready(compute, lease)
            seen["loop_actions"].append(host._loop_action)
            if continuation is None:
                action = host._loop_action
                assert action is not None
                state = action.call("await", {"timeout": 5})
                assert state["state"] == "activation"
                cand = write_candidate(host.evaluation_session())
                action.call("turn_end", {"activation": state["activation"], "answered": True,
                                         "result": {"outputs": {"candidate": cand}}})
                fin = action.call("await", {"timeout": 5})
                assert fin["state"] == "finished"
                report = {"ok": False, "stop": "turn_error"}
                (host.run_dir / "agent_process").mkdir(exist_ok=True)
                (host.run_dir / "agent_process/report.json").write_text(json.dumps(report), encoding="utf-8")
                return report
            # Resumed after loop_finished=True: MixedLoop must NOT restart!
            assert host._loop_action is None
            return {"ok": True, "stop": "agent", "completed_attempts": 1}
        finally:
            compute.release(lease)

    monkeypatch.setattr("multivac_rsi.agent_worker.run_configured_worker", launch)
    first = run_from_config(config)
    assert first["ok"] is False
    ckpt = json.loads((config.run_dir / "loop/checkpoint.json").read_text(encoding="utf-8"))
    assert ckpt["loop_finished"] is True
    assert ckpt["session_opening_sent"] is True

    second = run_from_config(config, resume=resume)
    assert second["ok"] is True
    assert seen["launches"] == 2
    assert seen["loop_actions"][0] is not None
    assert seen["loop_actions"][1] is None
    assert second["loop"]["rounds_run"] == 1
