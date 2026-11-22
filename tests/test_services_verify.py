"""Typed services and the host-executed inner verifier on the local backend."""

import dataclasses
import json

import pytest

from multivac_rsi.budget import LedgerKind
from multivac_rsi.candidate import Candidate, CandidateKind
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.spec import ComputeMode

from conftest import make_task

RECIPE = ("python", "-c",
          "import json,sys,pathlib;d=pathlib.Path(sys.argv[1]).read_text().split();"
          "cfg=json.loads(pathlib.Path(sys.argv[3]).read_text());"
          "pathlib.Path(sys.argv[2]).write_text(json.dumps({'base':cfg['base'],'n':len(d),'lr':cfg['lr']}))",
          "{data}", "{out}", "{config}")


def _host(tmp_path, mode, **kw):
    task = make_task(strict=False, train_gpu=0, compute_mode=mode, fixed_recipe_cmd=RECIPE, **kw)
    return Host.create(task, LocalProcessBackend(tmp_path / "u"), tmp_path / "r")


def test_fixed_recipe_train_produces_weights_candidate(tmp_path):
    h = _host(tmp_path, ComputeMode.FIXED_RECIPE)
    ctx = h.agent_context()
    data = ctx.artifacts.add_text("a b c d", "train.txt")
    r = ctx.train.train(data, base_ref="base-v0", config={"lr": 0.1, "base": "base-v0"}, timeout_s=60)
    assert r.ok, r.exec.stderr
    assert r.candidate.kind is CandidateKind.WEIGHTS and r.candidate.base_ref == "base-v0"
    assert ctx.artifacts.read_json(r.candidate.artifacts[0]) == {"base": "base-v0", "n": 4, "lr": 0.1}
    assert r.receipt.held_s > 0
    with pytest.raises(PermissionError):
        ctx.train.submit_job(data, data, "base-v0")
    h.close()


def test_job_mode_runs_agent_script(tmp_path):
    h = _host(tmp_path, ComputeMode.JOB)
    ctx = h.agent_context()
    script = ctx.artifacts.add_text(
        "import argparse,pathlib\n"
        "p=argparse.ArgumentParser();p.add_argument('--data');p.add_argument('--base');p.add_argument('--out')\n"
        "a=p.parse_args();pathlib.Path(a.out).write_text(a.base+':'+pathlib.Path(a.data).read_text())\n",
        "train.py")
    data = ctx.artifacts.add_text("xyz", "d.txt")
    r = ctx.train.submit_job(script, data, base_ref="b1", timeout_s=60)
    assert r.ok and ctx.artifacts.read_text(r.candidate.artifacts[0]) == "b1:xyz"
    assert r.candidate.meta["script"] == script.sha256
    h.close()


def test_failed_training_returns_no_candidate_but_logs(tmp_path):
    h = _host(tmp_path, ComputeMode.JOB)
    ctx = h.agent_context()
    script = ctx.artifacts.add_text("import sys; print('boom', file=sys.stderr); sys.exit(3)", "train.py")
    r = ctx.train.submit_job(script, None, base_ref="b", timeout_s=30)
    assert not r.ok and r.exec.exit_code == 3 and "boom" in r.log_tail
    assert h.gateway.state(r.receipt.lease).value == "RELEASED"
    h.close()


def test_infer_with_agent_runner(tmp_path):
    h = _host(tmp_path, ComputeMode.JOB)
    ctx = h.agent_context()
    cand = Candidate.new(CandidateKind.PROMPT, [ctx.artifacts.add_text("Answer: {q}", "prompt.txt")])
    items = ctx.artifacts.add_json(["a", "b"], "items.json")
    runner = ctx.artifacts.add_text(
        "import argparse,json,pathlib\n"
        "p=argparse.ArgumentParser();p.add_argument('--candidate');p.add_argument('--items');p.add_argument('--out')\n"
        "a=p.parse_args();t=pathlib.Path(a.candidate).read_text()\n"
        "pathlib.Path(a.out).write_text(json.dumps([t.format(q=q) for q in json.load(open(a.items))]))\n", "runner.py")
    r = ctx.infer.run(cand, items, runner=runner, timeout_s=60)
    assert r.ok and ctx.artifacts.read_json(r.outputs) == ["Answer: a", "Answer: b"]
    with pytest.raises(ValueError):
        ctx.infer.run(cand, items)  # no default infer_cmd in Task Spec
    h.close()


def test_env_exec_collects_outputs_and_inputs(tmp_path):
    h = _host(tmp_path, ComputeMode.JOB)
    ctx = h.agent_context()
    inputs = ctx.artifacts.add_text("3", "n.txt")
    r = ctx.env.exec(
        "import argparse,pathlib\np=argparse.ArgumentParser();p.add_argument('--inputs');p.add_argument('--out')\n"
        "a=p.parse_args();n=int(pathlib.Path(a.inputs).read_text());pathlib.Path(a.out).write_text(str(n*n))\n",
        inputs=inputs, timeout_s=30)
    assert r.ok and ctx.artifacts.read_text(r.outputs) == "9"
    bad = ctx.env.exec("raise SystemExit(2)", timeout_s=30)
    assert not bad.ok and bad.outputs is None
    h.close()


VERIFIER = """
import argparse, json, pathlib
p = argparse.ArgumentParser(); p.add_argument('--candidate'); p.add_argument('--items'); p.add_argument('--out')
a = p.parse_args()
text = pathlib.Path(a.candidate).read_text()
items = json.load(open(a.items))
json.dump({'items': {k: (1.0 if k in text else 0.0) for k in items}}, open(a.out, 'w'))
"""


def test_verifier_registered_and_host_executed(tmp_path):
    h = _host(tmp_path, ComputeMode.JOB)
    ctx = h.agent_context()
    code = ctx.artifacts.add_text(VERIFIER, "verifier.py")
    items = ctx.artifacts.add_json(["alpha", "beta", "gamma"], "items.json")
    ver = ctx.verify.register(code, items=items, timeout_s=60)
    cand = Candidate.new(CandidateKind.CODE, [ctx.artifacts.add_text("alpha gamma", "c.txt")])
    res = ctx.verify.run(ver, cand)
    assert res.ok and res.per_item == {"alpha": 1.0, "beta": 0.0, "gamma": 1.0}
    assert res.aggregate == pytest.approx(2 / 3)
    entries = h.ledger.of_kind(LedgerKind.VERIFY)
    assert entries[0].note == "register" and entries[-1].data["fingerprint"] == ver.fingerprint
    assert entries[-1].data["candidate_hash"] == cand.content_hash()
    # broken verifier: reported, not raised
    bad = ctx.verify.register(ctx.artifacts.add_text("import sys; sys.exit(1)", "bad.py"), items=items, timeout_s=30)
    r2 = ctx.verify.run(bad, cand)
    assert not r2.ok and "exit 1" in r2.error and r2.per_item == {}
    h.close()


def test_artifact_client_cannot_escape_workspace(host):
    ctx = host.agent_context()
    (ctx.workspace / "ok.txt").write_text("fine")
    assert ctx.artifacts.read_text(ctx.artifacts.add_path("ok.txt")) == "fine"
    with pytest.raises(PermissionError):
        ctx.artifacts.add_path(ctx.workspace.parent / "task_spec.json")


def test_artifact_store_detects_tampering(host):
    ctx = host.agent_context()
    ref = ctx.artifacts.add_text("original", "f.txt")
    host.artifacts.resolve(ref).write_text("tampered")
    with pytest.raises(ValueError):
        ctx.artifacts.read_text(ref)


def test_task_spec_roundtrip(tmp_path, strict_task):
    p = tmp_path / "ts.json"
    strict_task.save(p)
    back = type(strict_task).load(p)
    assert back.to_dict() == strict_task.to_dict()
    assert "hidden" not in json.dumps(dataclasses.asdict(back.agent_view()), default=str)
