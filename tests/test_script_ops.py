"""Step 6 of loop-defined layers: ``script`` operations in a sandboxed CPU lease.

A layer that wants a step no installed operation performs -- say, a sweep that
rewrites the ABC flags of ``run.sh`` -- defines it as a script. The script is
data like any other definition (content-addressed, immutable, path-scanned),
and the ``script`` interpreter runs it in an ``env`` compute lease: no GPU, at
most 4 CPU, no network, nothing mounted from the evaluator side. It gets its
inputs as a JSON file and a copy of the candidate part, its outputs come back as
JSON, and an evaluation it wants is asked for, never performed: the platform
runs it through the broker at a declared unbilled level, under that level's
caps, and hands the projected result back to a second phase of the script.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.compute.lease import LeaseState, Role
from multivac_rsi.op_definitions import OpDefError, OpDefStore, path_flags, read_definition
from tests.test_adapted_algorithms import HELPER, RUN_SH, Evaluator, services, world  # noqa: F401

SWEEP_PY = r'''
import argparse, json, pathlib
ap = argparse.ArgumentParser()
ap.add_argument("--inputs"); ap.add_argument("--part"); ap.add_argument("--out")
ap.add_argument("--flag", default="-K 6")
a = ap.parse_args()
inputs = json.loads(pathlib.Path(a.inputs).read_text())
run_sh = (pathlib.Path(a.part) / "run.sh").read_text()
evaluations = inputs.get("evaluations")
if evaluations is None:
    out = {"evaluate_requests": [{"text": run_sh.replace("if -K 6", "if " + f), "note": f}
                                 for f in ("-K 6 -a", "-K 6 -C 16", "-K 6 -C 32")],
           "report": {"phase": 1, "round": inputs.get("round")}}
else:
    best = min(evaluations, key=lambda e: e["metrics"]["mean_lut_ratio"])
    out = {"candidate_text": run_sh.replace("if -K 6", "if " + best["note"]),
           "report": {"phase": 2, "picked": best["note"], "seen": len(evaluations)}}
pathlib.Path(a.out).write_text(json.dumps(out))
'''

SWEEP = {"schema_version": "multivac_rsi.opdef.v1", "name": "flag_sweep", "kind": "script",
         "files": {"sweep.py": SWEEP_PY}, "entry": "sweep.py", "argv": ["--flag", "-K 6"],
         "inputs": ["candidate"], "outputs": ["candidate", "report"],
         "cpu": 2, "mem_gb": 4, "timeout_s": 600, "max_evaluations": 2,
         "note": "try ABC flag variants of run.sh at the probe level, keep the best"}

REPORT_ONLY = {**SWEEP, "name": "count_lines", "outputs": ["report"], "max_evaluations": 0,
               "argv": [],
               "files": {"count.py": "import argparse,json,pathlib\nap=argparse.ArgumentParser()\n"
                                     "ap.add_argument('--inputs');ap.add_argument('--part');"
                                     "ap.add_argument('--out')\na=ap.parse_args()\n"
                                     "n=len((pathlib.Path(a.part)/'run.sh').read_text().splitlines())\n"
                                     "pathlib.Path(a.out).write_text(json.dumps({'report':{'lines':n}}))\n"},
               "entry": "count.py"}


# ------------------------------------------------------------ the definition

def test_a_script_definition_is_checked_whole():
    checked = read_definition(SWEEP)
    assert checked["kind"] == "script" and checked["cpu"] == 2 and checked["entry"] == "sweep.py"
    for bad, why in (({"cpu": 5}, "cpu"), ({"cpu": 0}, "cpu"), ({"entry": "other.py"}, "entry"),
                     ({"timeout_s": 7200}, "timeout_s"), ({"max_evaluations": 9}, "max_evaluations"),
                     ({"files": {"../x.py": "print(1)"}, "entry": "../x.py"}, "file name"),
                     ({"argv": ["--x", 3]}, "argv"), ({"template": "x"}, "template"),
                     ({"image": "other:latest"}, "image"), ({"network": "open"}, "network"),
                     ({"level": "gate"}, "level"), ({"mounts": ["/data"]}, "mounts")):
        with pytest.raises(OpDefError, match=why):
            read_definition({**SWEEP, **bad})


@pytest.mark.parametrize("planted", ["cat /workspace/dev/checker/check.py", "open('/heval/answers.json')",
                                     "ls ../evaluator_host/", "p = 'splits/test.jsonl'",
                                     "/mnt/shared-storage-user/x/runs/y/final_evaluation"])
def test_a_script_naming_an_evaluator_side_path_is_flagged_and_refused(planted):
    files = {"sweep.py": SWEEP_PY + "\n# " + planted + "\n"}
    assert path_flags({**SWEEP, "files": files})
    with pytest.raises(OpDefError, match="opdef-path-scan"):
        read_definition({**SWEEP, "files": files})
    with pytest.raises(OpDefError, match="opdef-path-scan"):
        read_definition({**SWEEP, "argv": ["--data", planted.split()[-1].strip("')")]})


def test_a_clean_script_and_a_prose_mention_are_not_flagged():
    assert path_flags(SWEEP) == []
    prose = {"schema_version": "multivac_rsi.opdef.v1", "name": "judge", "kind": "prompt",
             "template": "The checker rejected {{input:candidate}}; say why.",
             "inputs": ["candidate"], "outputs": ["why"], "max_tokens": 100,
             "output_schema": {"type": "object", "required": ["why"],
                               "properties": {"why": {"type": "string"}}}}
    assert path_flags(prose) == []


# ------------------------------------------------------------ the lease

class FakeCompute:
    """A ComputeClient that 'provisions' a directory and runs argv in it locally."""

    def __init__(self, tmp_path, artifacts, *, fail_exec=False):
        self.root = tmp_path / "unit"
        self.artifacts = artifacts
        self.specs, self.puts, self.execs, self.released = [], [], [], []
        self.fail_exec = fail_exec

    def _local(self, path):
        assert path.startswith("/job/") or path == "/job", path
        return self.root / path.lstrip("/")

    def request(self, spec):
        self.specs.append(spec)
        return "lease-%012x" % len(self.specs)

    def wait(self, lease, until="READY", timeout_s=3600):
        return LeaseState.READY

    def put(self, lease, src, dst):
        source = self.artifacts.resolve(src)
        target = self._local(dst)
        if target.exists():
            subprocess.run(["chmod", "-R", "u+w", str(target)], check=True)
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        target.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if source.is_dir() else shutil.copyfile)(source, target)
        self.puts.append((dst, src.sha256))

    def exec(self, lease, argv, timeout_s, env=None, *, inactivity_timeout_s=0):
        from multivac_rsi.compute.lease import ExecResult
        self.execs.append(list(argv))
        if self.fail_exec:
            return ExecResult(exit_code=1, stdout="", stderr="boom", duration_s=0.1)
        text = [arg.replace("/job", str(self.root / "job")) for arg in argv]
        done = subprocess.run(text, capture_output=True, text=True, timeout=60)
        return ExecResult(exit_code=done.returncode, stdout=done.stdout, stderr=done.stderr,
                          duration_s=0.1)

    def get(self, lease, src):
        return self.artifacts.add_path(self._local(src))

    def release(self, lease):
        self.released.append(lease)
        return SimpleNamespace(final_state=LeaseState.RELEASED, held_s=1.0, gpu_count=0)


class Journal:
    def __init__(self):
        self.rows = []

    def append(self, event, **fields):
        self.rows.append({"event": event, **fields})


def _runner(tmp_path, *, fail_exec=False):
    from multivac_rsi.script_lease import ScriptLeases
    artifacts = ArtifactStore(tmp_path / "artifacts", object_store=None)
    compute = FakeCompute(tmp_path, artifacts, fail_exec=fail_exec)
    journal = Journal()
    from multivac_rsi.spec import strict_role_table
    runner = ScriptLeases(compute, artifacts, image="registry.example/agent-runner:1",
                          run_dir=tmp_path / "run", journal=journal,
                          policy=strict_role_table()[Role.ENV])
    return runner, compute, journal


def _call(world, tmp_path, ref, runner, *, evaluate=None, levels=("gate", "probe"), level="probe",  # noqa: F811
          inputs=None):
    options = {"definition": ref, "file": "run.sh"}
    if level is not None:
        options["evaluate_level"] = level
    return {"step": "round/1/change/1", "position": "change", "round": 1, "options": options,
            "inputs": inputs or {}, "run_dir": tmp_path / "run",
            **services(world, evaluate=evaluate, levels=levels), "script_leases": runner}


def _scores(name):
    return {"script-flag_sweep-r1-e1": 1.30, "script-flag_sweep-r1-e2": 1.20}.get(name, 1.50)


def test_the_lease_is_cpu_only_offline_and_mounts_nothing_from_the_evaluator(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import script
    ref, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(SWEEP, author="L1", round_=1)
    runner, compute, journal = _runner(tmp_path)
    script(_call(world, tmp_path, ref, runner, evaluate=Evaluator(_scores)))
    (spec,) = compute.specs
    assert spec.role is Role.ENV and spec.gpu == 0 and spec.cpu == 2 <= 4 and spec.mem_gb == 4
    # Only the code, the part copy and the inputs go in, and only under /job.
    destinations = sorted({dst for dst, _sha in compute.puts})
    assert destinations == ["/job/code", "/job/inputs-1.json", "/job/inputs-2.json", "/job/part"]
    part = tmp_path / "unit/job/part"
    assert sorted(p.name for p in part.iterdir()) == ["helper.txt", "run.sh"]
    assert compute.released == ["lease-000000000001"]
    (row,) = [json.loads(line) for line in
              (tmp_path / "run/loop/script_leases.jsonl").read_text().splitlines()]
    assert row["definition"] == ref and row["role"] == "env" and row["gpu"] == 0 and row["cpu"] == 2
    assert row["network"] == "none" and row["mounts"] == []
    assert row["phases"] == 2 and row["exit_codes"] == [0, 0]
    finished = [r for r in journal.rows if r["event"] == "script_lease_finished"]
    assert finished and finished[0]["cpu"] == 2 and finished[0]["gpu"] == 0 and finished[0]["ok"] is True


def test_the_env_role_has_no_network_and_no_mounts():
    from multivac_rsi.compute.backend import NetworkMode
    from multivac_rsi.spec import strict_role_table
    env = strict_role_table()[Role.ENV]
    assert env.network is NetworkMode.NONE and env.ro_mounts == () and env.rw_mounts == ()
    assert env.max_gpu == 0 and env.secret_names == ()


def test_a_script_cannot_ask_for_more_than_4_cpu_at_run_time_either(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import DeclaredOpRefused, script
    store = OpDefStore(tmp_path / "run/loop/opdefs")
    ref, _ = store.put(REPORT_ONLY, author="L1", round_=1)
    runner, compute, _journal = _runner(tmp_path)
    runner.max_cpu = 1
    with pytest.raises(DeclaredOpRefused, match="cpu"):
        script(_call(world, tmp_path, ref, runner, level=None))
    assert compute.specs == []


def test_outputs_are_read_back_and_checked_against_the_definition(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import DeclaredOpRefused, script
    store = OpDefStore(tmp_path / "run/loop/opdefs")
    ref, _ = store.put(REPORT_ONLY, author="L1", round_=1)
    runner, compute, _journal = _runner(tmp_path)
    out = script(_call(world, tmp_path, ref, runner, level=None))
    assert out["report"] == {"lines": 2}
    assert out["script_meta"]["evidence_kind"] == "agent_script" and out["script_meta"]["definition"] == ref
    for body, why in (("{'report': 1, 'score': 2}", "score"), ("{}", "report"), ("[1]", "object")):
        bad = {**REPORT_ONLY, "name": "bad_%d" % len(why),
               "files": {"count.py": "import argparse,pathlib\nap=argparse.ArgumentParser()\n"
                                     "ap.add_argument('--inputs');ap.add_argument('--part');"
                                     "ap.add_argument('--out')\na=ap.parse_args()\n"
                                     "import json\npathlib.Path(a.out).write_text(json.dumps(%s))\n" % body}}
        bref, _ = store.put(bad, author="L1", round_=1)
        with pytest.raises(DeclaredOpRefused, match=why):
            script(_call(world, tmp_path, bref, runner, level=None))
    # Every lease was released, refused outputs or not.
    assert len(compute.released) == len(compute.specs) == 4


def test_a_failed_script_is_refused_and_its_lease_released(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import DeclaredOpRefused, script
    ref, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(REPORT_ONLY, author="L1", round_=1)
    runner, compute, journal = _runner(tmp_path, fail_exec=True)
    with pytest.raises(DeclaredOpRefused, match="exit"):
        script(_call(world, tmp_path, ref, runner, level=None))
    assert compute.released == ["lease-000000000001"]
    assert [r["ok"] for r in journal.rows if r["event"] == "script_lease_finished"] == [False]


def test_the_candidate_is_one_file_rewritten_and_staged_like_any_other(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import script
    ref, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(SWEEP, author="L1", round_=1)
    runner, _compute, _journal = _runner(tmp_path)
    out = script(_call(world, tmp_path, ref, runner, evaluate=Evaluator(_scores)))
    staged = Path(world["workspace"]) / out["candidate"]["path"]
    assert staged.name == "script-flag_sweep-r1"
    assert "if -K 6 -C 16;" in (staged / "run.sh").read_text()
    assert (staged / "helper.txt").read_text() == HELPER
    assert (Path(world["root"]) / "solver/run.sh").read_text() == RUN_SH, "the part itself is untouched"
    assert out["report"] == {"phase": 2, "picked": "-K 6 -C 16", "seen": 2}


def test_evaluate_requests_go_through_the_unbilled_level_capped_and_billed_nowhere(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import script
    ref, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(SWEEP, author="L1", round_=1)
    runner, _compute, _journal = _runner(tmp_path)
    evaluator = Evaluator(_scores)
    out = script(_call(world, tmp_path, ref, runner, evaluate=evaluator))
    # Three asked for, max_evaluations 2: two performed, at the probe level, one dropped.
    assert [c["level"] for c in evaluator.calls] == ["probe", "probe"]
    assert all(c["changed_surface"] for c in evaluator.calls)
    meta = out["script_meta"]
    assert meta["evaluations"] == 2 and meta["evaluate_requests_dropped"] == 1
    assert meta["billed"] is False and meta["level"] == "probe"
    # The script saw the projected rows, not anything else the evaluator holds.
    inputs = json.loads((tmp_path / "unit/job/inputs-2.json").read_text())
    assert [sorted(e) for e in inputs["evaluations"]] == [["metrics", "note"], ["metrics", "note"]]


def test_a_billed_or_undeclared_level_is_refused_before_anything_runs(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import DeclaredOpRefused, script
    ref, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(SWEEP, author="L1", round_=1)
    for level, levels in (("gate", ("gate", "probe")), ("probe", ("gate",)), (None, ("gate", "probe"))):
        runner, compute, _journal = _runner(tmp_path)
        evaluator = Evaluator(_scores)
        with pytest.raises(DeclaredOpRefused, match="level"):
            script(_call(world, tmp_path, ref, runner, evaluate=evaluator, levels=levels, level=level))
        assert compute.specs == [] and evaluator.calls == []


def test_a_level_reported_billed_is_refused_whatever_its_name(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import DeclaredOpRefused, script
    ref, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(SWEEP, author="L1", round_=1)
    runner, compute, _journal = _runner(tmp_path)
    billed = {"gate": SimpleNamespace(access=SimpleNamespace(billed=True)),
              "probe": SimpleNamespace(access=SimpleNamespace(billed=True))}
    call = {**_call(world, tmp_path, ref, runner), "levels": billed}
    with pytest.raises(DeclaredOpRefused, match="billed"):
        script(call)
    assert compute.specs == []


def test_a_run_without_script_leases_refuses_rather_than_running_in_the_controller(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import DeclaredOpRefused, script
    ref, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(REPORT_ONLY, author="L1", round_=1)
    call = _call(world, tmp_path, ref, None, level=None)
    call.pop("script_leases")
    with pytest.raises(DeclaredOpRefused, match="compute lease"):
        script(call)


def test_script_is_a_registered_interpreter_on_the_allow_list():
    from multivac_rsi.loop_operations import REGISTERED_OPERATIONS
    from multivac_rsi.loop_patch import interpreter_of
    from multivac_rsi.op_definitions import INTERPRETERS
    assert "script" in INTERPRETERS
    assert REGISTERED_OPERATIONS["script"] == "multivac_rsi.loop_operations.declared:script"
    assert interpreter_of("script") == "script"


def test_every_stored_definition_is_reviewed_on_the_journal(tmp_path):
    from multivac_rsi.loop_host import store_definitions
    journal = Journal()
    store = OpDefStore(tmp_path / "opdefs")
    refs = store_definitions(store, journal, {"x": SWEEP}, author="L1", round_=1)
    reviewed = [r for r in journal.rows if r["event"] == "loop_op_reviewed"]
    assert [(r["ref"], r["rule"], r["flags"]) for r in reviewed] == [(refs[0], "opdef-path-scan", [])]


def test_the_run_handle_takes_the_env_policy_and_the_run_cpu_cap(tmp_path):
    from multivac_rsi.script_lease import for_host
    from multivac_rsi.spec import strict_role_table
    journal = Journal()
    host = SimpleNamespace(
        host_compute=lambda: "compute", artifacts="artifacts", run_dir=tmp_path,
        trajectory_journal=lambda: journal,
        task=SimpleNamespace(default_image="registry.example/agent-runner:1", roles=strict_role_table(),
                             budget=SimpleNamespace(max_cpu_per_lease=2)))
    leases = for_host(host)
    assert leases.max_cpu == 2 and leases.image == "registry.example/agent-runner:1"
    assert leases._policy_view() == {"network": "none", "mounts": []}
    host.task.budget.max_cpu_per_lease = 16
    assert for_host(host).max_cpu == 4, "never above the script cap, whatever the run allows"

    def no_compute():
        raise AttributeError("gateway")
    assert for_host(SimpleNamespace(host_compute=no_compute)) is None


def test_the_script_lease_runs_on_the_run_s_configured_env_image(tmp_path):
    """A package's default_image need not be pullable; the run's lease_images are."""
    from multivac_rsi.script_lease import for_host
    from multivac_rsi.spec import strict_role_table

    def host(extra):
        return SimpleNamespace(
            host_compute=lambda: "compute", artifacts="artifacts", run_dir=tmp_path,
            trajectory_journal=lambda: Journal(),
            task=SimpleNamespace(default_image="agent-runner@sha256:" + "f" * 64, extra=extra,
                                 roles=strict_role_table(), budget=SimpleNamespace(max_cpu_per_lease=4)))
    env, worker = "registry.example/env@sha256:" + "1" * 64, "registry.example/w@sha256:" + "2" * 64
    assert for_host(host({"lease_images": {"env": env, "worker": worker}})).image == env
    assert for_host(host({"lease_images": {"worker": worker}})).image == worker
    assert for_host(host({})).image == "agent-runner@sha256:" + "f" * 64


def test_the_lease_outlives_the_evaluations_it_waits_on(world, tmp_path):  # noqa: F811
    """The lease is held while the run measures what phase 1 asked for; in
    v02lay-s67 three probe evaluations took ~22 min each, longer than a lease
    sized for the script's own two phases, so phase 2 found its lease gone."""
    from multivac_rsi.loop_operations.declared import script
    from multivac_rsi.script_lease import EVALUATION_ALLOWANCE_S, READY_TIMEOUT_S
    ref, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(SWEEP, author="L1", round_=1)
    runner, compute, _journal = _runner(tmp_path)
    script(_call(world, tmp_path, ref, runner, evaluate=Evaluator(_scores)))
    (spec,) = compute.specs
    assert spec.timeout_s >= READY_TIMEOUT_S + 2 * SWEEP["timeout_s"] + 2 * EVALUATION_ALLOWANCE_S
    assert EVALUATION_ALLOWANCE_S >= 3600
    ref2, _ = OpDefStore(tmp_path / "b/run/loop/opdefs").put(REPORT_ONLY, author="L1", round_=1)
    runner2, compute2, _ = _runner(tmp_path / "b")
    script(_call(world, tmp_path / "b", ref2, runner2))
    assert compute2.specs[0].timeout_s < READY_TIMEOUT_S + 2 * REPORT_ONLY["timeout_s"] + EVALUATION_ALLOWANCE_S
