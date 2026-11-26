"""acc11o-1124a's order, end to end: the loop runs, the worker goes, the run ends.

That run completed all thirty of its attempts and was recorded `ok=False` /
`candidate=null` / `held_out=null`. The order is the whole point, and it is not
"the loop finished and a second session was opened": for a configured loop that
is not agent-driven there is **one** session, and the loop runs inside its task
setup, before it is staged (``run_config``: "the lease is held: the declared laps
run now, before the Agent session starts"). So the first thing ever sent to that
lease is the staging copy *after* the loop, and a unit that went away in the
meantime is found there and nowhere earlier.

What this reproduces, in that order: the laps run, ``loop_finished``, the session's
first staging copy is refused because the unit is gone, a fresh lease is bound to
the same retained workspace, the session runs on it, and the run ends with a
selection and a held-out measurement instead of `null`.

The fixture's final protocol is a stand-in -- it makes the held-out root and
returns a score rather than measuring anything -- so what is pinned here is that
the run reaches its ending and records one, not the number in it.
"""
import json
from dataclasses import replace
from pathlib import Path

import pytest

from fakes import FakeGpuBackend
from multivac_rsi.compute.backend import BackendError, BackendState
from multivac_rsi.compute.lease import ExecResult, Role
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.run_config import RunConfig, run_from_config
from multivac_rsi.task_setup import DefaultTaskSetup
from test_loop_host import OPS, total
from test_run_config import setup_config, worker_settings

RUNTIME_ROLES = (Role.AGENT, Role.WORKER)


class OneLostWorker(FakeGpuBackend):
    """Keeps one workspace for the run, and loses the first runtime unit's job.

    It loses it the way that run lost it: the job is stopped or deleted, which
    the rjob backend maps to ``GONE``, and the Host finds out because the copy
    it sends next is refused. Evaluator units are untouched -- the loop's own
    compute never goes through the lease the session will use, which is why that
    lease can be gone by the time the session is staged.
    """

    def __init__(self, root, **kwargs):
        super().__init__(**kwargs)
        self.workspace = Path(root).parent / "rsi-20261125-worker"
        self.prepared: list[str] = []
        self.lost: list[str] = []
        self.runtime_leases = 0
        #: Every exec the Host ran on a runtime lease, by its timeout: the
        #: session's own is the longest of them.
        self.runtime_exec_timeouts: list[int] = []

    def capabilities(self):
        return replace(super().capabilities(), retained_workspace_restore=True)

    def _runtime(self, handle) -> bool:
        unit = self.units.get(handle)
        return unit is not None and unit.req.spec.role in RUNTIME_ROLES

    def provision(self, req):
        self.workspace.mkdir(parents=True, exist_ok=True)
        if req.spec.role in RUNTIME_ROLES:
            self.runtime_leases += 1
        return super().provision(req)

    def host_mount_path(self, handle):
        return self.workspace

    def agent_mount_path(self, handle):
        return "/workspace/mount_space"

    def prepare_workspace_restore(self, path, role):
        assert Path(path) == self.workspace, "a replacement must keep this run's workspace"
        self.prepared.append(getattr(role, "value", str(role)))

    def copy_in(self, handle, src, dst):
        if self._runtime(handle) and not self.lost:
            self.lost.append(str(handle))
            self.units[handle].state = BackendState.GONE
        if str(handle) in self.lost:
            raise BackendError("rjob %s left queue into gone before READY" % handle)
        return super().copy_in(handle, src, dst)

    def exec(self, handle, argv, env, timeout_s, *, inactivity_timeout_s=0):
        result = super().exec(handle, argv, env, timeout_s,
                              inactivity_timeout_s=inactivity_timeout_s)
        if not self._runtime(handle):
            return result
        self.runtime_exec_timeouts.append(int(timeout_s))
        # A session that ends by itself. The runner's own report, which
        # `agent_process.session_report` reads out of stdout.
        report = json.dumps({"ok": True, "stop": "agent", "completed_attempts": 0})
        return ExecResult(result.exit_code, report + "\n" + result.stdout, result.stderr,
                          result.duration_s, timed_out=result.timed_out)


class LoopSetup(DefaultTaskSetup):
    """A task whose evaluation is bound to the worker's own workspace.

    The shape that is exposed: what the setup binds belongs to one lease, so a
    replacement has to be the same workspace or nothing.
    """

    evaluation_binding = "worker_ready"

    #: Replacement leases this task was asked to adopt, across one test.
    rebound: list[str] = []

    def __init__(self):
        self.workspace = None

    def bind_worker(self, host, package, compute, lease):
        self.workspace = Path(compute.host_mount_path(lease))
        host.bind_eval_session(broker=EvalBroker.open_from_package(
            package, workroot=self.workspace, run_dir=host.run_dir / "heval",
            journal=host.trajectory_journal(), resume=host.resumed))

    def rebind_worker(self, host, package, compute, lease):
        mount = Path(compute.host_mount_path(lease))
        if self.workspace is None or mount.resolve() != self.workspace.resolve():
            raise ValueError("replacement worker did not keep this run's submission workspace")
        self.rebound.append(str(lease))
        return mount

    def finalize(self, host, package, report):
        (host.run_dir / "final_evaluation").mkdir(exist_ok=True)
        return {"ok": True, "score": 0.75}


def loop_run(tmp_path, monkeypatch, *, rebindable=True, wall_s=9000, with_loop=True,
             placement_timeout_s=None):
    path, raw = setup_config(tmp_path)
    # The shared fixture's wall is 600 s against a 7200 s session -- a shape no
    # run has, because the session's grace alone (900 s) is longer than the
    # whole wall, so every replacement would be refused for want of wall. Each
    # arm states the wall it is about
    # (multivac_rsi.agent_cpu.replacement_session_allowance_s).
    task = tmp_path / "package" / "task.json"
    spec = json.loads(task.read_text(encoding="utf-8"))
    spec["budget"]["wall_s"] = wall_s
    if placement_timeout_s is not None:
        # The run level of the placement bound (gateway: unit > run > site >
        # default), which is one half of what one replacement attempt costs.
        spec.setdefault("extra", {})["placement_timeout_s"] = placement_timeout_s
    task.write_text(json.dumps(spec), encoding="utf-8")
    (tmp_path / "package" / "ops.py").write_text(OPS, encoding="utf-8")
    raw["agent"].update(transport="compute_worker", worker=worker_settings(),
                        # The fake unit exports no engine trace; this test is
                        # about the lease, not about evidence retention.
                        evidence={"native_trace": "disabled"})
    raw["task_setup"] = {"plugin": "loop-worker"}
    declared = {
        "schema_version": "multivac_rsi.loop_structure.v1",
        # One lap: the operation writes the same bytes every time, and a second
        # submission of them is refused by the monitor's anti-cheat, which would
        # end the loop on a refusal instead of its own condition.
        "rounds": 1,
        "selection": {"name": "pick", "plugin": "pick = package:ops.py:choose"},
        "positions": total({"change": [{"name": "mutate",
                                        "plugin": "mutate = package:ops.py:mutate",
                                        "outputs": ["candidate"]}]}),
        "available": ["gate"]}
    if with_loop:
        raw["loop"] = declared
    path.write_text(json.dumps(raw), encoding="utf-8")

    LoopSetup.rebound = []
    setup = LoopSetup if rebindable else _NotRebindable

    class Entry:
        name = "loop-worker"

        def load(self):
            return setup

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points",
                        lambda: {"multivac_rsi.task_setups": [Entry()]})
    made: list[OneLostWorker] = []

    def create(_resolver, options):
        made.append(OneLostWorker(options["options"]["root"]))
        return made[-1]

    monkeypatch.setattr("multivac_rsi.compute.resolver.ComputeBackendResolver.create", create)
    return RunConfig.load(path), made


class _NotRebindable(LoopSetup):
    """The same task without a re-binding: the run must be lost, not finished wrong."""
    rebind_worker = None


def events(config):
    return [json.loads(line) for line
            in (config.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]


def order_of(config, names):
    return [row["event"] for row in events(config) if row["event"] in names]


def test_a_configured_loops_worker_may_be_lost_before_its_session_and_the_run_still_ends(
        tmp_path, monkeypatch):
    config, made = loop_run(tmp_path, monkeypatch)
    report = run_from_config(config)
    [backend] = made

    # The order acc11o-1124a died in, now survived.
    assert order_of(config, {"loop_started", "loop_finished", "agent_worker_replaced",
                             "agent_session_end", "run_aborted"}) == [
        "loop_started", "loop_finished", "agent_worker_replaced", "agent_session_end"]
    assert report["ok"] is True
    assert report["loop"]["rounds_run"] == 1

    # One replacement, one preparation, and the session ran on the second lease.
    assert backend.runtime_leases == 2
    assert len(backend.lost) == 1
    assert backend.prepared == ["agent"]

    result = json.loads((config.run_dir / "control/result.json").read_text(encoding="utf-8"))
    assert result["verdict"]["ok"] is True
    assert result["verdict"]["stop"] != "staging_error"
    # The two fields that run reported as null after thirty completed attempts.
    assert result["candidate"] is not None
    assert result["held_out"] is not None


def test_the_replacement_is_bound_to_the_workspace_the_loop_ran_in(tmp_path, monkeypatch):
    """Not a fresh one: the candidates the laps produced are in that directory."""
    config, made = loop_run(tmp_path, monkeypatch)
    run_from_config(config)
    [backend] = made
    [replaced] = [row for row in events(config) if row["event"] == "agent_worker_replaced"]
    assert replaced["workspace_retained"] is True
    assert replaced["lease_id"] not in backend.lost
    # The task setup was asked about the replacement, once, with that lease.
    assert LoopSetup.rebound == [replaced["lease_id"]]
    # The task setup was asked about the replacement, and said it was this run's.
    assert (backend.workspace / "cand.txt").read_text(encoding="utf-8") == "improved"


def test_the_replacement_session_is_bounded_by_the_wall_that_is_left(tmp_path, monkeypatch):
    """A fresh lease does not get a fresh full-length session.

    acc11o-1124a asked for 543,600 s of session on a 540,000 s wall of which
    22.5 h was already spent; nothing bounded that, and a replacement inherited
    the bound computed before the loss. Here the wall (9000 s) is tighter than
    the session's limit (7200 s), so the replacement's session plus its grace
    must fit in the wall above the reserve -- never the whole limit again.
    """
    config, made = loop_run(tmp_path, monkeypatch, wall_s=9000)
    run_from_config(config)
    [backend] = made
    [replaced] = [row for row in events(config) if row["event"] == "agent_worker_replaced"]
    # The bound is recorded where the replacement is, in the run's own journal.
    assert replaced["session_spent_s"] > 0
    assert replaced["wall_left_s"] <= 9000
    # 9000 s of wall, 900 s of grace (a 7200 s limit), 1800 s reserved for
    # finalization: the session may have what is left and no more.
    assert max(backend.runtime_exec_timeouts) <= 9000 - 1800
    # ... and strictly less than an unbounded session would have been given.
    assert max(backend.runtime_exec_timeouts) < 7200 + 900


def test_a_wall_that_cannot_pay_for_a_replacement_refuses_it_and_says_so(tmp_path, monkeypatch):
    """Design 2-4, which c3dd32e7 did not implement: refuse, do not re-lease.

    With 1000 s of wall, a 900 s grace and 250 s kept back for finalization
    there is nothing left to run a session in. The old code took the lease
    anyway. The refusal is explicit and written where the replacements are
    counted -- a gate that is only printed is not applied.
    """
    config, made = loop_run(tmp_path, monkeypatch, wall_s=1000)
    with pytest.raises(Exception):
        run_from_config(config)
    [backend] = made
    assert backend.runtime_leases == 1, "no second lease may be taken on a spent wall"
    assert backend.prepared == []
    notes = [json.loads(line) for line
             in (config.run_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    refused = [row for row in notes
               if (row.get("data") or {}).get("operation") == "lost_worker_not_replaced"]
    assert len(refused) == 1, notes
    assert refused[0]["data"]["unprepared_type"] == "ValueError"
    assert "leaves no time for a replacement worker" in refused[0]["data"]["unprepared_reason"]
    assert refused[0]["charged"] is False
    # A refused replacement is still the ending of a run whose laps closed.
    result = json.loads((config.run_dir / "control/result.json").read_text(encoding="utf-8"))
    assert result["verdict"]["stop"] == "finalize_staging_error"
    assert result["verdict"]["ok"] is False


def test_a_wall_that_cannot_pay_for_the_attempt_itself_refuses_it_too(tmp_path, monkeypatch):
    """The window the review measured: wall left, but not enough to be worth it.

    3000 s of wall leaves about 1345 s above the reserve and the grace -- more
    than nothing, so the old gate took the lease, and less than the 1980 s one
    attempt costs (1800 s placement timeout + 180 s for the copy back), so the
    session it bought would have had no exec time at all. The refusal names the
    cost, because the number decides what a reader would change.
    """
    config, made = loop_run(tmp_path, monkeypatch, wall_s=3000)
    with pytest.raises(Exception):
        run_from_config(config)
    [backend] = made
    assert backend.runtime_leases == 1, "a wall that cannot pay for the attempt takes no lease"
    assert backend.prepared == []
    notes = [json.loads(line) for line
             in (config.run_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    refused = [row for row in notes
               if (row.get("data") or {}).get("operation") == "lost_worker_not_replaced"]
    assert len(refused) == 1, notes
    reason = refused[0]["data"]["unprepared_reason"]
    assert "leaves no time for a replacement worker" in reason
    assert "1980 s" in reason and "placement" in reason, reason
    result = json.loads((config.run_dir / "control/result.json").read_text(encoding="utf-8"))
    assert result["verdict"]["stop"] == "finalize_staging_error"


def test_the_floor_follows_the_bound_this_run_set_for_its_own_placement(tmp_path, monkeypatch):
    """The cost is asked of this run, not assumed from the role.

    The 9000 s arm above is affordable at the default half hour: about 6294 s
    above the reserve and the grace against a 1980 s cost, and it takes the
    lease. This run says a lease of its own may queue for 7000 s, so one
    attempt costs 7180 s and the same wall cannot pay for it. Nothing else
    about the run differs, so a floor that read the role's default instead of
    this run's bound would still admit it and this arm would stay green.
    """
    config, made = loop_run(tmp_path, monkeypatch, wall_s=9000,
                            placement_timeout_s={"agent": 7000})
    with pytest.raises(Exception):
        run_from_config(config)
    [backend] = made
    assert backend.runtime_leases == 1 and backend.prepared == []
    notes = [json.loads(line) for line
             in (config.run_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    refused = [row for row in notes
               if (row.get("data") or {}).get("operation") == "lost_worker_not_replaced"]
    assert len(refused) == 1, notes
    reason = refused[0]["data"]["unprepared_reason"]
    assert "7180 s" in reason and "7000 s placement timeout" in reason, reason


def test_a_run_with_no_loop_keeps_the_ordinary_staging_ending(tmp_path, monkeypatch):
    """The other half, at the run level: only a closed loop earns the new word.

    The same loss, the same refusal, in a run that declared no loop. Nothing was
    measured before this session, so the ending must stay the one that says the
    run never got going -- otherwise the new word marks every run and
    distinguishes nothing.
    """
    config, made = loop_run(tmp_path, monkeypatch, rebindable=False, with_loop=False)
    with pytest.raises(Exception):
        run_from_config(config)
    [backend] = made
    assert backend.runtime_leases == 1
    result = json.loads((config.run_dir / "control/result.json").read_text(encoding="utf-8"))
    assert result["verdict"]["failure_stage"] == "staging"
    assert result["verdict"]["stop"] == "staging_error"
    [ended] = [row for row in events(config) if row["event"] == "agent_session_end"]
    assert "loop_closed" not in ended and "rounds_run" not in ended


def test_a_task_with_no_rebinding_loses_the_run_rather_than_finishing_it_elsewhere(
        tmp_path, monkeypatch):
    """The refusal, end to end: one lease, no replacement, and an honest failure."""
    config, made = loop_run(tmp_path, monkeypatch, rebindable=False)
    with pytest.raises(Exception):
        run_from_config(config)
    [backend] = made
    assert backend.runtime_leases == 1
    assert backend.prepared == []
    result = json.loads((config.run_dir / "control/result.json").read_text(encoding="utf-8"))
    assert result["verdict"]["ok"] is False
    # The laps closed before this session, so the ending says so rather than
    # reading like a run that never got going.
    assert result["verdict"]["failure_stage"] == "finalize_staging"
    assert result["verdict"]["stop"] == "finalize_staging_error"
    # And it still rules out the one thing the old ending did rule out: the
    # staging copy is what starts the session, so no session ran part way.
    # Without this the stage fell into neither of _abort_ending's two sets and
    # the ending said "unknown", which is less than the stage knows.
    assert result["verdict"]["agent_stop"] == "not_started"
    monitor = json.loads((config.run_dir / "control/monitor_result.json").read_text(encoding="utf-8"))
    assert monitor["abort"]["session_started"] is False
    assert monitor["agent_session"]["session_stop"] == "not_started"
    [ended] = [row for row in events(config) if row["event"] == "agent_session_end"]
    assert ended["loop_closed"] is True
    assert ended["rounds_run"] == 1 and ended["laps_measured"] == 1
    # loop_stopped mirrors the loop's own record of why it stopped: this
    # loop ran out its declared rounds and nothing stopped it, so neither row
    # carries one (the journal drops a field whose value is None).
    [finished] = [row for row in events(config) if row["event"] == "loop_finished"]
    assert ("stopped" in finished) == ("loop_stopped" in ended)
    assert "loop_stopped" not in ended
