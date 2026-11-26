"""Run nodes: a run started from another run's startup node continues it exactly."""
import json
from pathlib import Path
import time

import pytest
from multivac_rsi.budget import Budget, Ledger, LedgerKind
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import LeaseId, LeaseReceipt, LeaseSpec, LeaseState, Requester, Role, Usage
from multivac_rsi.eval_broker import EvalBrokerError
from multivac_rsi.host import Host
from multivac_rsi import run_nodes
from multivac_rsi.run_config import RunConfig, run_from_config
from multivac_rsi.spec import BudgetSpec
from multivac_rsi.task_setups import configured
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from test_configured_task_setup import FakeEvaluation, _options, plugin, resolvable  # noqa: F401
from test_run_config import setup_config, worker_settings


class AdoptingEvaluation(FakeEvaluation):
    supports_reference_adoption = True

    def reference_adopted(self, reference_id, directory):
        self.calls.append(("adopted", reference_id, (Path(directory) / "backend_state.json").is_file()))


@pytest.fixture
def adopting(monkeypatch):
    created = []
    def load(name, options):
        created.append(AdoptingEvaluation(**options))
        return created[-1]
    monkeypatch.setattr(configured, "load_task_evaluation", load)
    resolvable(monkeypatch, AdoptingEvaluation)
    return created


def _receipt(lease, gpu_s):
    return LeaseReceipt(LeaseId(lease), Role.INFER, LeaseState.RELEASED, 0.0, 3.0, gpu_s, 1, Usage(), False)


# Configuration ---------------------------------------------------------------

def test_node_fork_and_storage_sections_parse_and_roundtrip(tmp_path):
    path, raw = setup_config(tmp_path)
    raw["agent"].update(transport="compute_worker", worker=worker_settings())
    raw.update(nodes={"record": ["startup"]}, fork={"source_run": "runs/a"}, storage={"max_run_bytes": 10})
    path.write_text(json.dumps(raw))
    config = RunConfig.load(path)
    assert config.nodes["keep"] == {"startup": True, "latest": 2} and config.nodes["max_node_bytes"] == 2 << 30
    assert config.fork == {"source_run": str(tmp_path / "runs/a"), "node": "startup", "allow_platform_change": False}
    assert config.storage["min_free_bytes"] == 300 << 30 and config.storage["max_run_bytes"] == 10
    again = tmp_path / "again.json"
    again.write_text(json.dumps(config.to_dict()))
    assert RunConfig.load(again).to_dict() == config.to_dict()


@pytest.mark.parametrize("section,value,message", [
    ("nodes", {"record": ["turn"]}, "nodes.record"),
    ("nodes", {"keep": {"latest": -1}}, "nodes.keep"),
    ("nodes", {"max_node_bytes": 0}, "max_node_bytes"),
    ("fork", {"node": "startup"}, "fork.source_run"),
    ("fork", {"source_run": "a", "allow_platform_change": "yes"}, "allow_platform_change"),
    ("storage", {"min_free_bytes": 10, "warn_free_bytes": 5}, "warn_free_bytes"),
    ("storage", {"floor": 1}, "unknown fields"),
])
def test_invalid_node_sections_are_rejected(tmp_path, section, value, message):
    path, raw = setup_config(tmp_path)
    raw[section] = value
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=message):
        RunConfig.load(path)


def test_nodes_require_a_compute_worker(tmp_path):
    path, raw = setup_config(tmp_path)
    raw["nodes"] = {"record": ["startup"]}
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="Compute worker"):
        RunConfig.load(path).check()


def test_config_identity_ignores_where_a_run_lives_but_not_what_it_does():
    def config(run_dir, snapshot, limit):
        return {"run_dir": run_dir, "package": snapshot + "/examples/task",
                "compute": {"options": {"root": run_dir + "/units", "name": "job-" + run_dir.rsplit("/", 1)[1]}},
                "agent": {"session_id": "s-" + run_dir, "worker": {"runtime_source_root": snapshot}},
                "task_setup": {"options": {"limit": limit}}, "nodes": {"record": ["startup"]}}
    first = run_nodes.config_identity(config("/runs/a", "/snap/one", 3))
    assert first == run_nodes.config_identity({**config("/runs/b", "/snap/two", 3), "fork": {"source_run": "/runs/a"}})
    assert first["compute"]["options"] == {"root": "{run_dir}/units", "name": "job-{run_id}"}
    assert first != run_nodes.config_identity(config("/runs/b", "/snap/one", 4))


# Budget ----------------------------------------------------------------------

def test_budget_inherits_node_usage_once_and_resumes_with_it(tmp_path):
    spec = BudgetSpec(wall_s=1000, gpu_s=500, llm_tokens=100, lease_count=10, max_concurrent_gpus=1)
    source = Budget(spec, Ledger())
    source.charge_lease(_receipt("eval-1", 40.0))
    source.charge_tokens(7, charge_id="call-1")
    charges = run_nodes._charge_rows(list(source.ledger))
    ledger = Ledger(tmp_path / "ledger.jsonl")
    budget = Budget(spec, ledger)
    started = budget.started_at_wall
    origin = {"run_id": "a", "node_id": "startup", "node_sha256": "x"}
    budget.inherit(charges, offset_s=120.0, origin=origin)
    remaining = budget.remaining()
    assert (remaining.gpu_s, remaining.llm_tokens, remaining.leases) == (460.0, 93, 9)
    assert budget.started_at_wall == pytest.approx(started - 120.0)
    assert budget.elapsed_s() >= 120.0
    assert budget.deadline_at_wall == pytest.approx(started - 120.0 + 1000)
    inherited = [entry for entry in ledger if entry.data.get("inherited_from") == origin and entry.kind != LedgerKind.NOTE]
    assert {entry.ref for entry in inherited} == {"inherited:eval-1", ""}
    resumed = Budget.resume(spec, Ledger(tmp_path / "ledger.jsonl", load_existing=True))
    assert resumed.remaining().leases == 9 and resumed.remaining().gpu_s == 460.0 and resumed.remaining().llm_tokens == 93
    assert resumed.started_at_wall == pytest.approx(budget.started_at_wall)
    with pytest.raises(ValueError):
        budget.inherit([{"kind": "note", "ref": "x"}], offset_s=0, origin=origin)


# Broker adoption ---------------------------------------------------------------

def _package(tmp_path):
    """One task package shared by the runs of a test."""
    if not (tmp_path / "run.json").exists():
        setup_config(tmp_path)
        (tmp_path / "package/solver.txt").write_text("initial solver")
        (tmp_path / "package/agent_protocol.md").write_text("Submit solver.txt and select a final attempt.")
    return tmp_path / "package"


def _run(tmp_path, name, options):
    """A Host with a bound configured setup, as a worker lease leaves it before the Agent starts."""
    from types import SimpleNamespace
    from multivac_rsi.task_package import load_task_package
    setup = ConfiguredTaskSetup(**options)
    package = setup.prepare_package(load_task_package(_package(tmp_path)))
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / ("units-" + name)), tmp_path / name,
                                  defer_evaluation=True)
    stage = setup.prepare_agent(host, package)
    mount = host.run_dir / "agent-child"
    mount.mkdir()
    setup.bind_worker(host, package, SimpleNamespace(host_mount_path=lambda lease: mount,
                                                     agent_mount_path=lambda lease: "/research/work"), "lease")
    return host, setup, package, stage


def test_baseline_before_agent_then_adoption_gives_the_same_reference(tmp_path, adopting):
    options = {**_options(tmp_path), "baseline_before_agent": True}
    host, setup, package, _stage = _run(tmp_path, "run-a", options)
    try:
        setup.before_agent(host, package)
        evidence = setup.node_evidence()
        assert set(evidence) == {"initial"}
        original = host.evaluation_session().submit_reference({"reference_id": "initial"}, requester=Requester.AGENT)
        assert original["status"] == "completed" and original["metrics"] == {"score": 0.75}
    finally:
        host.close()
        setup.close(host)
    evaluation = evidence["initial"]["evaluation_dir"]
    fork, fork_setup, fork_package, _stage = _run(tmp_path, "run-b", options)
    try:
        broker = fork.evaluation_session()
        directory = broker.adopt_reference("initial", evaluation)
        assert directory == fork.run_dir / "heval/evaluation_runs" / original["attempt_id"]
        assert json.loads((directory / "backend_state.json").read_text())["run_dir"] == str(directory)
        assert (directory / "adopted/backend_state.json").read_bytes() == (evaluation / "backend_state.json").read_bytes()
        assert broker.submit_reference({"reference_id": "initial"}, requester=Requester.AGENT) == original
        with pytest.raises(EvalBrokerError, match="already requested"):
            broker.adopt_reference("initial", evaluation)
        state = json.loads((fork.run_dir / "heval/broker_state.json").read_text())
        assert state["references"]["initial"]["attempt_id"] == original["attempt_id"]
    finally:
        fork.close()
        fork_setup.close(fork)
    # A resumed fork restores the adopted evaluation like any other.
    from multivac_rsi.eval_broker import EvalBroker
    resumed = EvalBroker.open_from_package(fork_package, workroot=fork.run_dir / "agent-child", run_dir=fork.run_dir / "heval",
                                           adapter_registry=fork_setup.registry, resume=True)
    assert resumed.attempt_status({"attempt_id": original["attempt_id"]})["metrics"] == {"score": 0.75}
    resumed.close()


@pytest.mark.parametrize("tamper", ["metrics", "reference"])
def test_adoption_refuses_changed_evidence_or_a_different_reference(tmp_path, adopting, tamper):
    options = {**_options(tmp_path), "baseline_before_agent": True}
    host, setup, package, _stage = _run(tmp_path, "run-a", options)
    try:
        setup.before_agent(host, package)
        evaluation = setup.node_evidence()["initial"]["evaluation_dir"]
    finally:
        host.close()
        setup.close(host)
    copy = tmp_path / "evidence"
    copy.mkdir()
    state = json.loads((evaluation / "backend_state.json").read_text())
    if tamper == "metrics":
        state["receipt"]["metrics"]["score"] = 0.99  # the seal no longer matches
    (copy / "backend_state.json").write_text(json.dumps(state))
    fork, fork_setup, fork_package, _stage = _run(tmp_path, "run-b", options)
    if tamper == "reference":
        # This run froze different reference content than the node evaluated.
        fork.evaluation_session()._reference_candidates["initial"] = (fork_setup.reference_paths["initial"], "0" * 64)
    try:
        with pytest.raises(EvalBrokerError, match="cannot be adopted" if tamper == "metrics" else "different target"):
            fork.evaluation_session().adopt_reference("initial", copy)
        assert not (fork.run_dir / "heval/evaluation_runs" / state["target"]["execution_context"]["attempt_id"]).exists()
    finally:
        fork.close()
        fork_setup.close(fork)


# Whole runs --------------------------------------------------------------------

def _config(tmp_path, name, **sections):
    """The same configured run under another run directory, plus its own sections."""
    _package(tmp_path)
    raw = json.loads((tmp_path / "run.json").read_text())
    raw["agent"].update(transport="compute_worker", worker=worker_settings(), session_id="agent-session")
    raw["task_setup"] = {"plugin": "configured", "options": {**_options(tmp_path), "baseline_before_agent": True}}
    raw.update(run_dir=name, nodes={"record": ["startup"]}, **sections)
    (tmp_path / (name + ".json")).write_text(json.dumps(raw))
    return RunConfig.load(tmp_path / (name + ".json"))


@pytest.fixture
def whole_runs(tmp_path, monkeypatch, adopting):
    """Configured runs on a local backend; the Agent fake measures what it starts from."""
    class Backend(LocalProcessBackend):
        def __init__(self, root):
            super().__init__(root)
            self.workspace = Path(root).parent / "rsi-mount"
        def host_mount_path(self, handle):
            return self.workspace
        def agent_mount_path(self, handle):
            return "/workspace/mount_space"
        def provision(self, req):
            self.workspace.mkdir(exist_ok=True)
            return super().provision(req)
    class Entry:
        name = "configured"
        def load(self):
            return ConfiguredTaskSetup
    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {"multivac_rsi.task_setups": [Entry()]})
    monkeypatch.setattr("multivac_rsi.compute.resolver.ComputeBackendResolver.create",
                        lambda _, raw: Backend(raw["options"]["root"]))
    seen = []
    def launch(host, spec, worker, *, stage_dir, on_ready, continuation=None, finalize_context=None):
        compute = host.host_compute()
        lease = compute.request(LeaseSpec(Role.AGENT, worker["image"], 60, gpu=0, cpu=1, mem_gb=1))
        compute.wait(lease, "READY", 1)
        try:
            inherited = on_ready(compute, lease)
            broker = host.evaluation_session()
            view = {"inherited": inherited, "remaining": host.budget.remaining(),
                    "started_at_wall": host.budget.started_at_wall, "agent_start": time.time(),
                    "broker_elapsed": time.time() - broker._started_at_wall,
                    "reference": broker.submit_reference({"reference_id": "initial"}, requester=Requester.AGENT)}
            (broker.workroot / "solver.txt").write_text("improved solver")
            ack = broker.submit_attempt({"kind": "code", "path": "solver.txt"}, requester=Requester.AGENT)
            view["attempt"] = broker.wait_attempt({"attempt_id": ack["attempt_id"], "timeout_s": 5})
            broker.request_final({"attempt_id": ack["attempt_id"]})
            seen.append(view)
            return {"ok": True, "stop": "agent"}
        finally:
            compute.release(lease)
    monkeypatch.setattr("multivac_rsi.agent_worker.run_configured_worker", launch)
    return seen


def test_a_run_from_the_startup_node_continues_like_the_original(tmp_path, monkeypatch, whole_runs):
    original_before_agent = ConfiguredTaskSetup.before_agent
    def expensive(self, host, package, *, fork=None):
        original_before_agent(self, host, package, fork=fork)
        if fork is None:
            # What a served reference evaluation costs: a GPU lease and wall time.
            host.budget.charge_lease(_receipt("serve-reference", 30.0))
            time.sleep(1.0)
    monkeypatch.setattr(ConfiguredTaskSetup, "before_agent", expensive)
    straight = _config(tmp_path, "run-a")
    assert run_from_config(straight)["ok"] is True
    node = run_nodes.load_node(straight.run_dir / "control/nodes/startup")
    assert node["phase_wall_s"] >= 1.0 and [row["ref"] for row in node["charges"]] == ["serve-reference"]
    assert set(node["references"]) == {"initial"} and node["parent"] is None

    fork = _config(tmp_path, "run-b", fork={"source_run": "run-a"})
    assert run_from_config(fork)["ok"] is True
    before, after = whole_runs
    # The Agent sees the same measured reference, budget and elapsed time.
    assert after["reference"] == before["reference"]
    assert after["reference"]["status"] == "completed" and after["reference"]["metrics"] == {"score": 0.75}
    assert (after["remaining"].leases, after["remaining"].gpu_s) == (before["remaining"].leases, before["remaining"].gpu_s)
    assert before["inherited"] is None and after["inherited"] == node["phase_wall_s"]
    assert after["agent_start"] - after["started_at_wall"] >= node["phase_wall_s"]
    assert after["broker_elapsed"] >= node["phase_wall_s"]
    assert after["attempt"]["status"] == before["attempt"]["status"] == "completed"
    journal = (fork.run_dir / "monitor_trajectory.jsonl").read_text()
    assert '"run_forked"' in journal and '"reference_adopted"' in journal
    # The fork's own startup node carries the same evidence forward.
    carried = run_nodes.load_node(fork.run_dir / "control/nodes/startup")
    assert carried["charges"] == node["charges"] and carried["references"] == node["references"]
    assert carried["parent"]["sha256"] == node["sha256"] and carried["phase_wall_s"] >= node["phase_wall_s"]

    again = _config(tmp_path, "run-c", fork={"source_run": "run-b"})
    assert run_from_config(again)["ok"] is True
    assert whole_runs[2]["reference"] == before["reference"]
    assert whole_runs[2]["remaining"].leases == before["remaining"].leases


@pytest.mark.parametrize("change,message", [
    ("config", "configuration differs"), ("seal", "differs from its seal"), ("self", "its own node"),
    ("platform", "platform snapshot differs"),
])
def test_a_fork_that_would_not_continue_the_same_run_is_refused_before_compute(tmp_path, monkeypatch, whole_runs,
                                                                              change, message):
    straight = _config(tmp_path, "run-a")
    assert run_from_config(straight)["ok"] is True
    sections = {"fork": {"source_run": "run-a" if change != "self" else "run-b"}}
    fork = _config(tmp_path, "run-b", **sections)
    if change == "config":
        raw = fork.to_dict()
        raw["task_setup"]["options"]["evaluation"]["options"]["limit"] = 4
        (tmp_path / "run-b.json").write_text(json.dumps(raw))
        fork = RunConfig.load(tmp_path / "run-b.json")
    elif change == "seal":
        state = straight.run_dir / "control/nodes/startup/references/initial/backend_state.json"
        state.write_text(state.read_text().replace("0.75", "0.95"))
    elif change == "platform":
        from dataclasses import replace
        fork = replace(fork, worker={**dict(fork.worker), "runtime_source_root": "/opt/another-snapshot"})
    def unexpected(*args, **kwargs):
        raise AssertionError("a refused fork must not create compute")
    monkeypatch.setattr("multivac_rsi.compute.resolver.ComputeBackendResolver.create", unexpected)
    with pytest.raises(ValueError, match=message):
        run_from_config(fork)
    assert not (fork.run_dir / "ledger.jsonl").exists()


def test_node_is_skipped_when_it_could_not_be_continued_exactly(tmp_path, monkeypatch, whole_runs):
    monkeypatch.setattr("multivac_rsi.storage.free_bytes", lambda path: 1)
    straight = _config(tmp_path, "run-a", storage={"min_free_bytes": 10, "warn_free_bytes": 10})
    assert run_from_config(straight)["ok"] is True
    assert not (straight.run_dir / "control/nodes/startup").exists()
    assert '"run_node_skipped"' in (straight.run_dir / "monitor_trajectory.jsonl").read_text()


def test_node_retention_keeps_startup_pinned_and_latest(tmp_path):
    root = tmp_path / "run" / run_nodes.NODES_DIR
    for index, (name, kind) in enumerate([("startup", "startup"), ("t1", "turn"), ("t2", "turn"),
                                          ("t3", "turn"), ("t4", "turn")]):
        (root / name).mkdir(parents=True)
        (root / name / "node.json").write_text(json.dumps({"kind": kind, "recorded_at": index, "bytes": 1}))
    (root / "t1" / run_nodes.PIN).write_text("{}")
    removed = run_nodes.prune(tmp_path / "run", {"startup": True, "latest": 2})
    assert removed == ["t2"]
    assert sorted(item["node_id"] for item in run_nodes.list_nodes(tmp_path / "run")) == ["startup", "t1", "t3", "t4"]
    assert run_nodes.prune(tmp_path / "run", {"startup": False, "latest": 0}) == ["startup", "t3", "t4"]


def test_session_time_counts_lease_startup_and_inherited_node_time(gpu_host, tmp_path, monkeypatch):
    from multivac_rsi.agent_cpu import run_agent_cpu_worker
    home = tmp_path / "home"
    home.mkdir()
    backend = gpu_host.backend
    original = backend.exec
    seen = {}
    def capture(handle, argv, env, timeout_s):
        if "multivac_rsi.runner.main" in " ".join(argv):
            seen.update(timeout=timeout_s, deadline=float(env["RSI_SESSION_DEADLINE_AT"]))
        return original(handle, argv, env, timeout_s)
    monkeypatch.setattr(backend, "exec", capture)
    began = time.time()
    run_agent_cpu_worker(
        gpu_host.host_compute(), harness="dsh", prompt="node", timeout_s=1200, session_grace_s=100,
        image="registry.example/agent@sha256:" + "a" * 64,
        gate_endpoint="tcp://127.0.0.1:9400", gate_token="tok", advertise_host="10.0.0.2",
        host_home=home, evidence_dir=tmp_path / "evid", on_ready=lambda compute, lease: 300.0,
        env={"RSI_TURN_TIMEOUT_S": "0", "RSI_CODEX_COMPUTE_HINT": "0", "RSI_LLM_API_KEY": "sk-test"},
    )
    # 1200 s less 300 s the node already spent, plus the 100 s grace on the exec only.
    assert 990 <= seen["timeout"] <= 1000
    assert began + 900 - 5 <= seen["deadline"] <= time.time() + 900
