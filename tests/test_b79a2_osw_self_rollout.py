"""Batch 79a-2: bounded offline OSWorld CUA self-rollout TaskAction (cua_rollout)."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
import json
from pathlib import Path
import stat
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.heldout_guard import record_fingerprints
from multivac_rsi.task_actions import TaskActionPreExecutionError, TaskActionRegistry
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup


REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REPO_ROOT / "examples" / "task_packages" / "osworld_harness"
RUN_CONFIGS = REPO_ROOT / "examples" / "run_configs"
WEIGHTS_CFG = RUN_CONFIGS / "self_osworld_weights_27b.json"

self_rollout = importlib.import_module("multivac_rsi_evals_osworld.self_rollout")
runner_mod = importlib.import_module("multivac_rsi_evals_osworld.runner")
seal_mod = importlib.import_module("multivac_rsi_evals_osworld.trajectory_seal")

PNG = b"\x89PNG\r\n\x1a\n" + b"x" * 64
MP4_VALID = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2avc1mp41" + b"\x00" * 64


class _Journal:
    def __init__(self):
        self.events = []

    def append(self, event, **fields):
        self.events.append({"event": event, **fields})


def _make_harness(root: Path) -> Path:
    h = root / "harness"
    h.mkdir(parents=True, exist_ok=True)
    (h / "AGENTS.md").write_text("Observe the screenshot and emit one JSON action.\n", encoding="utf-8")
    return h


def _make_task_file(path: Path, *, task_id: str, instruction: str = "Open terminal", config=None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "id": task_id,
        "snapshot": "os",
        "instruction": instruction,
        "config": [] if config is None else config,
        "evaluator": {"func": "exact_match"},
    }
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return path


def _make_request(workspace: Path, rel: str, payload: dict) -> str:
    target = workspace / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return rel


def _fake_settings() -> runner_mod.RunnerSettings:
    return runner_mod.RunnerSettings(
        vm_image="example/vm@sha256:" + "a" * 64,
        env_image="example/env@sha256:" + "b" * 64,
        path_to_vm="/vm/disk.qcow2",
        max_steps=50,
        task_timeout_s=1800,
        history_steps=3,
        network="default",
        egress=None,
    )


def _make_env(tmp_path: Path, *, runner_factory=None, training_action=None,
              image_input: bool = True, task_sets=None, wall_s: int = 600):
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    workspace = tmp_path / "workspace"
    (workspace / "synthetic_tasks").mkdir(parents=True, exist_ok=True)
    (workspace / "data").mkdir(parents=True, exist_ok=True)
    source_root = tmp_path / "osworld_src"
    (source_root / "desktop_env").mkdir(parents=True, exist_ok=True)
    harness_path = _make_harness(tmp_path)
    base_model = tmp_path / "base_model"
    base_model.mkdir(parents=True, exist_ok=True)
    (base_model / "config.json").write_text("{}\n", encoding="utf-8")

    journal = _Journal()
    driver_spec = AgentDriverSpec(
        kind="local_serve",
        base_url="http://127.0.0.1:8000/v1",
        model="qwen3-8-27b-driver",
        timeout_s=300,
        api_protocol="chat_completions",
        output_limit_parameter="max_tokens",
        image_input=image_input,
    )
    managed_spec = SimpleNamespace(
        driver=driver_spec,
        driver_transport={
            "kind": "budgeted_proxy",
            "bounds_plugin": "declared-api-limits",
            "options": {"max_output_tokens": 8192},
            "listen_host": "0.0.0.0",
            "advertise_host": "127.0.0.1",
            "port": 0,
            "delivery": "tcp",
        },
    )
    host = SimpleNamespace(
        run_dir=run_dir,
        _managed_driver_spec=managed_spec,
        trajectory_journal=lambda: journal,
        training_action=lambda: training_action,
    )
    plugin = SimpleNamespace(
        container_host=SimpleNamespace(kind="fake_container_host"),
        container_unit={"image": "example/unit@sha256:" + "c" * 64, "cpu": 4, "mem_gb": 16, "wall_s": 3600},
        source_root=source_root,
        harness_path=harness_path,
        base_model=base_model,
        settings=_fake_settings(),
        driver=driver_spec.to_dict(),
        driver_transport=dict(managed_spec.driver_transport),
        serve=SimpleNamespace(served_model="osworld-target"),
        task_sets=task_sets,
    )
    setup = SimpleNamespace(workspace=workspace, plugin=plugin)
    action = self_rollout.create(
        host=host,
        setup=setup,
        max_tasks=4,
        max_steps=12,
        max_parallel=2,
        wall_s=wall_s,
        task_timeout_s=300,
        runner_factory=runner_factory,
    )
    return action, host, setup, workspace, journal


# ----------------------------------------------------------- config & wiring
def test_self_osworld_weights_config_wires_cua_rollout_and_writable_surface():
    cfg = json.loads(WEIGHTS_CFG.read_text(encoding="utf-8"))
    ts_opts = cfg["task_setup"]["options"]

    actions = ts_opts["actions"]
    assert "cua_rollout" in actions
    spec = actions["cua_rollout"]
    assert spec["plugin"] == "cua_rollout"
    opts = spec["options"]
    assert opts["input_root"] == "synthetic_tasks"
    assert opts["output_root"] == "data/self_rollouts"
    assert 1 <= opts["max_tasks"] <= self_rollout.MAX_HARD_TASKS
    assert 1 <= opts["max_steps"] <= self_rollout.MAX_HARD_STEPS
    assert 1 <= opts["max_parallel"] <= self_rollout.MAX_HARD_PARALLEL

    writable = ts_opts["workspace"]["writable"]
    assert {"path": "synthetic_tasks", "mode": "777"} in writable
    assert any(item["path"] == "data" for item in writable)
    assert "cua_rollout" in ts_opts["agent"]["inventory"]["self_rollout_action"]

    # All three OSWorld weights configs declare image_input=True and --limit-mm-per-prompt
    for name in (
        "self_osworld_weights_27b.json",
        "accept_05_osworld_layer2_weights_qwen27b_dsh.json",
        "smoke_accept_05_osworld_layer2_weights_qwen27b_dsh.json",
    ):
        raw = json.loads((RUN_CONFIGS / name).read_text(encoding="utf-8"))
        assert raw["agent"]["driver"]["image_input"] is True, name
        sargs = raw["driver_service"]["options"]["server_args"]
        assert "--limit-mm-per-prompt" in sargs, name

    # Verify ConfiguredTaskSetup accepts and resolves the package-local action plugin cleanly
    setup = ConfiguredTaskSetup(
        evaluation={"plugin": "osworld-weights"},
        actions=ts_opts["actions"],
    )
    factory = setup._load_action_factory("cua_rollout", spec["plugin"], package_root=PACKAGE_ROOT)
    assert callable(factory)
    assert setup.actions_config["cua_rollout"]["plugin"] == spec["plugin"]


def test_task_action_registry_accepts_cua_rollout(tmp_path):
    action, _, _, _, _ = _make_env(tmp_path)
    reg = TaskActionRegistry({"cua_rollout": action})
    desc = reg.describe()
    assert [a["name"] for a in desc["actions"]] == ["cua_rollout"]
    assert set(desc["actions"][0]["operations"]) == {"submit", "execute", "status", "wait"}
    reg.close()


# ------------------------------------------- confinement, egress & heldout guard
def test_submit_refuses_path_escapes_symlinks_egress_nonlist_config_and_overcap(tmp_path):
    action, _, _, ws, _ = _make_env(tmp_path)
    _make_task_file(ws / "synthetic_tasks/t1.json", task_id="syn-01")
    _make_task_file(ws / "data/outside.json", task_id="syn-out")

    # Request outside synthetic_tasks/
    _make_request(ws, "data/req.json", {"schema_version": self_rollout.SCHEMA_VERSION, "tasks": ["synthetic_tasks/t1.json"]})
    with pytest.raises(TaskActionPreExecutionError):
        action.call("submit", {"path": "data/req.json"})

    # Path traversal
    with pytest.raises(TaskActionPreExecutionError):
        action.call("submit", {"path": "synthetic_tasks/../data/req.json"})

    # Symlinked task file
    sym = ws / "synthetic_tasks/sym_task.json"
    sym.symlink_to(ws / "data/outside.json")
    _make_request(ws, "synthetic_tasks/req_sym.json", {"schema_version": self_rollout.SCHEMA_VERSION, "tasks": ["synthetic_tasks/sym_task.json"]})
    with pytest.raises(TaskActionPreExecutionError):
        action.call("submit", {"path": "synthetic_tasks/req_sym.json"})

    # Task requiring internet download (egress) refused BEFORE any VM launch
    _make_task_file(
        ws / "synthetic_tasks/t_dl.json",
        task_id="syn-dl",
        config=[{"type": "download", "parameters": {"files": [{"url": "https://example.invalid/a"}]}}],
    )
    _make_request(ws, "synthetic_tasks/req_dl.json", {"schema_version": self_rollout.SCHEMA_VERSION, "tasks": ["synthetic_tasks/t_dl.json"]})
    with pytest.raises(TaskActionPreExecutionError):
        action.call("submit", {"path": "synthetic_tasks/req_dl.json"})

    # Non-list config bypass refused fail-closed
    for bad_idx, bad_cfg in enumerate([{"type": "download"}, "download", [123]]):
        rel_t = f"synthetic_tasks/t_badcfg_{bad_idx}.json"
        _make_task_file(ws / rel_t, task_id=f"syn-badcfg-{bad_idx}", config=bad_cfg)
        rel_r = f"synthetic_tasks/req_badcfg_{bad_idx}.json"
        _make_request(ws, rel_r, {"schema_version": self_rollout.SCHEMA_VERSION, "tasks": [rel_t]})
        with pytest.raises(TaskActionPreExecutionError):
            action.call("submit", {"path": rel_r})

    # Non-string candidate_id refused fail-closed
    _make_request(ws, "synthetic_tasks/req_badcid.json", {
        "schema_version": self_rollout.SCHEMA_VERSION,
        "tasks": ["synthetic_tasks/t1.json"],
        "candidate_id": 12345,
    })
    with pytest.raises(TaskActionPreExecutionError):
        action.call("submit", {"path": "synthetic_tasks/req_badcid.json"})

    # Over max_tasks (cap=4)
    paths = []
    for i in range(5):
        p = f"synthetic_tasks/extra_{i}.json"
        _make_task_file(ws / p, task_id=f"extra-{i}")
        paths.append(p)
    _make_request(ws, "synthetic_tasks/req_many.json", {"schema_version": self_rollout.SCHEMA_VERSION, "tasks": paths})
    with pytest.raises(TaskActionPreExecutionError):
        action.call("submit", {"path": "synthetic_tasks/req_many.json"})
    action.close()


def test_text_only_shared_driver_is_refused_before_vm_launch(tmp_path):
    action, _, _, ws, _ = _make_env(tmp_path, image_input=False)
    _make_task_file(ws / "synthetic_tasks/t1.json", task_id="syn-01")
    _make_request(
        ws,
        "synthetic_tasks/req_textonly.json",
        {"schema_version": self_rollout.SCHEMA_VERSION, "tasks": ["synthetic_tasks/t1.json"]},
    )
    with pytest.raises(TaskActionPreExecutionError) as exc:
        action.call("submit", {"path": "synthetic_tasks/req_textonly.json"})
    assert exc.value.failure.code == "capability_unsupported"
    action.close()


def test_heldout_guard_refuses_leaks_and_missing_record_when_heldout_split_exists(tmp_path):
    # Case 1: heldout_fingerprints.json present -> matching string/file refused
    action, host, _, ws, journal = _make_env(tmp_path / "case1")
    secret_task = _make_task_file(
        ws / "synthetic_tasks/leaked.json",
        task_id="syn-leak",
        instruction="Solve secret heldout-unique-marker-7741",
    )
    record_fingerprints(
        host.run_dir,
        [{
            "id": "os__heldout-99",
            "split": "domains_n3_v1",
            "strings": ["heldout-unique-marker-7741"],
            "files": [{"sha256": hashlib.sha256(secret_task.read_bytes()).hexdigest()}],
        }],
        source="osworld",
    )
    _make_request(
        ws,
        "synthetic_tasks/req_leak.json",
        {"schema_version": self_rollout.SCHEMA_VERSION, "tasks": ["synthetic_tasks/leaked.json"]},
    )
    with pytest.raises(TaskActionPreExecutionError) as exc:
        action.call("submit", {"path": "synthetic_tasks/req_leak.json"})
    assert "heldout-99" not in str(exc.value)
    assert any(ev["event"] == "osworld_self_rollout_heldout_refused" for ev in journal.events)
    assert not list((host.run_dir / "self_rollouts").glob("*"))
    action.close()

    # Case 2: plugin.task_sets has held-out tasks, but control/heldout_fingerprints.json is absent -> fail closed!
    fake_heldout_task = SimpleNamespace(category="os", task_id="heldout-task-01", sha256="a" * 64)
    fake_sets = SimpleNamespace(
        splits=("practice_n1_v1", "domains_n3_v1"),
        gate="practice_n1_v1",
        of=lambda split: [fake_heldout_task] if split == "domains_n3_v1" else [],
    )
    action2, host2, _, ws2, journal2 = _make_env(tmp_path / "case2", task_sets=fake_sets)
    _make_task_file(ws2 / "synthetic_tasks/clean.json", task_id="syn-clean")
    _make_request(
        ws2,
        "synthetic_tasks/req_clean.json",
        {"schema_version": self_rollout.SCHEMA_VERSION, "tasks": ["synthetic_tasks/clean.json"]},
    )
    with pytest.raises(TaskActionPreExecutionError) as exc2:
        action2.call("submit", {"path": "synthetic_tasks/req_clean.json"})
    assert exc2.value.failure.code == "permission_denied"
    assert any(ev["event"] == "osworld_self_rollout_heldout_record_missing" for ev in journal2.events)
    assert not list((host2.run_dir / "self_rollouts").glob("*"))
    action2.close()


def test_output_dir_refuses_internal_workspace_symlinks(tmp_path):
    ws = tmp_path / "ws"
    (ws / ".rsi").mkdir(parents=True)
    (ws / "data").mkdir(parents=True)

    # Symlink at data/self_rollouts -> .rsi
    (ws / "data/self_rollouts").symlink_to(ws / ".rsi")
    with pytest.raises(seal_mod.TrajectorySealError):
        self_rollout._prepare_confined_output_dir(ws, "data/self_rollouts", "m1")

    # Symlink at data/self_rollouts/<method_id> -> .rsi
    (ws / "data/self_rollouts").unlink()
    (ws / "data/self_rollouts").mkdir()
    (ws / "data/self_rollouts/m2").symlink_to(ws / ".rsi")
    with pytest.raises(seal_mod.TrajectorySealError):
        self_rollout._prepare_confined_output_dir(ws, "data/self_rollouts", "m2")
    assert list((ws / ".rsi").iterdir()) == []


# ------------------------------------------- Phase-1 & Phase-2 E2E execution
def test_phase1_shared_driver_rollout_enforces_network_none_metering_and_publishes(tmp_path, monkeypatch):
    observed = {"settings": [], "endpoints": [], "purposes": [], "deliveries": []}

    class _FakeRunner:
        def __init__(self, settings, *, source_root, task_root, containers):
            observed["settings"].append(settings)
            self.task_root = Path(task_root)

        def evaluate(self, harness_path, tasks, endpoint, *, record_dir, trajectory_root):
            observed["endpoints"].append(endpoint)
            results = []
            for task in tasks:
                assert (self.task_root / task.task_path).is_file()
                tdir = Path(trajectory_root) / runner_mod.task_record_dirname(task) / seal_mod.TRAJECTORY_DIRNAME
                tdir.mkdir(parents=True, exist_ok=True)
                (tdir / "step-000.png").write_bytes(PNG)
                (tdir / "step-000.json").write_text(json.dumps({"step": 0}), encoding="utf-8")
                (tdir / "trajectory.mp4").write_bytes(MP4_VALID)
                results.append(
                    runner_mod.TaskResult(
                        category=task.category,
                        task_id=task.task_id,
                        score=1.0,
                        scored=True,
                        steps=1,
                        elapsed_s=1.2,
                    )
                )
            return results

    @contextmanager
    def _fake_container_leases(container_host, unit, *, count, label):
        items = []
        for idx in range(count):
            mount = tmp_path / f"mount_{idx}"
            mount.mkdir(parents=True, exist_ok=True)
            compute = SimpleNamespace(
                host_mount_path=lambda _l, m=mount: m,
                agent_mount_path=lambda _l, m=mount: str(m),
            )
            items.append((compute, SimpleNamespace(id=f"lease-{idx}"), SimpleNamespace(id=f"box-{idx}")))
        yield items

    @contextmanager
    def _fake_budgeted_endpoint(host, driver_spec, transport, *, shared_root, consumer_shared_root, purpose):
        observed["purposes"].append(purpose)
        observed["deliveries"].append(transport["delivery"])
        yield SimpleNamespace(
            base_url="http://127.0.0.1:0/v1",
            api_key="scoped-key",
            model=driver_spec.model,
            scope_id="scope-1",
            operation="/chat/completions",
            delivery="shared_file",
            bridge_root=str(consumer_shared_root),
        )

    monkeypatch.setattr(self_rollout, "container_leases", _fake_container_leases)
    monkeypatch.setattr(self_rollout, "budgeted_endpoint", _fake_budgeted_endpoint)

    action, host, _, ws, _ = _make_env(tmp_path, runner_factory=_FakeRunner)
    record_fingerprints(
        host.run_dir,
        [{"id": "os__heldout-01", "split": "domains_n3_v1", "strings": ["unrelated-heldout-sentinel"]}],
        source="osworld",
    )
    _make_task_file(ws / "synthetic_tasks/t1.json", task_id="syn-01", instruction="Open LibreOffice Calc")
    _make_task_file(ws / "synthetic_tasks/t2.json", task_id="syn-02", instruction="Create a text note")
    _make_request(
        ws,
        "synthetic_tasks/batch.json",
        {
            "schema_version": self_rollout.SCHEMA_VERSION,
            "tasks": ["synthetic_tasks/t1.json", "synthetic_tasks/t2.json"],
            "max_steps": 99,  # must be clamped to action max_steps=12
            "max_parallel": 2,
            "batch_id": "b01",
        },
    )

    sub = action.call("submit", {"path": "synthetic_tasks/batch.json", "request_id": "req-1"})
    assert sub["state"] == "submitted"
    assert sub["max_steps"] == 12
    assert sub["model_source"] == "shared_driver"
    assert sub["heldout_guard"]["checked"] is True

    # Idempotent retry with same request_id returns same method_id
    sub2 = action.call("submit", {"path": "synthetic_tasks/batch.json", "request_id": "req-1"})
    assert sub2["method_id"] == sub["method_id"]

    action.call("execute", {"method_id": sub["method_id"]})
    final = action.call("wait", {"method_id": sub["method_id"], "timeout_s": 30})
    assert final["state"] == "completed"
    assert final["published_tasks"] == 2
    assert final["videos_written"] == 2
    assert final["scored_tasks"] == 2

    # Guardrail verification: network="none", egress=None, shared_file metered proxy
    assert observed["settings"]
    for st in observed["settings"]:
        assert st.network == "none"
        assert st.egress is None
        assert st.max_steps == 12
    assert observed["purposes"] == [self_rollout.PURPOSE, self_rollout.PURPOSE]
    assert observed["deliveries"] == ["shared_file", "shared_file"]
    assert all(ep.transport == "shared_file" for ep in observed["endpoints"])

    out_dir = ws / final["output_dir"]
    round_meta = json.loads((out_dir / "round.json").read_text(encoding="utf-8"))
    assert len(round_meta["tasks"]) == 2
    assert round_meta["model_source"] == "shared_driver"
    for name in round_meta["tasks"]:
        vid = out_dir / name / "trajectory.mp4"
        assert vid.read_bytes() == MP4_VALID
        assert stat.S_IMODE(vid.stat().st_mode) == seal_mod.PUBLISHED_FILE_MODE
    action.close()


def test_wall_s_deadline_stops_launching_remaining_tasks_for_single_worker(tmp_path, monkeypatch):
    clock = {"now": 1000.0}
    ran = []

    class _ClockRunner:
        def __init__(self, settings, *, source_root, task_root, containers):
            pass

        def evaluate(self, harness_path, tasks, endpoint, *, record_dir, trajectory_root):
            res = []
            for task in tasks:
                ran.append(task.task_id)
                clock["now"] += 70.0  # first task exhausts wall_s=60 deadline
                tdir = Path(trajectory_root) / runner_mod.task_record_dirname(task) / seal_mod.TRAJECTORY_DIRNAME
                tdir.mkdir(parents=True, exist_ok=True)
                (tdir / "step-000.png").write_bytes(PNG)
                (tdir / "step-000.json").write_text(json.dumps({"step": 0}), encoding="utf-8")
                res.append(runner_mod.TaskResult(task.category, task.task_id, 1.0, True, 1, 1.0))
            return res

    @contextmanager
    def _fake_leases(container_host, unit, *, count, label):
        m = tmp_path / "m_wall"
        m.mkdir(exist_ok=True)
        c = SimpleNamespace(host_mount_path=lambda _l: m, agent_mount_path=lambda _l: str(m))
        yield [(c, SimpleNamespace(id="l0"), SimpleNamespace(id="b0"))]

    @contextmanager
    def _fake_ep(host, driver_spec, transport, *, shared_root, consumer_shared_root, purpose):
        yield SimpleNamespace(
            base_url="http://127.0.0.1:0/v1", api_key="k", model=driver_spec.model,
            scope_id="s", operation="/chat/completions", delivery="shared_file",
            bridge_root=str(consumer_shared_root),
        )

    monkeypatch.setattr(self_rollout.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(self_rollout, "container_leases", _fake_leases)
    monkeypatch.setattr(self_rollout, "budgeted_endpoint", _fake_ep)

    action, _, _, ws, _ = _make_env(tmp_path, runner_factory=_ClockRunner, wall_s=60)
    _make_task_file(ws / "synthetic_tasks/w1.json", task_id="wall-01")
    _make_task_file(ws / "synthetic_tasks/w2.json", task_id="wall-02")
    _make_request(
        ws, "synthetic_tasks/req_wall.json",
        {"schema_version": self_rollout.SCHEMA_VERSION,
         "tasks": ["synthetic_tasks/w1.json", "synthetic_tasks/w2.json"], "max_parallel": 1},
    )
    sub = action.call("submit", {"path": "synthetic_tasks/req_wall.json"})
    action.call("execute", {"method_id": sub["method_id"]})
    final = action.call("wait", {"method_id": sub["method_id"], "timeout_s": 10})
    assert final["state"] == "completed"
    assert ran == ["wall-01"]
    assert final["published_tasks"] == 1
    action.close()


def test_phase2_candidate_id_serves_completed_training_adapter_and_refuses_unknown_or_abandoned(tmp_path, monkeypatch):
    adapter_dir = tmp_path / "frozen_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": 8, "peft_type": "LORA"}), encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")

    fake_training = SimpleNamespace(
        _lock=None,
        _jobs={
            "train-job-1": {
                "state": "completed",
                "abandoned": False,
                "candidate": SimpleNamespace(id="cand-1", artifacts=["art-1"]),
            },
            "train-job-abandoned": {
                "state": "completed",
                "abandoned": True,
                "candidate": SimpleNamespace(id="cand-ab", artifacts=["art-ab"]),
            },
            "train-job-running": {
                "state": "running",
                "candidate": SimpleNamespace(id="cand-2", artifacts=["art-2"]),
            },
        },
        artifacts=SimpleNamespace(resolve=lambda ref: adapter_dir),
    )

    served_calls = []

    class _FakeRunner:
        def __init__(self, settings, *, source_root, task_root, containers):
            pass

        def evaluate(self, harness_path, tasks, endpoint, *, record_dir, trajectory_root):
            res = []
            for task in tasks:
                tdir = Path(trajectory_root) / runner_mod.task_record_dirname(task) / seal_mod.TRAJECTORY_DIRNAME
                tdir.mkdir(parents=True, exist_ok=True)
                (tdir / "step-000.png").write_bytes(PNG)
                (tdir / "step-000.json").write_text(json.dumps({"step": 0}), encoding="utf-8")
                res.append(runner_mod.TaskResult(task.category, task.task_id, 0.0, True, 1, 0.5))
            return res

    @contextmanager
    def _fake_served_target(host, serve, weights, *, adapter, label, journal_fields):
        served_calls.append({"weights": Path(weights), "adapter": Path(adapter), "purpose": journal_fields["purpose"]})
        yield "http://127.0.0.1:8001/v1"

    @contextmanager
    def _fake_session_endpoint(host, driver, transport, *, base_url, model, purpose, compute, lease):
        assert transport["delivery"] == "shared_file"
        assert purpose == self_rollout.PURPOSE
        yield runner_mod.DriverEndpoint(
            base_url, "scoped-k", model, 300.0, transport="shared_file", bridge_root=str(compute.agent_mount_path(lease))
        )

    @contextmanager
    def _fake_container_leases(container_host, unit, *, count, label):
        m = tmp_path / "m0"
        m.mkdir(exist_ok=True)
        c = SimpleNamespace(host_mount_path=lambda _l: m, agent_mount_path=lambda _l: str(m))
        yield [(c, SimpleNamespace(id="l0"), SimpleNamespace(id="b0"))]

    monkeypatch.setattr(self_rollout, "served_target", _fake_served_target)
    monkeypatch.setattr(self_rollout, "session_endpoint", _fake_session_endpoint)
    monkeypatch.setattr(self_rollout, "container_leases", _fake_container_leases)

    action, _, _, ws, _ = _make_env(tmp_path, runner_factory=_FakeRunner, training_action=fake_training)
    _make_task_file(ws / "synthetic_tasks/t1.json", task_id="syn-p2")

    # Running, abandoned, and unknown candidate_ids all refused fail-closed
    for bad_id in ("train-job-running", "train-job-abandoned", "no-such-job"):
        rel = f"synthetic_tasks/bad_{bad_id}.json"
        _make_request(
            ws, rel,
            {"schema_version": self_rollout.SCHEMA_VERSION, "tasks": ["synthetic_tasks/t1.json"], "candidate_id": bad_id},
        )
        with pytest.raises(TaskActionPreExecutionError):
            action.call("submit", {"path": rel})

    # Completed non-abandoned candidate_id succeeds via served_target
    _make_request(
        ws, "synthetic_tasks/ok_cand.json",
        {"schema_version": self_rollout.SCHEMA_VERSION, "tasks": ["synthetic_tasks/t1.json"], "candidate_id": "train-job-1"},
    )
    sub = action.call("submit", {"path": "synthetic_tasks/ok_cand.json"})
    assert sub["model_source"] == "served_candidate"
    action.call("execute", {"method_id": sub["method_id"]})
    final = action.call("wait", {"method_id": sub["method_id"], "timeout_s": 30})
    assert final["state"] == "completed"
    assert len(served_calls) == 1
    assert served_calls[0]["adapter"] == adapter_dir.resolve()
    action.close()


def test_self_rollout_module_and_protocol_doc_have_zero_scheduler_leaks():
    mod_text = (REPO_ROOT / "plugins/multivac-rsi-evals-osworld/src/multivac_rsi_evals_osworld/self_rollout.py").read_text(encoding="utf-8").lower()
    doc_text = (PACKAGE_ROOT / "agent_protocol_weights.md").read_text(encoding="utf-8")
    assert "cua_rollout" in doc_text
    assert "data/self_rollouts/" in doc_text
    for forbidden in ("rjob", "pjlab", "brainpp", "rlaunch", "private_machine"):
        assert forbidden not in mod_text
        assert forbidden not in doc_text.lower()




def test_phase1_external_driver_falls_back_to_base_target_serving(tmp_path, monkeypatch):
    served_calls = []

    class _FakeRunner:
        def __init__(self, settings, *, source_root, task_root, containers):
            pass

        def evaluate(self, harness_path, tasks, endpoint, *, record_dir, trajectory_root):
            res = []
            for task in tasks:
                tdir = Path(trajectory_root) / runner_mod.task_record_dirname(task) / seal_mod.TRAJECTORY_DIRNAME
                tdir.mkdir(parents=True, exist_ok=True)
                (tdir / "step-000.png").write_bytes(PNG)
                (tdir / "step-000.json").write_text(json.dumps({"step": 0}), encoding="utf-8")
                res.append(runner_mod.TaskResult(task.category, task.task_id, 1.0, True, 1, 0.5))
            return res

    @contextmanager
    def _fake_served(host, serve, weights, *, adapter=None, label="", journal_fields=None):
        served_calls.append((Path(weights), adapter))
        yield "http://127.0.0.1:8001/v1"

    @contextmanager
    def _fake_leases(container_host, unit, *, count, label="osworld"):
        m = tmp_path / "m0"
        m.mkdir(exist_ok=True)
        c = SimpleNamespace(host_mount_path=lambda _l: m, agent_mount_path=lambda _l: str(m))
        yield [(c, SimpleNamespace(id="l0"), SimpleNamespace(id="b0"))]

    @contextmanager
    def _fake_session_ep(host, driver, transport, *, base_url, model, purpose, compute, lease):
        assert transport["delivery"] == "shared_file"
        yield runner_mod.DriverEndpoint(
            base_url, "scoped-k", model, 300.0, transport="shared_file", bridge_root=str(compute.agent_mount_path(lease))
        )

    monkeypatch.setattr(self_rollout, "served_target", _fake_served)
    monkeypatch.setattr(self_rollout, "container_leases", _fake_leases)
    monkeypatch.setattr(self_rollout, "session_endpoint", _fake_session_ep)

    action, host, plugin, ws, _ = _make_env(tmp_path, runner_factory=_FakeRunner)
    host._managed_driver_spec = None  # External driver (Gemini/Claude/GPT), no managed outer driver_service
    _make_task_file(ws / "synthetic_tasks/ext1.json", task_id="ext-01")
    _make_request(
        ws, "synthetic_tasks/req_ext.json",
        {"schema_version": self_rollout.SCHEMA_VERSION,
         "tasks": ["synthetic_tasks/ext1.json"], "max_parallel": 1},
    )
    sub = action.call("submit", {"path": "synthetic_tasks/req_ext.json"})
    assert sub["state"] == "submitted"
    action.call("execute", {"method_id": sub["method_id"]})
    final = action.call("wait", {"method_id": sub["method_id"], "timeout_s": 10})
    assert final["state"] == "completed", final
    assert final["published_tasks"] == 1
    assert served_calls and served_calls[0] == (Path(plugin.plugin.base_model), None)
    action.close()
