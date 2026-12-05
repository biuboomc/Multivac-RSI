"""Tests for generic driver_service.follows_selection (reload #2) and weight-set retention."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi import weight_sets
from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.artifacts import ArtifactStore, path_identity
from multivac_rsi.compute.lease import LeaseSpec, Role
from test_run_config import setup_config
from multivac_rsi.driver_service import DriverServiceGuard, DriverServiceUnavailable
from multivac_rsi.driver_services.contract import ADAPTER_TARGET, WEIGHTS_TARGET
from multivac_rsi_serving_builtin.sglang import ManagedSglangService
from multivac_rsi_serving_builtin.vllm import ManagedVllmService
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.eval_contract import load_eval_profile
from multivac_rsi.host import Host
from multivac_rsi.layer_link import AgentProfile, BaseLayerAction, LayerLink
from multivac_rsi.managed_driver import (
    SERVED_RECORD,
    refuse_reload_while_serving,
    served_reading,
    shared_driver_offer,
    sync_managed_driver_to_selection,
)
from multivac_rsi.run_config import RunConfig


IMAGE = "registry.example/serving@sha256:" + "d" * 64


def _base_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}),
        encoding="utf-8",
    )
    (root / "model.safetensors").write_bytes(b"base-weights")
    return root


def _adapter_dir(root: Path, *, rank: int = 16, weights: bytes = b"adapter-weights") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": rank,
                "lora_alpha": rank * 2,
                "target_modules": ["q_proj"],
            }
        ),
        encoding="utf-8",
    )
    (root / "adapter_model.safetensors").write_bytes(weights)
    return root


def _full_weights_dir(root: Path, *, weights: bytes = b"merged-full-weights") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}),
        encoding="utf-8",
    )
    (root / "model.safetensors").write_bytes(weights)
    return root


def _setup_cfg(
    room: Path,
    *,
    driver_service: dict | None = None,
    task_setup: dict | None = None,
    loop: dict | None = None,
) -> Path:
    room.mkdir(parents=True, exist_ok=True)
    path, raw = setup_config(room)
    if driver_service is not None:
        raw["driver_service"] = driver_service
        raw["agent"]["driver"]["kind"] = "local_serve"
        raw["agent"]["driver_transport"] = {
            "kind": "budgeted_proxy",
            "bounds_plugin": "vllm-reviewed-context",
            "options": {},
        }
    if task_setup is not None:
        raw["task_setup"] = task_setup
    if loop is not None:
        raw["loop"] = loop
    path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    return path


def _service_options(root: Path, base: Path, *, base_revision: str | None = "rev-1") -> dict:
    opts = {
        "image": IMAGE,
        "model_source": str(base),
        "runtime_source_root": str(root),
        "context": 4096,
        "output_allowance": 64,
        "ttl_s": 600,
    }
    if base_revision is not None:
        opts["base_revision"] = base_revision
    return opts


# ---------------------------------------------------------------------------
# 1. Config schema, serialization, and fail-closed plugin/sharing validation
# ---------------------------------------------------------------------------


def test_follows_selection_schema_and_to_dict_omits_default_false(tmp_path):
    base = _base_dir(tmp_path / "base")
    svc = {"plugin": "managed-vllm", "options": _service_options(tmp_path, base)}

    default_cfg = RunConfig.load(_setup_cfg(tmp_path / "d", driver_service=svc))
    false_cfg = RunConfig.load(_setup_cfg(tmp_path / "f", driver_service={**svc, "follows_selection": False}))
    true_cfg = RunConfig.load(_setup_cfg(tmp_path / "t", driver_service={**svc, "follows_selection": True}))

    assert default_cfg.follows_driver_selection is False
    assert false_cfg.follows_driver_selection is False
    assert true_cfg.follows_driver_selection is True
    assert "follows_selection" not in default_cfg.driver_service
    assert "follows_selection" not in default_cfg.to_dict()["driver_service"]
    assert "follows_selection" not in false_cfg.to_dict()["driver_service"]
    assert true_cfg.to_dict()["driver_service"]["follows_selection"] is True


@pytest.mark.parametrize("bad", ["yes", 1, 0, None, []])
def test_follows_selection_rejects_non_boolean(tmp_path, bad):
    base = _base_dir(tmp_path / "base")
    svc = {
        "plugin": "managed-vllm",
        "options": _service_options(tmp_path, base),
        "follows_selection": bad,
    }
    with pytest.raises(ValueError, match="follows_selection must be a boolean"):
        RunConfig.load(_setup_cfg(tmp_path / "bad", driver_service=svc))


def test_follows_selection_refuses_sglang_plugin_and_accepts_vllm(tmp_path):
    assert ManagedVllmService.supports_adapter_reload is True
    assert ManagedSglangService.supports_adapter_reload is False

    base = _base_dir(tmp_path / "base")
    sglang_cfg = RunConfig.load(
        _setup_cfg(
            tmp_path / "sg",
            driver_service={
                "plugin": "managed-sglang",
                "options": _service_options(tmp_path, base),
                "follows_selection": True,
            },
        )
    )
    with pytest.raises(ValueError, match="adapter reload|supports_adapter_reload"):
        sglang_cfg.check()

    # Standalone follows_selection=True without loop or layer host is refused fail-closed
    standalone_cfg = RunConfig.load(
        _setup_cfg(
            tmp_path / "standalone",
            driver_service={
                "plugin": "managed-vllm",
                "options": _service_options(tmp_path, base),
                "follows_selection": True,
            },
        )
    )
    with pytest.raises(ValueError, match="configured loop|layer evaluation host"):
        standalone_cfg.check()

    # Accepted with a layer evaluation host
    layer_cfg = RunConfig.load(
        _setup_cfg(
            tmp_path / "vl_layer",
            driver_service={
                "plugin": "managed-vllm",
                "options": _service_options(tmp_path, base),
                "follows_selection": True,
            },
            task_setup={
                "plugin": "configured",
                "options": {
                    "evaluation": {
                        "plugin": "layer",
                        "options": {
                            "layers": [{"activation": {"plugin": "schedule", "options": {"first_round": 1, "every": 1}}}],
                        },
                    }
                },
            },
        )
    )
    layer_cfg.check()

    # Accepted with a configured loop
    loop_cfg = RunConfig.load(
        _setup_cfg(
            tmp_path / "vl_loop",
            driver_service={
                "plugin": "managed-vllm",
                "options": _service_options(tmp_path, base),
                "follows_selection": True,
            },
            loop={
                "schema_version": "multivac_rsi.loop_structure.v1",
                "library": "rsihub:hill_climb",
            },
        )
    )
    loop_cfg.check()


def test_shared_and_per_layer_follows_selection_validation(tmp_path):
    base = _base_dir(tmp_path / "base")

    lower_path = _setup_cfg(
        tmp_path / "lower",
        driver_service={"plugin": "managed-vllm", "options": _service_options(tmp_path, base, base_revision="rev-1")},
    )
    lower_follows_path = _setup_cfg(
        tmp_path / "lower_follows",
        driver_service={
            "plugin": "managed-vllm",
            "options": _service_options(tmp_path, base, base_revision="rev-1"),
            "follows_selection": True,
        },
        loop={
            "schema_version": "multivac_rsi.loop_structure.v1",
            "library": "rsihub:hill_climb",
        },
    )

    def _layer_setup(lower_cfg_path: Path) -> dict:
        return {
            "plugin": "configured",
            "options": {
                "evaluation": {
                    "plugin": "layer",
                    "options": {
                        "base_config": str(lower_cfg_path),
                        "layers": [{"activation": {"plugin": "schedule", "options": {"first_round": 1, "every": 1}}}],
                    },
                }
            },
        }

    # Shared + follows_selection=True with matching base_revision -> ALLOWED
    shared_ok = RunConfig.load(
        _setup_cfg(
            tmp_path / "shared_ok",
            driver_service={
                "plugin": "managed-vllm",
                "options": _service_options(tmp_path, base, base_revision="rev-1"),
                "shared_with_lower_layers": True,
                "follows_selection": True,
            },
            task_setup=_layer_setup(lower_path),
        )
    )
    shared_ok._check_lower_run()

    # Shared + follows_selection=True with mismatched base_revision -> REFUSED
    shared_bad_rev = RunConfig.load(
        _setup_cfg(
            tmp_path / "shared_bad_rev",
            driver_service={
                "plugin": "managed-vllm",
                "options": _service_options(tmp_path, base, base_revision="rev-OTHER"),
                "shared_with_lower_layers": True,
                "follows_selection": True,
            },
            task_setup=_layer_setup(lower_path),
        )
    )
    with pytest.raises(ValueError, match="base_revision"):
        shared_bad_rev._check_lower_run()

    # Shared + follows_selection=False when lower asks follows_selection=True -> REFUSED
    shared_drift = RunConfig.load(
        _setup_cfg(
            tmp_path / "shared_drift",
            driver_service={
                "plugin": "managed-vllm",
                "options": _service_options(tmp_path, base, base_revision="rev-1"),
                "shared_with_lower_layers": True,
                "follows_selection": False,
            },
            task_setup=_layer_setup(lower_follows_path),
        )
    )
    with pytest.raises(ValueError, match="follows_selection"):
        shared_drift._check_lower_run()

    # Independent per-layer (shared=False): upper=False, lower=True -> ALLOWED
    per_layer_ok = RunConfig.load(
        _setup_cfg(
            tmp_path / "per_layer_ok",
            driver_service={
                "plugin": "managed-vllm",
                "options": _service_options(tmp_path, base, base_revision="rev-1"),
                "shared_with_lower_layers": False,
                "follows_selection": False,
            },
            task_setup=_layer_setup(lower_follows_path),
        )
    )
    per_layer_ok._check_lower_run()


# ---------------------------------------------------------------------------
# Helpers for service lifecycle tests (reusing proven doubles shape)
# ---------------------------------------------------------------------------


def _vllm_doubles(monkeypatch, tmp_path: Path, service: ManagedVllmService, driver: AgentDriverSpec):
    calls = {
        "leases": [],
        "put": [],
        "exec": [],
        "launch": [],
        "stop": [],
        "journal": [],
        "bind": [],
        "device": [],
    }
    artifact = tmp_path / "from_worker.json"
    artifact.write_text(json.dumps({"probe": "fixture"}) + "\n", encoding="utf-8")

    class Compute:
        def request(self, spec):
            calls["leases"].append(spec)
            return "L1"

        def put(self, lease, source, target):
            calls["put"].append((str(source), target))

        def get(self, lease, path):
            return path

        def connect_exec(self, lease, argv, timeout_s=None):
            calls["exec"].append(list(argv))
            if argv[:2] == ["python3", "-c"]:
                return SimpleNamespace(exit_code=0, timed_out=False, stdout="10.0.0.9\n")
            if argv[:1] == ["nvidia-smi"]:
                return SimpleNamespace(
                    exit_code=0,
                    timed_out=False,
                    stdout=calls["device"].pop(0) if calls["device"] else "",
                )
            if len(argv) >= 2 and argv[1].endswith(".py"):
                return SimpleNamespace(exit_code=0, timed_out=False, stdout=json.dumps({"ok": True}) + "\n")
            return SimpleNamespace(exit_code=0, timed_out=False, stdout="")

    compute = Compute()
    journal = SimpleNamespace(append=lambda event, **fields: calls["journal"].append((event, fields)))

    def launch(lease, *, weight_dir, public_host, argv, port):
        calls["launch"].append({"lease": lease, "weight_dir": weight_dir, "argv": list(argv), "port": port})
        return f"http://{public_host}:{port}"

    def stop(lease, *, port, expect_identity, identity_profile):
        calls["stop"].append(
            {
                "lease": lease,
                "port": port,
                "expect_identity": expect_identity,
                "identity_profile": identity_profile,
            }
        )
        return True

    host = SimpleNamespace(
        host_compute=lambda: compute,
        run_dir=tmp_path,
        budget=None,
        _driver_service_bindings={},
        artifacts=SimpleNamespace(resolve=lambda _v: artifact),
        trajectory_journal=lambda: journal,
        serve_process_alive=lambda lease, port: True,
        stop_model_service=stop,
        launch_model_service=launch,
    )
    monkeypatch.setattr(
        "multivac_rsi.agent_cpu.stage_platform_runtime",
        lambda *a, **k: {"PYTHONPATH": "/opt/runtime"},
    )
    monkeypatch.setattr("multivac_rsi.compute.readiness.wait_compute_ready", lambda *a, **k: None)

    bound = SimpleNamespace(process_identity="a" * 64)

    def register(host_arg, *, name, **kwargs):
        calls["bind"].append("register")
        host_arg._driver_service_bindings[name] = bound
        return bound

    def rearm(host_arg, *, name, **kwargs):
        calls["bind"].append("rearm")
        return host_arg._driver_service_bindings[name]

    monkeypatch.setattr("multivac_rsi.driver_service.register_driver_service", register)
    monkeypatch.setattr("multivac_rsi.driver_service.rearm_driver_service", rearm)
    monkeypatch.setattr(
        "multivac_rsi.driver_service.DriverServiceGuard",
        lambda *a, **k: SimpleNamespace(request=lambda: __import__("contextlib").nullcontext()),
    )
    monkeypatch.setattr(
        "multivac_rsi.driver_services.contract.LinuxProcessIdentityObserver",
        lambda *a, **k: (lambda: "a" * 64),
    )

    class Opener:
        def open(self, url, timeout=None):
            import io

            rows = [{"id": driver.model, "max_model_len": service.context}]
            if service.adapter_source is not None:
                rows = [
                    {"id": driver.model + "-base", "max_model_len": service.context},
                    {"id": driver.model, "max_model_len": None},
                ]
            return io.BytesIO(json.dumps({"data": rows}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.build_opener", lambda *a, **k: Opener())

    class FakeDriver:
        def __init__(self, *args, **kwargs):
            self._usage = {"prompt_tokens": 0, "completion_tokens": 0}

        def request_json(self, path, payload):
            self._usage = {
                "prompt_tokens": self._usage["prompt_tokens"] + 7,
                "completion_tokens": self._usage["completion_tokens"] + 1,
            }

        def usage(self):
            return dict(self._usage)

    monkeypatch.setattr("multivac_rsi.agent_driver.OpenAICompatibleDriver", FakeDriver)
    (tmp_path / "control").mkdir(exist_ok=True)
    return host, calls


def _driver_spec() -> AgentDriverSpec:
    return AgentDriverSpec(kind="local_serve", base_url="http://pending/v1", model="rsi-driver")


# ---------------------------------------------------------------------------
# 2. ManagedVllmService bare-base -> adapter reload & dynamic rank changes
# ---------------------------------------------------------------------------


def test_vllm_bare_base_reserves_lora_flags_when_follows_selection(tmp_path):
    base = _base_dir(tmp_path / "base")
    for flag in ("--enable-lora", "--lora-modules", "--max-lora-rank"):
        with pytest.raises(ValueError, match="cannot override"):
            ManagedVllmService(
                image=IMAGE,
                model_source=base,
                runtime_source_root=tmp_path,
                context=4096,
                output_allowance=64,
                ttl_s=600,
                adapter_source=None,
                follows_selection=True,
                server_args=[flag, "x"],
            )


def test_vllm_bare_base_to_adapter_and_rank_changes_across_reloads(tmp_path, monkeypatch):
    base = _base_dir(tmp_path / "base")
    a16 = _adapter_dir(tmp_path / "a16", rank=16, weights=b"adapter-16")
    a24 = _adapter_dir(tmp_path / "a24", rank=24, weights=b"adapter-24")
    service = ManagedVllmService(
        image=IMAGE,
        model_source=base,
        runtime_source_root=tmp_path,
        context=4096,
        output_allowance=64,
        ttl_s=600,
        adapter_source=None,
        base_revision="rev-1",
        follows_selection=True,
    )
    driver = _driver_spec()
    host, calls = _vllm_doubles(monkeypatch, tmp_path, service, driver)

    service.prepare(host, driver)
    argv1 = calls["launch"][0]["argv"]
    assert "--enable-lora" not in argv1
    assert "--max-lora-rank" not in argv1
    assert argv1[argv1.index("--served-model-name") + 1] == "rsi-driver"

    # Reload bare-base -> rank 16 adapter (must NOT emit '--max-lora-rank None'!)
    service.reload(host, driver, adapter_source=a16, base_revision="rev-1")
    argv2 = calls["launch"][1]["argv"]
    assert "--enable-lora" in argv2
    assert argv2[argv2.index("--lora-modules") + 1] == f"rsi-driver={ADAPTER_TARGET}"
    assert argv2[argv2.index("--max-lora-rank") + 1] == "16"
    assert service.max_lora_rank == 16

    receipt2 = json.loads((tmp_path / "control/driver_service/reviewed_receipt-2.json").read_text())
    assert receipt2["model"] == "rsi-driver"
    assert receipt2["adapter_serving"]["adapter_sha256"] == path_identity(a16)["sha256"]
    assert receipt2["adapter_serving"]["base_revision"] == "rev-1"

    # Reload rank 16 -> rank 24 (rounds up to vLLM slot 32)
    service.reload(host, driver, adapter_source=a24, base_revision="rev-1")
    argv3 = calls["launch"][2]["argv"]
    assert argv3[argv3.index("--max-lora-rank") + 1] == "32"
    assert service.max_lora_rank == 32
    assert service.served_adapter_sha256() == path_identity(a24)["sha256"]

    # Reload back to bare base
    service.reload(host, driver, adapter_source=None)
    argv4 = calls["launch"][3]["argv"]
    assert "--enable-lora" not in argv4
    assert "--max-lora-rank" not in argv4
    assert service.max_lora_rank is None
    assert service.served_adapter_sha256() is None

    events = [ev for ev, _ in calls["journal"]]
    assert "driver_service_adapter_served" in events
    assert events.count("driver_service_reload_started") == 3
    assert events.count("driver_service_reload_finished") == 3


# ---------------------------------------------------------------------------
# 3. Fail-closed BEFORE stop_model_service on bad form or base_revision
# ---------------------------------------------------------------------------


def test_reload_fails_closed_before_stop_on_non_adapter_or_base_revision_mismatch(tmp_path, monkeypatch):
    base = _base_dir(tmp_path / "base")
    a1 = _adapter_dir(tmp_path / "a1", rank=8, weights=b"a1")
    a2 = _adapter_dir(tmp_path / "a2", rank=8, weights=b"a2")
    full = _full_weights_dir(tmp_path / "full")

    service = ManagedVllmService(
        image=IMAGE,
        model_source=base,
        runtime_source_root=tmp_path,
        context=4096,
        output_allowance=64,
        ttl_s=600,
        adapter_source=a1,
        base_revision="rev-1",
        follows_selection=True,
    )
    driver = _driver_spec()
    host, calls = _vllm_doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)

    with pytest.raises(ValueError, match="adapter"):
        service.reload(host, driver, adapter_source=full)
    assert calls["stop"] == [], "must fail closed BEFORE stopping vLLM"

    with pytest.raises(ValueError, match="base_revision"):
        service.reload(host, driver, adapter_source=a2, base_revision="rev-WRONG")
    assert calls["stop"] == [], "must fail closed BEFORE stopping vLLM"

    # Also through sync_managed_driver_to_selection
    host._managed_driver_service = service
    host._managed_driver_spec = SimpleNamespace(driver=driver, driver_transport={"kind": "budgeted_proxy", "options": {}})
    host._driver_service_follows_selection = True

    with pytest.raises(ValueError, match="adapter"):
        sync_managed_driver_to_selection(
            host,
            {"attempt_id": "att-1", "artifact_path": str(full), "sha256": "x" * 64, "form": "full", "base_revision": "rev-1"},
        )
    assert calls["stop"] == []

    with pytest.raises(ValueError, match="base_revision"):
        sync_managed_driver_to_selection(
            host,
            {"attempt_id": "att-1", "artifact_path": str(a2), "sha256": path_identity(a2)["sha256"], "form": "adapter", "base_revision": "rev-WRONG"},
        )
    assert calls["stop"] == []


# ---------------------------------------------------------------------------
# 4. refuse_reload_while_serving: active refusal vs quiescent shared reload
# ---------------------------------------------------------------------------


def test_refuse_reload_while_serving_requires_strict_quiescence(gpu_host):
    def _consumer(status_payload):
        return SimpleNamespace(
            running_served_children=lambda: ["child-1"],
            control=lambda _cid: SimpleNamespace(call=lambda op: status_payload if op == "status" else {}),
        )

    # Default quiescent_shared=False refuses any running served child
    host_active = SimpleNamespace(
        shared_driver_consumers=[_consumer({"layer": {"boundary": {"state": "held", "round": 1}, "active_evaluations": 0}})]
    )
    with pytest.raises(ValueError, match="held for 1 run"):
        refuse_reload_while_serving(host_active)

    # quiescent_shared=True STILL refuses if boundary not held
    host_unheld = SimpleNamespace(
        shared_driver_consumers=[_consumer({"layer": {"boundary": {"state": "released", "round": 1}, "active_evaluations": 0}})]
    )
    with pytest.raises(ValueError, match="quiescent|boundary"):
        refuse_reload_while_serving(host_unheld, quiescent_shared=True)

    # quiescent_shared=True STILL refuses if active_evaluations > 0
    host_eval_running = SimpleNamespace(
        shared_driver_consumers=[_consumer({"layer": {"boundary": {"state": "held", "round": 1}, "active_evaluations": 1}})]
    )
    with pytest.raises(ValueError, match="quiescent|active_evaluations|evaluation"):
        refuse_reload_while_serving(host_eval_running, quiescent_shared=True)

    # quiescent_shared=True STILL refuses if service_inflight > 0
    gw = gpu_host.gateway
    compute = gpu_host.host_compute()
    lid = compute.request(LeaseSpec(Role.DEPLOY, "img", 60, gpu=0))
    compute.wait(lid, "READY", timeout_s=5)
    live = gw._live[lid]
    with live.lock:
        live.service_inflight["tok"] = time.monotonic()
    host_inflight = SimpleNamespace(
        gateway=gw,
        _driver_service_bindings={"configured-driver": SimpleNamespace(lease_id=lid)},
        shared_driver_consumers=[
            _consumer({"layer": {"boundary": {"state": "held", "round": 1}, "active_evaluations": 0}})
        ],
    )
    with pytest.raises(ValueError, match="quiescent|in-flight|inflight"):
        refuse_reload_while_serving(host_inflight, quiescent_shared=True)

    # Clear inflight -> NOW quiescent -> allowed!
    with live.lock:
        live.service_inflight.clear()
    refuse_reload_while_serving(host_inflight, quiescent_shared=True)


# ---------------------------------------------------------------------------
# 5. Drain in-flight requests + 1-attempt rollback on failed serve()
# ---------------------------------------------------------------------------


def test_reload_drains_inflight_requests_and_resets_draining_flag(tmp_path, gpu_host, monkeypatch):
    base = _base_dir(tmp_path / "base")
    a1 = _adapter_dir(tmp_path / "a1", rank=8, weights=b"a1")
    a2 = _adapter_dir(tmp_path / "a2", rank=8, weights=b"a2")

    service = ManagedVllmService(
        image=IMAGE,
        model_source=base,
        runtime_source_root=tmp_path,
        context=4096,
        output_allowance=64,
        ttl_s=600,
        adapter_source=a1,
        base_revision="rev-1",
        follows_selection=True,
    )
    driver = _driver_spec()
    host, _calls = _vllm_doubles(monkeypatch, tmp_path, service, driver)
    gw = gpu_host.gateway
    compute = gpu_host.host_compute()
    lid = compute.request(LeaseSpec(Role.DEPLOY, "img", 60, gpu=0))
    compute.wait(lid, "READY", timeout_s=5)
    host.gateway = gw
    service.prepare(host, driver)
    live = gw._live[lid]
    service.lease = lid
    host._driver_service_bindings["configured-driver"] = SimpleNamespace(
        lease_id=lid,
        handle=live.handle,
        base_url=service.endpoint,
        model=driver.model,
        process_identity="a" * 64,
        identity_observer=lambda: "a" * 64,
        max_concurrent_requests=1,
        request_queue_wait_s=5.0,
    )

    with live.lock:
        live.service_inflight["req-1"] = time.monotonic()

    observed_draining_before_stop = []
    orig_stop = host.stop_model_service

    def checked_stop(*a, **k):
        with live.lock:
            observed_draining_before_stop.append((live.service_draining, len(live.service_inflight)))
        return orig_stop(*a, **k)

    host.stop_model_service = checked_stop

    def release_inflight():
        time.sleep(0.1)
        with live.lock:
            live.service_inflight.clear()
            live.service_slots.notify_all()

    t = threading.Thread(target=release_inflight, daemon=True)
    t.start()

    service.reload(host, driver, adapter_source=a2, base_revision="rev-1")
    t.join(timeout=2)

    assert observed_draining_before_stop == [(True, 0)], "must drain inflight to 0 before stopping"
    assert live.service_draining is False, "must reset service_draining after reload"


def test_reload_rolls_back_once_on_failed_serve_and_fails_closed_if_rollback_fails(tmp_path, monkeypatch):
    base = _base_dir(tmp_path / "base")
    a1 = _adapter_dir(tmp_path / "a1", rank=8, weights=b"a1")
    a2 = _adapter_dir(tmp_path / "a2", rank=16, weights=b"a2")

    service = ManagedVllmService(
        image=IMAGE,
        model_source=base,
        runtime_source_root=tmp_path,
        context=4096,
        output_allowance=64,
        ttl_s=600,
        adapter_source=a1,
        base_revision="rev-1",
        follows_selection=True,
    )
    driver = _driver_spec()
    host, calls = _vllm_doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)

    orig_serve = service.serve
    attempt_sources = []

    def fail_incoming_then_recover(h, d):
        attempt_sources.append(str(service.adapter_source))
        if len(attempt_sources) == 1:
            raise RuntimeError("boom on incoming")
        return orig_serve(h, d)

    monkeypatch.setattr(service, "serve", fail_incoming_then_recover)
    with pytest.raises(RuntimeError, match="rolled back"):
        service.reload(host, driver, adapter_source=a2, base_revision="rev-1")

    assert attempt_sources == [str(a2), str(a1)], "must attempt incoming then 1 rollback to previous"
    assert service.adapter_source == a1
    assert service.served_adapter_sha256() == path_identity(a1)["sha256"]
    assert not (tmp_path / "control/driver_service/reload_pin.json").exists()
    events = [ev for ev, _ in calls["journal"]]
    assert "driver_service_reload_rollback_started" in events
    assert "driver_service_reload_rollback_finished" in events

    def fail_always(h, d):
        raise RuntimeError("boom always")

    monkeypatch.setattr(service, "serve", fail_always)
    with pytest.raises(RuntimeError, match="rollback also failed"):
        service.reload(host, driver, adapter_source=a2, base_revision="rev-1")
    assert (tmp_path / "control/driver_service/reload_pin.json").is_file()


# ---------------------------------------------------------------------------
# 6. weight_sets.py retention protection (receipt, reload_pin, parent-shared)
# ---------------------------------------------------------------------------


def test_weight_sets_protects_live_receipt_reload_pin_and_parent_shared_service(tmp_path):
    parent = tmp_path / "parent_run"
    child = parent / "children/L0-1/run"
    (parent / "control/driver_service").mkdir(parents=True)
    (parent / "control/compute_leases/open").mkdir(parents=True)
    (parent / "control/compute_leases/open/deploy.json").write_text(
        json.dumps({"role": "deploy"}), encoding="utf-8"
    )

    child.mkdir(parents=True)
    (child / "control").mkdir(parents=True)
    (child / "heval").mkdir(parents=True)

    a1 = _adapter_dir(child / "heval/frozen_candidates/eval-1/output", rank=8, weights=b"w1")
    a2 = _adapter_dir(child / "heval/frozen_candidates/eval-2/output", rank=8, weights=b"w2")
    a3 = _adapter_dir(child / "heval/frozen_candidates/eval-3/output", rank=8, weights=b"w3")
    sha1 = path_identity(a1)["sha256"]
    sha2 = path_identity(a2)["sha256"]
    sha3 = path_identity(a3)["sha256"]

    (child / "heval/broker_state.json").write_text(
        json.dumps(
            {
                "scores": {"eval-1": 0.1, "eval-2": 0.5, "eval-3": 0.9},
                "history": [
                    {"attempt_id": "eval-1", "candidate_ref": {"artifact": {"id": "art-1", "sha256": sha1}}},
                    {"attempt_id": "eval-2", "candidate_ref": {"artifact": {"id": "art-2", "sha256": sha2}}},
                    {"attempt_id": "eval-3", "candidate_ref": {"artifact": {"id": "art-3", "sha256": sha3}}},
                ],
            }
        ),
        encoding="utf-8",
    )
    (child / SERVED_RECORD).write_text(
        json.dumps(
            {
                "schema_version": "multivac_rsi.served_driver_record.v1",
                "holder": {"run_dir": str(parent)},
                "served": {"lease_id": "lease-parent"},
            }
        ),
        encoding="utf-8",
    )

    (parent / "control/driver_service/reviewed_receipt.json").write_text(
        json.dumps({"adapter_serving": {"adapter_sha256": sha1}}), encoding="utf-8"
    )
    (parent / "control/driver_service/reviewed_receipt-2.json").write_text(
        json.dumps({"serving": 2, "adapter_serving": {"adapter_sha256": sha2}}), encoding="utf-8"
    )

    census_a = weight_sets.census(child)
    by_att_a = {s.attempts[0]: s for s in census_a.sets}
    assert by_att_a["eval-1"].protected == ()
    assert "loaded_by_lease" in by_att_a["eval-2"].protected
    assert "best" in by_att_a["eval-3"].protected

    (parent / "control/driver_service/reviewed_receipt-2.json").unlink()
    (parent / "control/driver_service/reload_pin.json").write_text(
        json.dumps(
            {
                "previous_adapter_sha256": sha1,
                "incoming_adapter_sha256": sha2,
            }
        ),
        encoding="utf-8",
    )
    census_b = weight_sets.census(child)
    by_att_b = {s.attempts[0]: s for s in census_b.sets}
    assert "loaded_by_lease" in by_att_b["eval-1"].protected
    assert "loaded_by_lease" in by_att_b["eval-2"].protected
    assert "best" in by_att_b["eval-3"].protected


# ---------------------------------------------------------------------------
# 7. End-to-end quiescent boundary reload caller (EvalBroker -> LayerLink -> sync)
# ---------------------------------------------------------------------------


def test_end_to_end_quiescent_boundary_reload_refreshes_offer_and_child_reading(tmp_path, monkeypatch):
    base = _base_dir(tmp_path / "base")
    a_best = _adapter_dir(tmp_path / "best_adapter", rank=16, weights=b"best-weights")
    sha_best = path_identity(a_best)["sha256"]

    lower_dir = tmp_path / "parent/children/L0-1/run"
    (lower_dir / "control").mkdir(parents=True)
    (lower_dir / "heval").mkdir(parents=True)
    (lower_dir / "workspace").mkdir(parents=True)

    profile_path = tmp_path / "eval_profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "schema_version": "multivac_rsi.eval_profile.v1",
                "profile_id": "p",
                "task_id": "t",
                "goals": [{"id": "score", "direction": "maximize"}],
            }
        ),
        encoding="utf-8",
    )
    broker = EvalBroker(
        profile=load_eval_profile(profile_path),
        workroot=lower_dir / "workspace",
        evaluation_adapter=SimpleNamespace(name="dummy"),
        evaluation_target={"candidate_kind": "weights", "split": "dev"},
        _state_path=lower_dir / "heval/broker_state.json",
    )
    from multivac_rsi.monitor import SubmitRecord

    broker._history.append(
        SubmitRecord(
            attempt_id="att-1",
            kind="weights",
            payload_sha256=sha_best,
            saw_last_result=True,
            rationale="r",
            changed_surface="s",
            answers={},
            candidate_ref={
                "artifact": {"id": "art-1", "sha256": sha_best},
                "frozen_path": str(a_best),
                "metadata": {"provenance": {"base_revision": "rev-1"}},
            },
            payload_path=None,
        )
    )
    broker._scores["att-1"] = 0.95

    best = broker.best_candidate_weights()
    assert best == {
        "attempt_id": "att-1",
        "artifact_id": "art-1",
        "artifact_path": str(a_best),
        "sha256": sha_best,
        "form": "adapter",
        "base_revision": "rev-1",
    }

    lower_journal = SimpleNamespace(append=lambda *a, **k: None)
    lower_host = SimpleNamespace(
        run_dir=lower_dir,
        trajectory_journal=lambda: lower_journal,
        evaluation_session=lambda: broker,
    )
    profile = AgentProfile(lower_host, "dsh", None)
    link = LayerLink(lower_host, profile, index=0)
    action = BaseLayerAction(link, lower_host, clock_s=None)
    link.open_boundary(1)
    status = link.status()
    assert status["best_candidate_weights"] == best
    assert status["active_evaluations"] == 0

    upper_dir = tmp_path / "parent"
    upper_dir.mkdir(exist_ok=True)
    service = ManagedVllmService(
        image=IMAGE,
        model_source=base,
        runtime_source_root=tmp_path,
        context=4096,
        output_allowance=64,
        ttl_s=600,
        adapter_source=None,
        base_revision="rev-1",
        follows_selection=True,
    )
    driver = _driver_spec()
    upper_host, _calls = _vllm_doubles(monkeypatch, upper_dir, service, driver)
    service.prepare(upper_host, driver)
    bound_spec = SimpleNamespace(
        driver=AgentDriverSpec(kind="local_serve", base_url=service.endpoint, model=driver.model),
        driver_transport={
            "kind": "budgeted_proxy",
            "bounds_plugin": "vllm-reviewed-context",
            "options": {"receipt": str(service.receipt)},
        },
    )
    upper_host._managed_driver_service = service
    upper_host._managed_driver_spec = bound_spec
    upper_host._driver_service_options = _service_options(tmp_path, base, base_revision="rev-1")
    upper_host._driver_service_follows_selection = True
    upper_host.shared_driver_service = service
    upper_host.shared_driver = shared_driver_offer(
        upper_host._driver_service_options, bound_spec, service, holder_run_dir=upper_dir
    )
    upper_host.shared_driver_consumers = [
        SimpleNamespace(
            running_served_children=lambda: ["L0-1"],
            control=lambda _cid: SimpleNamespace(call=lambda op: {"layer": status} if op == "status" else {}),
        )
    ]

    result = sync_managed_driver_to_selection(
        upper_host,
        status["best_candidate_weights"],
        allow_quiescent_shared=True,
    )
    assert result["reloaded"] is True
    assert result["sha256"] == sha_best
    assert (upper_dir / "control/driver_service/reviewed_receipt-2.json").is_file()
    assert upper_host.shared_driver["served"]["adapter_dir"] == str(a_best)
    assert upper_host.shared_driver["endpoint"]["bounds_options"]["receipt"].endswith("reviewed_receipt-2.json")
    assert upper_host.shared_driver["served"] == served_reading(service)


def test_best_candidate_weights_returns_none_for_non_weight_candidates(tmp_path):
    profile_path = tmp_path / "eval_profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "schema_version": "multivac_rsi.eval_profile.v1",
                "profile_id": "p",
                "task_id": "t",
                "goals": [{"id": "score", "direction": "maximize"}],
            }
        ),
        encoding="utf-8",
    )
    sol = tmp_path / "workspace/solver.py"
    sol.parent.mkdir(parents=True)
    sol.write_text("print(1)\n", encoding="utf-8")
    broker = EvalBroker(
        profile=load_eval_profile(profile_path),
        workroot=tmp_path / "workspace",
        evaluation_adapter=SimpleNamespace(name="dummy"),
        evaluation_target={"candidate_kind": "solver_program", "split": "dev"},
        _state_path=tmp_path / "heval/broker_state.json",
    )
    from multivac_rsi.monitor import SubmitRecord

    broker._history.append(
        SubmitRecord(
            attempt_id="att-s1",
            kind="solver_program",
            payload_sha256="b" * 64,
            saw_last_result=True,
            rationale="r",
            changed_surface="s",
            answers={},
            candidate_ref=None,
            payload_path="solver.py",
        )
    )
    broker._scores["att-s1"] = 1.0
    assert broker.best_candidate_weights() is None


def test_refresh_served_driver_updates_child_reading_and_bounds(tmp_path):
    from multivac_rsi.managed_driver import refresh_served_driver

    events = []
    child_host = SimpleNamespace(
        _served_driver={"served": {"lease_id": "l1", "adapter_dir": None}, "holder": {"run_dir": "/p"}},
        shared_driver={"served": {"lease_id": "l1"}},
        _managed_driver_spec=SimpleNamespace(
            driver=_driver_spec(),
            driver_transport={"kind": "budgeted_proxy", "options": {"receipt": "/old.json"}},
        ),
        trajectory_journal=lambda: SimpleNamespace(append=lambda ev, **kw: events.append((ev, kw))),
    )
    refresh_served_driver(
        child_host,
        {
            "endpoint": {"bounds_options": {"receipt": "/new-2.json", "receipt_sha256": "c" * 64}},
            "served": {
                "lease_id": "l1",
                "adapter_dir": "/adapters/a2",
                "adapter_rank": 16,
                "served_model_name": "rsi-driver",
            },
            "holder": {"run_dir": "/p"},
        },
    )
    assert child_host._served_driver["served"]["adapter_dir"] == "/adapters/a2"
    assert child_host._managed_driver_spec.driver_transport["options"]["receipt"] == "/new-2.json"
    assert events and events[0][0] == "served_driver_refreshed"
# ---------------------------------------------------------------------------
# 8. Polish tests: drain hardening, LayerCoordinator non-wedging, SERVED_RECORD,
#    and bare-base max_lora_rank floor
# ---------------------------------------------------------------------------


def test_vllm_bare_base_max_lora_rank_floor_and_validation(tmp_path, monkeypatch):
    base = _base_dir(tmp_path / "base")
    a8 = _adapter_dir(tmp_path / "a8", rank=8, weights=b"a8")
    a64 = _adapter_dir(tmp_path / "a64", rank=64, weights=b"a64")

    # Non-reloadable bare base still refuses max_lora_rank
    with pytest.raises(ValueError, match="without an adapter"):
        ManagedVllmService(
            image=IMAGE,
            model_source=base,
            runtime_source_root=tmp_path,
            context=4096,
            output_allowance=64,
            ttl_s=600,
            adapter_source=None,
            follows_selection=False,
            max_lora_rank=16,
        )

    # Reloadable bare base rejects non-positive / bool max_lora_rank
    for bad in (0, -8, True, False):
        with pytest.raises(ValueError, match="positive integer"):
            ManagedVllmService(
                image=IMAGE,
                model_source=base,
                runtime_source_root=tmp_path,
                context=4096,
                output_allowance=64,
                ttl_s=600,
                adapter_source=None,
                follows_selection=True,
                max_lora_rank=bad,
            )

    # Reloadable bare base accepts positive floor (24 -> rounded to vLLM slot 32)
    service = ManagedVllmService(
        image=IMAGE,
        model_source=base,
        runtime_source_root=tmp_path,
        context=4096,
        output_allowance=64,
        ttl_s=600,
        adapter_source=None,
        base_revision="rev-1",
        follows_selection=True,
        max_lora_rank=24,
    )
    assert service._configured_max_lora_rank == 32
    assert service.max_lora_rank is None

    driver = _driver_spec()
    host, calls = _vllm_doubles(monkeypatch, tmp_path, service, driver)
    service.prepare(host, driver)
    assert "--max-lora-rank" not in calls["launch"][0]["argv"]

    # Reload with rank-8 adapter -> uses max(floor=32, 8) == 32
    service.reload(host, driver, adapter_source=a8, base_revision="rev-1")
    argv2 = calls["launch"][1]["argv"]
    assert argv2[argv2.index("--max-lora-rank") + 1] == "32"
    assert service.max_lora_rank == 32

    # Reload with rank-64 adapter -> uses max(floor=32, 64) == 64
    service.reload(host, driver, adapter_source=a64, base_revision="rev-1")
    argv3 = calls["launch"][2]["argv"]
    assert argv3[argv3.index("--max-lora-rank") + 1] == "64"
    assert service.max_lora_rank == 64


def test_reload_drain_timeout_resumes_service_and_clears_reload_pin(tmp_path, gpu_host, monkeypatch):
    from multivac_rsi.driver_services.contract import DriverReloadDeferredError

    base = _base_dir(tmp_path / "base")
    a1 = _adapter_dir(tmp_path / "a1", rank=8, weights=b"a1")
    a2 = _adapter_dir(tmp_path / "a2", rank=16, weights=b"a2")

    service = ManagedVllmService(
        image=IMAGE,
        model_source=base,
        runtime_source_root=tmp_path,
        context=4096,
        output_allowance=64,
        ttl_s=600,
        adapter_source=a1,
        base_revision="rev-1",
        follows_selection=True,
    )
    driver = _driver_spec()
    host, calls = _vllm_doubles(monkeypatch, tmp_path, service, driver)
    gw = gpu_host.gateway
    compute = gpu_host.host_compute()
    lid = compute.request(LeaseSpec(Role.DEPLOY, "img", 60, gpu=0))
    compute.wait(lid, "READY", timeout_s=5)
    host.gateway = gw
    host.backend = gpu_host.backend
    service.prepare(host, driver)
    live = gw._live[lid]
    service.lease = lid
    host._driver_service_bindings["configured-driver"] = SimpleNamespace(
        lease_id=lid,
        handle=live.handle,
        base_url=service.endpoint,
        model=driver.model,
        process_identity="a" * 64,
        identity_observer=lambda: "a" * 64,
        max_concurrent_requests=1,
        request_queue_wait_s=5.0,
    )

    with live.lock:
        live.service_inflight["stuck"] = time.monotonic()

    with pytest.raises(DriverReloadDeferredError) as exc_info:
        service.reload(host, driver, adapter_source=a2, base_revision="rev-1", drain_timeout_s=0.05)

    assert exc_info.value.service_healthy is True
    assert live.service_draining is False, "drain timeout must resume live healthy Driver"
    assert not (tmp_path / "control/driver_service/reload_pin.json").exists()
    assert calls["stop"] == [], "must never stop server on drain timeout"

    # Clear stuck request -> guard can admit requests again!
    from dataclasses import replace as _dc_replace

    with live.lock:
        live.service_inflight.clear()
    guard = DriverServiceGuard(host, "configured-driver", _dc_replace(driver, base_url=service.endpoint))
    with guard.request():
        pass


def test_reload_post_rearm_failure_redrains_before_rollback_stop(tmp_path, gpu_host, monkeypatch):
    from multivac_rsi.driver_service import rearm_driver_service
    from multivac_rsi.driver_services.contract import DriverReloadDeferredError, DriverReloadError

    base = _base_dir(tmp_path / "base")
    a1 = _adapter_dir(tmp_path / "a1", rank=8, weights=b"a1")
    a2 = _adapter_dir(tmp_path / "a2", rank=16, weights=b"a2")

    service = ManagedVllmService(
        image=IMAGE,
        model_source=base,
        runtime_source_root=tmp_path,
        context=4096,
        output_allowance=64,
        ttl_s=600,
        adapter_source=a1,
        base_revision="rev-1",
        follows_selection=True,
    )
    driver = _driver_spec()
    host, _calls = _vllm_doubles(monkeypatch, tmp_path, service, driver)
    gw = gpu_host.gateway
    compute = gpu_host.host_compute()
    lid = compute.request(LeaseSpec(Role.DEPLOY, "img", 60, gpu=0))
    compute.wait(lid, "READY", timeout_s=5)
    host.gateway = gw
    service.prepare(host, driver)
    live = gw._live[lid]
    service.lease = lid
    host._driver_service_bindings["configured-driver"] = SimpleNamespace(
        lease_id=lid,
        handle=live.handle,
        base_url=service.endpoint,
        model=driver.model,
        process_identity="a" * 64,
        identity_observer=lambda: "a" * 64,
        max_concurrent_requests=1,
        request_queue_wait_s=5.0,
    )

    draining_at_stop = []
    orig_stop = host.stop_model_service

    def spy_stop(*a, **k):
        with live.lock:
            draining_at_stop.append(live.service_draining)
        return orig_stop(*a, **k)

    host.stop_model_service = spy_stop

    orig_serve = service.serve
    attempt = {"n": 0}

    def rearm_then_fail_first_serve(h, d):
        attempt["n"] += 1
        if attempt["n"] == 1:
            # Simulate rearm_driver_service clearing live.service_draining = False before probe fails
            rearm_driver_service(
                h,
                name="configured-driver",
                lease_id=lid,
                base_url=service.endpoint,
                model=d.model,
                identity_observer=lambda: "a" * 64,
            )
            assert live.service_draining is False
            service._last_serve_launched = True
            raise RuntimeError("post-rearm probe failure")
        return orig_serve(h, d)

    monkeypatch.setattr(service, "serve", rearm_then_fail_first_serve)
    with pytest.raises(DriverReloadDeferredError) as exc_ok:
        service.reload(host, driver, adapter_source=a2, base_revision="rev-1")
    assert exc_ok.value.service_healthy is True
    assert draining_at_stop == [True, True], "rollback must re-drain (service_draining=True) before stop_model_service"
    assert live.service_draining is False
    assert not (tmp_path / "control/driver_service/reload_pin.json").exists()

    # Now test rollback failure AFTER rearm -> service_draining MUST remain True and reload_pin kept
    def rearm_then_always_fail(h, d):
        rearm_driver_service(
            h,
            name="configured-driver",
            lease_id=lid,
            base_url=service.endpoint,
            model=d.model,
            identity_observer=lambda: "a" * 64,
        )
        service._last_serve_launched = True
        raise RuntimeError("boom after rearm")

    monkeypatch.setattr(service, "serve", rearm_then_always_fail)
    with pytest.raises(DriverReloadError) as exc_dead:
        service.reload(host, driver, adapter_source=a2, base_revision="rev-1")
    assert exc_dead.value.service_healthy is False
    assert live.service_draining is True, "dead service after failed rollback must remain draining=True"
    from dataclasses import replace as _dc_replace

    assert (tmp_path / "control/driver_service/reload_pin.json").is_file()
    guard = DriverServiceGuard(host, "configured-driver", _dc_replace(driver, base_url=service.endpoint))
    with pytest.raises(DriverServiceUnavailable, match="stopping"):
        with guard.request():
            pass


def test_refresh_served_driver_persists_served_record_and_base_url(tmp_path):
    from multivac_rsi.managed_driver import SERVED_RECORD_SCHEMA, refresh_served_driver

    child_dir = tmp_path / "child_run"
    record_path = child_dir / SERVED_RECORD
    record_path.parent.mkdir(parents=True)
    record_path.write_text(
        json.dumps(
            {
                "schema_version": SERVED_RECORD_SCHEMA,
                "driver": {"kind": "local_serve", "base_url": "http://127.0.0.1:8000", "model": "rsi-driver"},
                "transport": {"kind": "budgeted_proxy", "options": {"receipt": "/old.json"}},
                "served": {"lease_id": "l1", "adapter_dir": None},
                "holder": {"run_dir": "/parent-old"},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    events = []
    child_host = SimpleNamespace(
        run_dir=child_dir,
        _served_driver={"served": {"lease_id": "l1", "adapter_dir": None}, "holder": {"run_dir": "/parent-old"}},
        shared_driver={"served": {"lease_id": "l1"}},
        _managed_driver_spec=SimpleNamespace(
            driver=AgentDriverSpec(kind="local_serve", base_url="http://127.0.0.1:8000", model="rsi-driver"),
            driver_transport={"kind": "budgeted_proxy", "options": {"receipt": "/old.json"}},
        ),
        trajectory_journal=lambda: SimpleNamespace(append=lambda ev, **kw: events.append((ev, kw))),
    )
    refresh_served_driver(
        child_host,
        {
            "endpoint": {
                "base_url": "http://127.0.0.1:9123",
                "bounds_options": {"receipt": "/new-2.json", "receipt_sha256": "d" * 64},
            },
            "served": {
                "lease_id": "l1",
                "adapter_dir": "/adapters/a2",
                "adapter_rank": 16,
                "served_model_name": "rsi-driver",
            },
            "holder": {"run_dir": "/parent-new"},
        },
    )
    assert child_host._managed_driver_spec.driver.base_url == "http://127.0.0.1:9123"
    persisted = json.loads(record_path.read_text(encoding="utf-8"))
    assert persisted["schema_version"] == SERVED_RECORD_SCHEMA
    assert persisted["driver"]["base_url"] == "http://127.0.0.1:9123"
    assert persisted["transport"]["options"] == {"receipt": "/new-2.json", "receipt_sha256": "d" * 64}
    assert persisted["served"]["adapter_dir"] == "/adapters/a2"
    assert persisted["served"]["adapter_rank"] == 16
    assert persisted["holder"] == {"run_dir": "/parent-new"}
    assert [p.name for p in record_path.parent.glob("served_driver.json*")] == ["served_driver.json"]


def _make_layer_coordinator(tmp_path, monkeypatch, *, host_extras=None, service=None):
    from multivac_rsi.loop_operations.layer import LayerCoordinator, declare

    harness_dir = tmp_path / "lower_harness"
    harness_dir.mkdir(parents=True, exist_ok=True)
    (harness_dir / "AGENTS.md").write_text("# lower\n", encoding="utf-8")
    events = []
    run_dir = tmp_path / "upper_run"
    (run_dir / "control").mkdir(parents=True, exist_ok=True)
    host = SimpleNamespace(
        run_dir=run_dir,
        trajectory_journal=lambda: SimpleNamespace(append=lambda ev, **kw: events.append((ev, kw))),
        _driver_service_follows_selection=True,
        shared_driver={"served": {"lease_id": "L1", "adapter_dir": "/adapters/new"}},
        **(host_extras or {}),
    )
    structure = declare(
        [{"activation": {"plugin": "schedule", "options": {"first_round": 1, "every": 1}}}],
    )
    profile = AgentProfile(host, "dsh", None)
    coord = LayerCoordinator(
        host,
        structure=structure,
        index=1,
        level=1,
        origin=0,
        service=service,
        lower_harness=harness_dir,
        workspace=tmp_path / "ws",
        profile=profile,
        link=None,
        poll_s=0.01,
    )
    coord.lower_id = "L0-1"
    return coord, host, events


def test_layer_coordinator_healthy_reload_error_defers_without_wedging_or_retrying(tmp_path, monkeypatch):
    from multivac_rsi.driver_services.contract import DriverReloadDeferredError

    calls = {"sync": 0, "lap": [], "release": []}

    def fake_sync(host, candidate, *, allow_quiescent_shared=False):
        calls["sync"] += 1
        if candidate and candidate.get("form") != "adapter":
            raise ValueError("driver_service.follows_selection requires an adapter candidate")
        raise DriverReloadDeferredError("rolled back cleanly")

    monkeypatch.setattr("multivac_rsi.managed_driver.sync_managed_driver_to_selection", fake_sync)

    svc = SimpleNamespace(
        is_served=lambda _cid: True,
        running_served_children=lambda: ["L0-1"],
        control=lambda _cid: SimpleNamespace(call=lambda *a, **k: {}),
        get=lambda _cid: SimpleNamespace(state="running", adopted=True),
        close=lambda: None,
    )
    coord, _host, events = _make_layer_coordinator(
        tmp_path, monkeypatch, host_extras={"shared_driver_consumers": [svc]}, service=svc
    )
    coord._claimed = True
    coord._apply_from_above = lambda r: False
    coord._record_boundary_provenance = lambda r, a: None
    coord._apply_from_below = lambda r, blocked=False: None
    coord.collect_proposal = lambda r: None
    coord._apply_operator_patches = lambda r: False
    coord._lap = lambda r: calls["lap"].append(r)
    coord.release_lower = lambda r: calls["release"].append(r)
    coord._write_history = lambda: None

    coord.lower_best_candidate_weights = {"sha256": "a" * 64, "form": "full"}
    coord._boundary(1)
    assert calls["sync"] == 1
    assert calls["lap"] == [1]
    assert calls["release"] == [1]
    assert coord.handled_round == 1
    assert coord.fatal_error is None
    assert any(ev == "layer_driver_selection_sync_deferred" for ev, _ in events)

    # Re-entering _sync_driver_selection for same (round=1, sha='a'*64) must NOT retry
    coord._sync_driver_selection(1)
    assert calls["sync"] == 1

    # Different round (2) with DriverReloadDeferredError still proceeds cleanly
    coord.lower_best_candidate_weights = {"sha256": "b" * 64, "form": "adapter"}
    coord._boundary(2)
    assert calls["sync"] == 2
    assert calls["lap"] == [1, 2]
    assert calls["release"] == [1, 2]
    assert coord.handled_round == 2
    assert coord.fatal_error is None


def test_layer_coordinator_fatal_reload_or_child_push_failure_fails_closed_and_exits_run(tmp_path, monkeypatch):
    from multivac_rsi.child_runs import ChildRunError
    from multivac_rsi.driver_services.contract import DriverReloadError

    # Case A: Dead service (service_healthy=False) inside _run() exits loop and closes service
    closed_a = []
    status_calls_a = {"n": 0}

    def fake_dead_sync(host, candidate, *, allow_quiescent_shared=False):
        raise DriverReloadError("rollback also failed", service_healthy=False)

    monkeypatch.setattr("multivac_rsi.managed_driver.sync_managed_driver_to_selection", fake_dead_sync)

    svc_a = SimpleNamespace(
        is_served=lambda _cid: False,
        get=lambda _cid: SimpleNamespace(state="running", adopted=True),
        control=lambda _cid: SimpleNamespace(
            call=lambda op, **kw: (
                status_calls_a.__setitem__("n", status_calls_a["n"] + 1)
                or {
                    "layer": {
                        "boundary": {"state": "held", "round": 1},
                        "best_candidate_weights": {"sha256": "c" * 64, "form": "adapter"},
                    }
                }
                if op == "status"
                else {}
            )
        ),
        close=lambda: closed_a.append(True),
    )
    coord_a, _host_a, events_a = _make_layer_coordinator(tmp_path / "a", monkeypatch, service=svc_a)
    coord_a._claimed = True
    coord_a._apply_from_above = lambda r: False
    coord_a._record_boundary_provenance = lambda r, a: None
    coord_a._apply_from_below = lambda r, blocked=False: None
    coord_a.collect_proposal = lambda r: None
    coord_a._apply_operator_patches = lambda r: False
    coord_a._lap = lambda r: pytest.fail("_lap must not run on dead service")

    coord_a._run()
    assert status_calls_a["n"] == 1, "must exit _run() instead of polling forever"
    assert coord_a.fatal_error is not None
    assert coord_a._stop.is_set() and coord_a.finished is True
    assert closed_a == [True]
    assert any(ev == "layer_coordinator_fatal" for ev, _ in events_a)

    # Case B: Multi-child push updates ALL running served children and fails closed on ChildRunError
    pushed = []
    closed_b = []

    def fake_ok_sync(host, candidate, *, allow_quiescent_shared=False):
        return {"reloaded": True, "sha256": "d" * 64}

    monkeypatch.setattr("multivac_rsi.managed_driver.sync_managed_driver_to_selection", fake_ok_sync)

    def make_control(cid):
        def call(op, **kw):
            if op == "status":
                return {
                    "layer": {
                        "boundary": {"state": "held", "round": 1},
                        "best_candidate_weights": {"sha256": "d" * 64, "form": "adapter"},
                    }
                }
            if op == "layer_served_driver":
                pushed.append(cid)
                if cid == "L0-2":
                    raise ChildRunError("child unreachable", "unreachable")
                return {"refreshed": True}
            return {}

        return SimpleNamespace(call=call)

    c1 = SimpleNamespace(
        is_served=lambda cid: cid == "L0-1",
        running_served_children=lambda: ["L0-1"],
        control=make_control,
        get=lambda _cid: SimpleNamespace(state="running", adopted=True),
        close=lambda: closed_b.append(True),
    )
    c2 = SimpleNamespace(
        running_served_children=lambda: ["L0-2"],
        control=make_control,
    )
    coord_b, _host_b, events_b = _make_layer_coordinator(
        tmp_path / "b",
        monkeypatch,
        host_extras={"shared_driver_consumers": [c1, c2]},
        service=c1,
    )
    coord_b._claimed = True
    coord_b._apply_from_above = lambda r: False
    coord_b._record_boundary_provenance = lambda r, a: None
    coord_b._apply_from_below = lambda r, blocked=False: None
    coord_b.collect_proposal = lambda r: None
    coord_b._apply_operator_patches = lambda r: False
    coord_b._lap = lambda r: pytest.fail("_lap must not run after child push failure")

    coord_b._run()
    assert pushed == ["L0-1", "L0-2"], "must push layer_served_driver across ALL running served children"
    assert coord_b.fatal_error is not None
    assert coord_b._stop.is_set() and coord_b.finished is True
    assert closed_b == [True]
    assert any(ev == "layer_served_driver_refresh_failed" and kw.get("child_id") == "L0-2" for ev, kw in events_b)
    assert any(ev == "layer_coordinator_fatal" for ev, _ in events_b)
