"""Unit tests for local Docker & multi-arch packaging usability fixes (PITFALL-017/018/019)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from multivac_rsi.agent_cpu import (
    assert_image_digest_pinned,
    is_digest_pinned_image,
    is_local_docker_image_id,
    resolve_agent_runner_image,
    resolve_local_docker_image_digest,
)
from multivac_rsi.agent_profiles import AgentProfile
from multivac_rsi.compute.backend import NetworkMode
from multivac_rsi.compute.backends.docker import build_run_argv
from multivac_rsi.eval_config import from_mapping, validate_evaluation_config
from multivac_rsi.run_config import _check_layer_lower_runs, _image_digest
from multivac_rsi.site_profile import AGENT_RUNNER_IMAGE_VALUE, SITE_SCHEMA, load_site

LOCAL_IMAGE_ID = "sha256:" + "a" * 64
REPO_DIGEST = "registry.example/team/agent-runner@sha256:" + "b" * 64
REPO_ROOT = Path(__file__).resolve().parents[1]


# --- PITFALL-017: Dockerfile dsh / full-online import check ---

def test_dockerfile_dsh_and_full_online_import_deepseek_harness():
    text = (REPO_ROOT / "docker/agent-runner/Dockerfile").read_text(encoding="utf-8")
    assert "import deepseek_harness_sdk" not in text
    assert text.count('python -c "import deepseek_harness"') >= 2


# --- PITFALL-018: Local Docker immutable Image ID pinning ---

def test_local_docker_image_id_helpers():
    assert is_local_docker_image_id(LOCAL_IMAGE_ID)
    assert not is_local_docker_image_id("sha256:short")
    assert not is_local_docker_image_id("multivac-rsi-agent-runner:codex")
    assert not is_local_docker_image_id(REPO_DIGEST)

    assert is_digest_pinned_image(REPO_DIGEST, allow_local_id=False)
    assert not is_digest_pinned_image(LOCAL_IMAGE_ID, allow_local_id=False)
    assert is_digest_pinned_image(LOCAL_IMAGE_ID, allow_local_id=True)
    assert not is_digest_pinned_image("multivac-rsi-agent-runner:codex", allow_local_id=True)


def test_assert_image_digest_pinned_respects_allow_local_id():
    # Default decouples floating-tag refusal from remote-registry enforcement:
    # immutable sha256:<64hex> is accepted by default, while allow_local_id=False requires @sha256:.
    assert assert_image_digest_pinned(LOCAL_IMAGE_ID) == LOCAL_IMAGE_ID
    with pytest.raises(ValueError, match="@sha256"):
        assert_image_digest_pinned(LOCAL_IMAGE_ID, allow_local_id=False)
    assert assert_image_digest_pinned(LOCAL_IMAGE_ID, allow_local_id=True) == LOCAL_IMAGE_ID
    assert assert_image_digest_pinned(REPO_DIGEST, allow_local_id=False) == REPO_DIGEST
    with pytest.raises(ValueError, match="refusing floating tag"):
        assert_image_digest_pinned("multivac-rsi-agent-runner:codex")
    with pytest.raises(ValueError, match="refusing floating tag"):
        assert_image_digest_pinned("multivac-rsi-agent-runner:codex", allow_local_id=True)


def test_resolve_local_docker_image_digest_uses_image_id_without_registry():
    fake = subprocess.CompletedProcess(
        args=["docker", "image", "inspect"],
        returncode=0,
        stdout=f"[]|{LOCAL_IMAGE_ID}\n",
        stderr="",
    )
    with patch("multivac_rsi.agent_cpu.subprocess.run", return_value=fake) as mock_run:
        pinned = resolve_local_docker_image_digest("multivac-rsi-agent-runner:codex")
    assert pinned == LOCAL_IMAGE_ID
    assert mock_run.called


def test_resolve_local_docker_image_digest_prefers_repo_digest_when_present():
    fake = subprocess.CompletedProcess(
        args=["docker", "image", "inspect"],
        returncode=0,
        stdout=f"{json.dumps([REPO_DIGEST])}|{LOCAL_IMAGE_ID}\n",
        stderr="",
    )
    with patch("multivac_rsi.agent_cpu.subprocess.run", return_value=fake):
        pinned = resolve_local_docker_image_digest("multivac-rsi-agent-runner:codex")
    assert pinned == REPO_DIGEST


def test_resolve_local_docker_image_digest_missing_image_raises():
    fake = subprocess.CompletedProcess(
        args=["docker", "image", "inspect"],
        returncode=1,
        stdout="",
        stderr="Error: No such image: multivac-rsi-agent-runner:missing",
    )
    with patch("multivac_rsi.agent_cpu.subprocess.run", return_value=fake):
        with pytest.raises(ValueError, match="was not found"):
            resolve_local_docker_image_digest("multivac-rsi-agent-runner:missing")


def test_resolve_agent_runner_image_auto_pins_local_docker_tag():
    fake = subprocess.CompletedProcess(
        args=["docker", "image", "inspect"],
        returncode=0,
        stdout=f"[]|{LOCAL_IMAGE_ID}\n",
        stderr="",
    )
    with patch("multivac_rsi.agent_cpu.subprocess.run", return_value=fake):
        assert resolve_agent_runner_image("multivac-rsi-agent-runner:codex", allow_local_id=True) == LOCAL_IMAGE_ID
    # Remote/default mode still refuses floating tags without invoking docker.
    with pytest.raises(ValueError, match="@sha256"):
        resolve_agent_runner_image("multivac-rsi-agent-runner:codex", allow_local_id=False)


def test_site_profile_accepts_local_docker_image_id_and_refuses_floating_tag(tmp_path):
    profile = {
        "schema_version": SITE_SCHEMA,
        "control_host": "127.0.0.1",
        "snapshots_root": str(tmp_path / "snaps"),
        "runs_root": str(tmp_path / "runs"),
        "records_root": str(tmp_path / "records"),
        "tmp_root": str(tmp_path / "tmp"),
        "python": "/usr/bin/python3",
        "values": {AGENT_RUNNER_IMAGE_VALUE: LOCAL_IMAGE_ID},
    }
    p = tmp_path / "site.json"
    p.write_text(json.dumps(profile), encoding="utf-8")
    loaded = load_site(p)
    assert loaded["values"][AGENT_RUNNER_IMAGE_VALUE] == LOCAL_IMAGE_ID

    profile["values"][AGENT_RUNNER_IMAGE_VALUE] = "multivac-rsi-agent-runner:codex"
    p.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="must be digest-pinned"):
        load_site(p)


def test_eval_config_and_agent_profile_and_receipt_accept_local_image_id():
    cfg = from_mapping({
        "config_id": "local-docker",
        "benchmark": "b1",
        "targets": [{
            "id": "t1",
            "modality": "llm",
            "adapter": "native",
            "suite": "s1",
            "metrics": [{"id": "accuracy"}],
            "stop": {"mode": "attempts"},
            "evaluator_runtime": {
                "image": LOCAL_IMAGE_ID,
                "fingerprint": "fp-1",
                "entrypoint": "eval.py",
                "dependency_lock": "lock-1",
            },
        }],
    })
    assert validate_evaluation_config(cfg) == []

    prof = AgentProfile(
        name="local-docker-codex",
        harness="codex",
        worker={"image": LOCAL_IMAGE_ID},
    )
    assert prof.worker["image"] == LOCAL_IMAGE_ID
    assert _image_digest(LOCAL_IMAGE_ID) == "sha256:" + "a" * 12


# --- PITFALL-019.1: DockerSiblingBackend --add-host host.docker.internal:host-gateway ---

def test_build_run_argv_adds_host_gateway_for_open_and_omits_for_none():
    open_argv = build_run_argv(
        sleep_s=60,
        docker_bin=["docker"],
        name="n-open",
        image=LOCAL_IMAGE_ID,
        mem_gb=2,
        cpu=1.0,
        network=NetworkMode.OPEN,
        env={},
    )
    assert "--add-host" in open_argv
    idx = open_argv.index("--add-host")
    assert open_argv[idx + 1] == "host.docker.internal:host-gateway"

    none_argv = build_run_argv(
        sleep_s=60,
        docker_bin=["docker"],
        name="n-none",
        image=LOCAL_IMAGE_ID,
        mem_gb=2,
        cpu=1.0,
        network=NetworkMode.NONE,
        env={},
    )
    assert "--add-host" not in none_argv


# --- PITFALL-019.4: Layer lower_ssh=True refused on backend=='docker' ---

def test_layer_preflight_refuses_lower_ssh_true_on_docker_backend():
    base_lower = {
        "agent": {"harness": "codex", "transport": "compute_worker"},
        "compute": {"backend": "docker", "options": {}},
    }
    opts_bad = {
        "evaluation": {
            "plugin": "layer",
            "options": {"base_config": base_lower, "lower_ssh": True},
        }
    }
    with pytest.raises(ValueError, match="lower_ssh=false"):
        _check_layer_lower_runs(opts_bad)

    opts_default = {
        "evaluation": {
            "plugin": "layer",
            "options": {"base_config": base_lower},
        }
    }
    with pytest.raises(ValueError, match="lower_ssh=false"):
        _check_layer_lower_runs(opts_default)

    opts_ok = {
        "evaluation": {
            "plugin": "layer",
            "options": {"base_config": base_lower, "lower_ssh": False},
        }
    }
    _check_layer_lower_runs(opts_ok)
def test_launch_example_pins_local_docker_images_only_for_docker_backend():
    import importlib.util
    spec = importlib.util.spec_from_file_location("launch_example", REPO_ROOT / "scripts/launch_example.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    cfg = {
        "compute": {"backend": "docker", "options": {}},
        "agent": {"worker": {"image": "multivac-rsi-agent-runner:codex"}},
        "task_setup": {
            "options": {
                "evaluation": {
                    "plugin": "layer",
                    "options": {
                        "base_config": {
                            "compute": {"backend": "docker", "options": {}},
                            "agent": {"worker": {"image": "multivac-rsi-agent-runner:pi"}},
                        }
                    },
                }
            }
        },
    }
    fake = subprocess.CompletedProcess(
        args=["docker", "image", "inspect"],
        returncode=0,
        stdout=f"[]|{LOCAL_IMAGE_ID}\n",
        stderr="",
    )
    with patch("multivac_rsi.agent_cpu.subprocess.run", return_value=fake):
        mod._pin_local_docker_images(cfg)
    assert cfg["agent"]["worker"]["image"] == LOCAL_IMAGE_ID
    assert cfg["task_setup"]["options"]["evaluation"]["options"]["base_config"]["agent"]["worker"]["image"] == LOCAL_IMAGE_ID

    rjob_cfg = {
        "compute": {"backend": "rjob", "options": {}},
        "agent": {"worker": {"image": "floating:tag"}},
    }
    mod._pin_local_docker_images(rjob_cfg)
    assert rjob_cfg["agent"]["worker"]["image"] == "floating:tag"
# --- PITFALL-020: Runtime worker + evaluator + rjob backend enforcement ---

def test_docker_sibling_backend_declares_name_and_passes_agent_cpu_worker_local_id():
    from multivac_rsi.compute.backends.docker import DockerSiblingBackend
    from multivac_rsi import agent_cpu

    backend = DockerSiblingBackend(detect=False)
    assert backend.name == "docker"

    class _FakeGw:
        def __init__(self, b):
            self.backend = b
            self._extra_policy_env = {}
        def set_extra_policy_env(self, **kw):
            self._extra_policy_env.update(kw)

    class _FakeCompute:
        def __init__(self, b):
            self._gw = _FakeGw(b)
            self.seen_spec = None
        def lease(self, spec, wait_timeout_s=0.0):
            self.seen_spec = spec
            raise RuntimeError("STOP_AFTER_SPEC")

    fake_compute = _FakeCompute(backend)
    class _Stage:
        name = "init"
    with pytest.raises(RuntimeError, match="STOP_AFTER_SPEC"):
        agent_cpu._run_agent_cpu_worker(
            fake_compute,
            prompt="hi",
            harness="codex",
            image=LOCAL_IMAGE_ID,
            timeout_s=60,
            env={},
            stage=_Stage(),
        )
    assert fake_compute.seen_spec is not None
    assert fake_compute.seen_spec.image == LOCAL_IMAGE_ID

    # Non-docker backend must still refuse bare local Docker Image IDs at _run_agent_cpu_worker
    class _RemoteBackend:
        name = "rjob"
    remote_compute = _FakeCompute(_RemoteBackend())
    with pytest.raises(ValueError, match="@sha256"):
        agent_cpu._run_agent_cpu_worker(
            remote_compute,
            prompt="hi",
            harness="codex",
            image=LOCAL_IMAGE_ID,
            timeout_s=60,
            env={},
            stage=_Stage(),
        )


def test_rjob_backend_refuses_bare_local_docker_image_id():
    from multivac_rsi.compute.backend import BackendError, Capabilities, NetworkMode, Policy, ResolvedLease
    from multivac_rsi.compute.lease import LeaseSpec, Requester, Role
    from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend

    backend = object.__new__(RjobRlaunchBackend)
    backend._default_image = REPO_DIGEST
    backend._max_gpu = 8
    backend._max_cpu = 64
    backend._max_mem_gb = 512
    backend._placeholder_cap = None
    backend._allowed_devices = frozenset()
    backend._enable_sshd = True
    backend.capabilities = lambda: Capabilities(name="rjob-rlaunch", network_modes=frozenset({NetworkMode.NONE, NetworkMode.OPEN}))
    spec = LeaseSpec(role=Role.WORKER, image=LOCAL_IMAGE_ID, timeout_s=60, gpu=0, cpu=1.0, mem_gb=2)
    req = ResolvedLease(
        id="lease-test",
        spec=spec,
        policy=Policy(network=NetworkMode.NONE),
        requester=Requester.HOST,
        task_id="task-test",
        run_id="run-test",
    )
    with pytest.raises(BackendError, match="registry-qualified digest"):
        backend.provision(req)


def test_pin_local_docker_images_covers_evaluator_and_lease_images():
    import importlib.util
    spec = importlib.util.spec_from_file_location("launch_example", REPO_ROOT / "scripts/launch_example.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    cfg = {
        "compute": {"backend": "docker", "options": {}},
        "agent": {"worker": {"image": "multivac-rsi-agent-runner:codex"}},
        "task_setup": {
            "options": {
                "evaluation": {"plugin": "solver-checker", "options": {"image": "local-solver:dev"}},
                "overrides": {"lease_images": {"worker": "local-worker:dev"}},
            }
        },
    }
    fake = subprocess.CompletedProcess(
        args=["docker", "image", "inspect"],
        returncode=0,
        stdout=f"[]|{LOCAL_IMAGE_ID}\n",
        stderr="",
    )
    with patch("multivac_rsi.agent_cpu.subprocess.run", return_value=fake):
        mod._pin_local_docker_images(cfg)
    assert cfg["agent"]["worker"]["image"] == LOCAL_IMAGE_ID
    assert cfg["task_setup"]["options"]["evaluation"]["options"]["image"] == LOCAL_IMAGE_ID
    assert cfg["task_setup"]["options"]["overrides"]["lease_images"]["worker"] == LOCAL_IMAGE_ID


# --- PITFALL-021: External base_config under --config + base_patch clearing REPLACE_WITH_EGRESS_PROXY ---

def test_launch_example_allows_external_base_config_for_caller_config_and_base_patch_clearing_proxy(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("launch_example", REPO_ROOT / "scripts/launch_example.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    site = {
        "schema_version": SITE_SCHEMA,
        "control_host": "127.0.0.1",
        "snapshots_root": str(tmp_path / "snaps"),
        "runs_root": str(tmp_path / "runs"),
        "records_root": str(tmp_path / "records"),
        "tmp_root": str(tmp_path / "tmp"),
        "python": "/usr/bin/python3",
        "values": {AGENT_RUNNER_IMAGE_VALUE: LOCAL_IMAGE_ID},
    }
    ext_base = tmp_path / "custom_base.json"
    ext_base.write_text(json.dumps({
        "package": str(REPO_ROOT / "examples/task_packages/fewshots_p006"),
        "run_dir": "/tmp/placeholder",
        "compute": {"backend": "docker", "options": {}},
        "agent": {
            "transport": "compute_worker",
            "harness": "codex",
            "worker": {"image": LOCAL_IMAGE_ID},
            "env": {"HTTP_PROXY": "REPLACE_WITH_EGRESS_PROXY", "HTTPS_PROXY": "REPLACE_WITH_EGRESS_PROXY"},
        },
        "task_setup": {"plugin": "configured", "options": {}},
    }), encoding="utf-8")

    caller_cfg = {
        "package": str(REPO_ROOT / "examples/task_packages/fewshots_p006"),
        "run_dir": "/tmp/placeholder",
        "compute": {"backend": "docker", "options": {}},
        "agent": {"transport": "compute_worker", "harness": "codex", "worker": {"image": LOCAL_IMAGE_ID}},
        "task_setup": {
            "plugin": "configured",
            "options": {
                "evaluation": {
                    "plugin": "layer",
                    "options": {
                        "base_config": str(ext_base),
                        "base_patch": [{"agent": {"env": {"HTTP_PROXY": None, "HTTPS_PROXY": None}}}],
                        "lower_ssh": False,
                    },
                }
            },
        },
    }
    bound = mod.derive_launch(site, REPO_ROOT, "caller-l3", "run-l3-test", config_text=json.dumps(caller_cfg))
    lower_bound = bound["task_setup"]["options"]["evaluation"]["options"]["base_config"]
    assert isinstance(lower_bound, dict)
    assert "REPLACE_WITH_EGRESS_PROXY" not in json.dumps(lower_bound)
