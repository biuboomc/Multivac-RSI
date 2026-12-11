"""Unit tests for backend-decoupled local image pinning, Capabilities preflight, and Dockerfile usability."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from multivac_rsi import agent_cpu
from multivac_rsi.agent_cpu import (
    assert_image_digest_pinned,
    is_digest_pinned_image,
    is_local_image_id,
    resolve_agent_runner_image,
)
from multivac_rsi.agent_profiles import AgentProfile
from multivac_rsi.compute.backend import BackendError, Capabilities, NetworkMode, Policy, ResolvedLease
from multivac_rsi.compute.backends import (
    _REGISTRY,
    backend_supports_direct_ssh,
    backend_supports_local_image_ids,
    register,
    resolve_backend_image,
)
from multivac_rsi.compute.backends.docker import DockerSiblingBackend, build_run_argv
from multivac_rsi.compute.lease import LeaseSpec, Requester, Role
from multivac_rsi.eval_config import from_mapping, validate_evaluation_config
from multivac_rsi.run_config import _check_layer_lower_runs, _image_digest
from multivac_rsi.site_profile import AGENT_RUNNER_IMAGE_VALUE, SITE_SCHEMA, load_site

LOCAL_IMAGE_ID = "sha256:" + "a" * 64
REPO_DIGEST = "registry.example/team/agent-runner@sha256:" + "b" * 64
REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_launch_example():
    spec = importlib.util.spec_from_file_location("launch_example", REPO_ROOT / "scripts/launch_example.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# --- Architectural Decoupling Guard ---

def test_core_modules_do_not_hardcode_docker_backend_names_or_cli():
    """Core platform modules must inspect backend Capabilities/protocols, never hardcode 'docker'."""
    for rel in (
        "src/multivac_rsi/agent_cpu.py",
        "src/multivac_rsi/run_config.py",
        "src/multivac_rsi/site_profile.py",
        "scripts/launch_example.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "DockerSiblingBackend" not in text, f"{rel} hardcodes DockerSiblingBackend"
        assert '== "docker"' not in text and "== 'docker'" not in text, f"{rel} hardcodes backend == 'docker'"
        assert "docker_bin" not in text, f"{rel} hardcodes docker_bin"
        assert "image inspect" not in text, f"{rel} hardcodes container CLI inspect"


def test_custom_non_docker_backend_works_through_capabilities_and_resolve_image():
    """Any pluggable backend declaring local_image_ids=True + resolve_image() works without core edits."""
    custom_id = "sha256:" + "c" * 64

    class _FakePodmanBackend:
        def capabilities(self) -> Capabilities:
            return Capabilities(name="podman-test", local_image_ids=True, direct_ssh=False)

        def resolve_image(self, image: str) -> str:
            return custom_id if image == "my-podman-img:dev" else image

    register("podman-test", _FakePodmanBackend)
    try:
        assert backend_supports_local_image_ids("podman-test") is True
        assert backend_supports_direct_ssh("podman-test") is False
        assert resolve_backend_image("podman-test", "my-podman-img:dev") == custom_id

        # Layer lower_ssh=True preflight catches podman-test automatically via DirectSshBackend protocol
        opts = {
            "evaluation": {
                "plugin": "layer",
                "options": {
                    "base_config": {
                        "agent": {"harness": "codex", "transport": "compute_worker"},
                        "compute": {"backend": "podman-test", "options": {}},
                    },
                    "lower_ssh": True,
                },
            }
        }
        with pytest.raises(ValueError, match="lower_ssh=false"):
            _check_layer_lower_runs(opts)

        # launch_example._pin_backend_local_images pins images for podman-test automatically
        mod = _load_launch_example()
        cfg = {
            "compute": {"backend": "podman-test", "options": {}},
            "agent": {"worker": {"image": "my-podman-img:dev"}},
            "task_setup": {
                "options": {
                    "evaluation": {"plugin": "solver-checker", "options": {"image": "my-podman-img:dev"}},
                    "overrides": {"lease_images": {"worker": "my-podman-img:dev"}},
                }
            },
        }
        mod._pin_backend_local_images(cfg)
        assert cfg["agent"]["worker"]["image"] == custom_id
        assert cfg["task_setup"]["options"]["evaluation"]["options"]["image"] == custom_id
        assert cfg["task_setup"]["options"]["overrides"]["lease_images"]["worker"] == custom_id
    finally:
        _REGISTRY.pop("podman-test", None)


# --- PITFALL-017 & PITFALL-022: Dockerfile dsh import + /workspace writable under --cap-drop ALL ---

def test_dockerfile_dsh_import_and_writable_workspace():
    text = (REPO_ROOT / "docker/agent-runner/Dockerfile").read_text(encoding="utf-8")
    assert "import deepseek_harness_sdk" not in text
    assert text.count('python -c "import deepseek_harness"') >= 2
    assert "chmod 0777 /workspace" in text


# --- PITFALL-018 / PITFALL-020 / PITFALL-023: Immutable local Image ID pinning ---

def test_local_image_id_helpers():
    assert is_local_image_id(LOCAL_IMAGE_ID)
    assert not is_local_image_id("sha256:short")
    assert not is_local_image_id("multivac-rsi-agent-runner:codex")
    assert not is_local_image_id(REPO_DIGEST)

    assert is_digest_pinned_image(REPO_DIGEST, allow_local_id=False)
    assert not is_digest_pinned_image(LOCAL_IMAGE_ID, allow_local_id=False)
    assert is_digest_pinned_image(LOCAL_IMAGE_ID, allow_local_id=True)
    assert not is_digest_pinned_image("multivac-rsi-agent-runner:codex", allow_local_id=True)


def test_assert_image_digest_pinned_respects_allow_local_id():
    assert assert_image_digest_pinned(LOCAL_IMAGE_ID) == LOCAL_IMAGE_ID
    with pytest.raises(ValueError, match="@sha256"):
        assert_image_digest_pinned(LOCAL_IMAGE_ID, allow_local_id=False)
    assert assert_image_digest_pinned(LOCAL_IMAGE_ID, allow_local_id=True) == LOCAL_IMAGE_ID
    assert assert_image_digest_pinned(REPO_DIGEST, allow_local_id=False) == REPO_DIGEST
    with pytest.raises(ValueError, match="refusing floating tag"):
        assert_image_digest_pinned("multivac-rsi-agent-runner:codex")
    with pytest.raises(ValueError, match="refusing floating tag"):
        assert_image_digest_pinned("multivac-rsi-agent-runner:codex", allow_local_id=True)


def test_docker_backend_resolve_image_pins_to_image_id_or_repo_digest():
    backend = DockerSiblingBackend(docker_bin=["docker"], detect=False)
    assert backend.capabilities().local_image_ids is True

    fake_id = subprocess.CompletedProcess(
        args=["docker", "image", "inspect"], returncode=0, stdout=f"[]|{LOCAL_IMAGE_ID}\n", stderr=""
    )
    with patch("multivac_rsi.compute.backends.docker.subprocess.run", return_value=fake_id):
        assert backend.resolve_image("multivac-rsi-agent-runner:codex") == LOCAL_IMAGE_ID

    fake_repo = subprocess.CompletedProcess(
        args=["docker", "image", "inspect"], returncode=0, stdout=f"{json.dumps([REPO_DIGEST])}|{LOCAL_IMAGE_ID}\n", stderr=""
    )
    with patch("multivac_rsi.compute.backends.docker.subprocess.run", return_value=fake_repo):
        assert backend.resolve_image("multivac-rsi-agent-runner:codex") == REPO_DIGEST

    fake_missing = subprocess.CompletedProcess(
        args=["docker", "image", "inspect"], returncode=1, stdout="", stderr="No such image"
    )
    with patch("multivac_rsi.compute.backends.docker.subprocess.run", return_value=fake_missing):
        with pytest.raises(ValueError, match="was not found"):
            backend.resolve_image("multivac-rsi-agent-runner:missing")


def test_resolve_agent_runner_image_uses_injected_resolver():
    assert (
        resolve_agent_runner_image(
            "multivac-rsi-agent-runner:codex",
            allow_local_id=True,
            image_resolver=lambda _: LOCAL_IMAGE_ID,
        )
        == LOCAL_IMAGE_ID
    )
    with pytest.raises(ValueError, match="@sha256"):
        resolve_agent_runner_image("multivac-rsi-agent-runner:codex", allow_local_id=False)


def test_site_profile_eval_config_agent_profile_and_receipt_accept_local_image_id(tmp_path):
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
    assert load_site(p)["values"][AGENT_RUNNER_IMAGE_VALUE] == LOCAL_IMAGE_ID

    profile["values"][AGENT_RUNNER_IMAGE_VALUE] = "multivac-rsi-agent-runner:codex"
    p.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="must be digest-pinned"):
        load_site(p)

    cfg = from_mapping({
        "config_id": "local-id-test",
        "benchmark": "b1",
        "targets": [{
            "id": "t1", "modality": "llm", "adapter": "native", "suite": "s1",
            "metrics": [{"id": "accuracy"}], "stop": {"mode": "attempts"},
            "evaluator_runtime": {
                "image": LOCAL_IMAGE_ID, "fingerprint": "fp-1", "entrypoint": "eval.py", "dependency_lock": "lock-1",
            },
        }],
    })
    assert validate_evaluation_config(cfg) == []
    assert AgentProfile(name="local-codex", harness="codex", worker={"image": LOCAL_IMAGE_ID}).worker["image"] == LOCAL_IMAGE_ID
    assert _image_digest(LOCAL_IMAGE_ID) == "sha256:" + "a" * 12


def test_solver_checker_and_framework_group_accept_local_image_id_and_refuse_floating_tag():
    sc_text = (REPO_ROOT / "plugins/multivac-rsi-evals-solvers/src/multivac_rsi_evals_solvers/solver_checker.py").read_text(encoding="utf-8")
    assert "sha256:[0-9a-f]{64}" in sc_text
    pattern = re.compile(r"(?:[^@\s]+@sha256:[0-9a-f]{64}|sha256:[0-9a-f]{64})")
    assert pattern.fullmatch(LOCAL_IMAGE_ID)
    assert pattern.fullmatch(REPO_DIGEST)
    assert not pattern.fullmatch("solver:latest")
    assert not pattern.fullmatch("sha256:short")

    from multivac_rsi_evals_frameworks.framework_group import _DIGEST
    assert _DIGEST.search(LOCAL_IMAGE_ID)
    assert _DIGEST.search(REPO_DIGEST)
    assert not _DIGEST.search("eval:latest")


def test_agent_cpu_worker_reads_capabilities_local_image_ids():
    class _Stage:
        name = "init"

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

    # Local container backend declaring Capabilities.local_image_ids=True passes
    docker_compute = _FakeCompute(DockerSiblingBackend(detect=False))
    with pytest.raises(RuntimeError, match="STOP_AFTER_SPEC"):
        agent_cpu._run_agent_cpu_worker(
            docker_compute, prompt="hi", harness="codex", image=LOCAL_IMAGE_ID, timeout_s=60, env={}, stage=_Stage()
        )
    assert docker_compute.seen_spec.image == LOCAL_IMAGE_ID

    # Remote backend declaring local_image_ids=False refuses bare sha256:<64hex>
    class _RemoteBackend:
        def capabilities(self) -> Capabilities:
            return Capabilities(name="remote-cluster", local_image_ids=False)

    remote_compute = _FakeCompute(_RemoteBackend())
    with pytest.raises(ValueError, match="@sha256"):
        agent_cpu._run_agent_cpu_worker(
            remote_compute, prompt="hi", harness="codex", image=LOCAL_IMAGE_ID, timeout_s=60, env={}, stage=_Stage()
        )


def test_rjob_backend_refuses_bare_local_image_id():
    from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend

    backend = object.__new__(RjobRlaunchBackend)
    backend._default_image = REPO_DIGEST
    backend._max_gpu = 8
    backend._enable_sshd = True
    backend.capabilities = lambda: Capabilities(name="rjob-rlaunch", network_modes=frozenset({NetworkMode.NONE, NetworkMode.OPEN}))
    spec = LeaseSpec(role=Role.WORKER, image=LOCAL_IMAGE_ID, timeout_s=60, gpu=0, cpu=1.0, mem_gb=2)
    req = ResolvedLease(
        id="lease-test", spec=spec, policy=Policy(network=NetworkMode.NONE),
        requester=Requester.HOST, task_id="task-test", run_id="run-test",
    )
    with pytest.raises(BackendError, match="registry-qualified digest"):
        backend.provision(req)


# --- PITFALL-019.1: DockerSiblingBackend --add-host host.docker.internal:host-gateway ---

def test_build_run_argv_adds_host_gateway_for_open_and_omits_for_none():
    open_argv = build_run_argv(
        sleep_s=60, docker_bin=["docker"], name="n-open", image=LOCAL_IMAGE_ID,
        mem_gb=2, cpu=1.0, network=NetworkMode.OPEN, env={},
    )
    assert "--add-host" in open_argv
    assert open_argv[open_argv.index("--add-host") + 1] == "host.docker.internal:host-gateway"

    none_argv = build_run_argv(
        sleep_s=60, docker_bin=["docker"], name="n-none", image=LOCAL_IMAGE_ID,
        mem_gb=2, cpu=1.0, network=NetworkMode.NONE, env={},
    )
    assert "--add-host" not in none_argv


# --- PITFALL-019.4: Layer lower_ssh=True refused for any backend without DirectSshBackend ---

def test_layer_preflight_refuses_lower_ssh_true_when_backend_lacks_direct_ssh():
    base_lower = {
        "agent": {"harness": "codex", "transport": "compute_worker"},
        "compute": {"backend": "docker", "options": {}},
    }
    with pytest.raises(ValueError, match="lower_ssh=false"):
        _check_layer_lower_runs({"evaluation": {"plugin": "layer", "options": {"base_config": base_lower, "lower_ssh": True}}})
    with pytest.raises(ValueError, match="lower_ssh=false"):
        _check_layer_lower_runs({"evaluation": {"plugin": "layer", "options": {"base_config": base_lower}}})
    _check_layer_lower_runs({"evaluation": {"plugin": "layer", "options": {"base_config": base_lower, "lower_ssh": False}}})


# --- PITFALL-021: External base_config under --config + base_patch clearing REPLACE_WITH_EGRESS_PROXY ---

def test_launch_example_allows_external_base_config_for_caller_config_and_base_patch_clearing_proxy(tmp_path):
    mod = _load_launch_example()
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
            "transport": "compute_worker", "harness": "codex",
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
# --- PITFALL-024: Unexpanded template options must not silently break capability/image probing ---

def test_backend_capabilities_and_resolve_image_handle_unexpanded_template_options():
    # Regression guard for PITFALL-024: RunConfig.load passes {"workspace_root": "{run_dir}"}
    # before path expansion; probing static capabilities must not swallow ValueError and return False.
    assert backend_supports_local_image_ids("docker", {"workspace_root": "{run_dir}"}) is True
    assert backend_supports_direct_ssh("docker", {"workspace_root": "{run_dir}"}) is False

    fake_id = subprocess.CompletedProcess(
        args=["docker", "image", "inspect"], returncode=0, stdout=f"[]|{LOCAL_IMAGE_ID}\n", stderr=""
    )
    with patch("multivac_rsi.compute.backends.docker.subprocess.run", return_value=fake_id):
        resolved = resolve_backend_image(
            "docker",
            "multivac-rsi-agent-runner:codex",
            {"workspace_root": "{run_dir}", "docker_bin": ["docker"]},
        )
    assert resolved == LOCAL_IMAGE_ID


def test_run_config_load_with_unexpanded_workspace_root_accepts_local_image_id(tmp_path):
    from multivac_rsi.run_config import SCHEMA, RunConfig

    run_dir = tmp_path / "run1"
    cfg_path = tmp_path / "local_docker_run.json"
    cfg_path.write_text(json.dumps({
        "schema_version": SCHEMA,
        "package": str(REPO_ROOT / "examples/task_packages/fewshots_p006"),
        "run_dir": str(run_dir),
        "compute": {"backend": "docker", "options": {"workspace_root": "{run_dir}"}},
        "agent": {
            "transport": "compute_worker",
            "harness": "codex",
            "driver": {"kind": "openai_compatible", "base_url": "https://api.example/v1", "model": "m", "api_key_env": "K", "api_protocol": "responses", "output_limit_parameter": "max_output_tokens"},
            "worker": {
                "image": LOCAL_IMAGE_ID,
                "gate": {"listen": "tcp://127.0.0.1:0", "advertise_host": "host.docker.internal"},
            },
        },
        "task_setup": {"plugin": "configured", "options": {}},
    }), encoding="utf-8")
    loaded = RunConfig.load(cfg_path)
    assert loaded.worker["image"] == LOCAL_IMAGE_ID


def test_backend_capability_probing_does_not_create_run_dir_paths(tmp_path):
    """Probing backend capabilities or image resolution during config.check() must never
    instantiate a backend with filesystem directory options that mkdir inside a fresh run_dir."""
    from multivac_rsi.compute.backends import _REGISTRY, register

    nonexistent_root = tmp_path / "fresh-run"
    nonexistent_transfer = nonexistent_root / "transfer_temp"
    assert not nonexistent_root.exists()

    assert backend_supports_local_image_ids("local", {"root": str(nonexistent_root)}) is False
    assert not nonexistent_root.exists()

    class _MkdirOnPathBackend:
        def __init__(self, *, transfer_temp_root=None, workspace_root=None):
            if transfer_temp_root:
                Path(transfer_temp_root).mkdir(parents=True, exist_ok=True)
            if workspace_root:
                Path(workspace_root).mkdir(parents=True, exist_ok=True)

        def capabilities(self):
            return Capabilities(name="mkdir-test", local_image_ids=False)

    register("mkdir-probe-test", _MkdirOnPathBackend)
    try:
        assert backend_supports_local_image_ids(
            "mkdir-probe-test",
            {
                "transfer_temp_root": str(nonexistent_transfer),
                "workspace_root": str(nonexistent_root),
            },
        ) is False
        assert not nonexistent_root.exists()
        assert not nonexistent_transfer.exists()
    finally:
        _REGISTRY.pop("mkdir-probe-test", None)
