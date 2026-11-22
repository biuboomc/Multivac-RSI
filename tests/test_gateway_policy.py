"""The execution boundary, as enforced by PolicyGateway."""

import dataclasses
import threading

import pytest

from multivac_rsi.budget import LedgerKind
from multivac_rsi.compute.backend import BackendError, NetworkMode
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, LeaseState, Role
from multivac_rsi.compute.session import CommandDenied
from multivac_rsi.host import Host
from multivac_rsi.spec import ComputeMode

from conftest import make_task


def _spec(role, gpu=0, timeout=60, image="img"):
    return LeaseSpec(role=role, image=image, timeout_s=timeout, gpu=gpu)


# ---------------------------------------------------------------- role gating
@pytest.mark.parametrize("role", [Role.HEVAL, Role.JUDGE, Role.AGENT])
def test_agent_cannot_request_hidden_roles(gpu_host: Host, role):
    ctx = gpu_host.agent_context()
    with pytest.raises(LeaseRejected) as ei:
        ctx.compute.request(_spec(role))
    assert ei.value.code == "policy"
    rej = gpu_host.ledger.of_kind(LedgerKind.REJECTED)
    assert len(rej) == 1 and role.value in rej[0].note
    assert gpu_host.backend.provisioned == []  # never reached the backend


def test_host_may_request_heval(gpu_host: Host):
    lid = gpu_host.host_compute().request(_spec(Role.HEVAL, gpu=1))
    assert gpu_host.gateway.state(lid) == LeaseState.READY
    req = gpu_host.backend.provisioned[-1]
    assert req.policy.gpu_pool == "heval"
    assert any(m.dst == "/heval" and m.read_only for m in req.policy.mounts)
    gpu_host.host_compute().release(lid)


def test_shared_host_mount_is_host_only_and_requires_backend_support(gpu_host: Host):
    lid = gpu_host.host_compute().request(_spec(Role.HEVAL, gpu=1))
    with pytest.raises(LeaseRejected, match="agent cannot inspect"):
        gpu_host.agent_context().compute.host_mount_path(lid)
    with pytest.raises(BackendError, match="no Host shared mount"):
        gpu_host.host_compute().host_mount_path(lid)
    with pytest.raises(LeaseRejected, match="agent cannot inspect"):
        gpu_host.agent_context().compute.agent_mount_path(lid)
    with pytest.raises(BackendError, match="no Agent shared mount"):
        gpu_host.host_compute().agent_mount_path(lid)
    gpu_host.host_compute().release(lid)


@pytest.mark.parametrize('path',['relative','/','/workspace/../private','//workspace','/workspace\nprivate'])
def test_agent_workspace_mapping_rejects_invalid_backend_paths(gpu_host,monkeypatch,path):
    lid=gpu_host.host_compute().request(_spec(Role.HEVAL,gpu=1))
    monkeypatch.setattr(gpu_host.backend,'agent_mount_path',lambda handle:path,raising=False)
    with pytest.raises(BackendError,match='mapping is invalid'):
        gpu_host.host_compute().agent_mount_path(lid)
    gpu_host.host_compute().release(lid)


def test_agent_workspace_mapping_uses_backend_value(gpu_host,monkeypatch):
    lid=gpu_host.host_compute().request(_spec(Role.HEVAL,gpu=1))
    monkeypatch.setattr(gpu_host.backend,'agent_mount_path',lambda handle:'/custom/research',raising=False)
    assert gpu_host.host_compute().agent_mount_path(lid)=='/custom/research'
    gpu_host.host_compute().release(lid)



def test_monitor_snapshot_reports_a_busy_lease_from_its_record(gpu_host: Host):
    lid = gpu_host.host_compute().request(_spec(Role.HEVAL, gpu=1))
    live = gpu_host.gateway._live[lid]
    held, done = threading.Event(), threading.Event()

    def hold():  # e.g. a long exec holds the lease from another thread
        with live.lock:
            held.set()
            done.wait(10)

    holder = threading.Thread(target=hold)
    holder.start()
    held.wait(10)
    try:
        [row] = [r for r in gpu_host.gateway.monitor_snapshot() if r["lease_id"] == str(lid)]
    finally:
        done.set()
        holder.join()
    assert row["source"] == "busy_control_record"
    assert (row["role"], row["state"], row["requested_gpu"]) == ("heval", "READY", 1)
    [row] = [r for r in gpu_host.gateway.monitor_snapshot() if r["lease_id"] == str(lid)]
    assert row["source"] == "cached_control_record" and row["state"] == "READY"
    gpu_host.host_compute().release(lid)

def test_worker_role_requires_interactive_mode(fake_backend, tmp_path):
    task = make_task(strict=True, compute_mode=ComputeMode.JOB)
    assert Role.WORKER not in task.agent_requestable
    h = Host.create(task, fake_backend, tmp_path / "r", secrets={"AGENT_LLM_KEY": "k", "JUDGE_LLM_KEY": "j"})
    with pytest.raises(LeaseRejected):
        h.agent_context().compute.request(_spec(Role.WORKER, gpu=1))
    h.close()


def test_gpu_over_role_max_is_policy_rejection(gpu_host: Host):
    with pytest.raises(LeaseRejected) as ei:
        gpu_host.agent_context().compute.request(_spec(Role.TRAIN, gpu=2))  # strict table: train max 1
    assert ei.value.code == "policy"


# ---------------------------------------------------------- capability gating
def test_strict_task_rejected_by_local_backend(strict_task, tmp_path):
    """Local backend only offers NetworkMode.OPEN -> strict policy (NONE) must be *rejected*, not degraded."""
    h = Host.create(strict_task, LocalProcessBackend(tmp_path / "u"), tmp_path / "r",
                    secrets={"AGENT_LLM_KEY": "k", "JUDGE_LLM_KEY": "j"})
    with pytest.raises(LeaseRejected) as ei:
        h.agent_context().compute.request(_spec(Role.ENV))
    assert ei.value.code == "capability"
    assert "network=none" in ei.value.reason
    h.close()


def test_pinned_gpu_type_mismatch_rejected(fake_backend, tmp_path):
    from multivac_rsi.spec import strict_role_table
    task = make_task(strict=True, compute_mode=ComputeMode.JOB)
    roles = strict_role_table(train_gpu=1, gpu_types=("H100",))  # fake backend has A100-80G only
    task = dataclasses.replace(task, roles=roles)
    h = Host.create(task, fake_backend, tmp_path / "r", secrets={"AGENT_LLM_KEY": "k", "JUDGE_LLM_KEY": "j"})
    with pytest.raises(LeaseRejected) as ei:
        h.agent_context().compute.request(_spec(Role.TRAIN, gpu=1))
    assert "gpu types" in ei.value.reason
    h.close()


# ----------------------------------------------------------------- env policy
def test_policy_env_wins_over_agent_env(gpu_host: Host):
    ctx = gpu_host.agent_context()
    lid = ctx.compute.request(_spec(Role.WORKER, gpu=1))
    res = ctx.compute.exec(lid, ["echo"], timeout_s=5,
                           env={"AGENT_LLM_KEY": "stolen", "MULTIVAC_RSI_ROLE": "heval", "MY_VAR": "1", "OPENAI_API_KEY": "x"})
    assert "AGENT_LLM_KEY=sk-agent" in res.stdout      # secret injected by host, agent value ignored
    assert "MULTIVAC_RSI_ROLE=worker" in res.stdout
    assert "MY_VAR=1" in res.stdout
    assert "OPENAI_API_KEY" not in res.stdout           # reserved prefix dropped
    ctx.compute.release(lid)


def test_train_lease_has_no_network_and_no_secrets(gpu_host: Host):
    ctx = gpu_host.agent_context()
    lid = ctx.compute.request(_spec(Role.TRAIN, gpu=1))
    req = gpu_host.backend.provisioned[-1]
    assert req.policy.network is NetworkMode.NONE
    assert "AGENT_LLM_KEY" not in req.policy.env
    assert req.policy.mounts == ()
    ctx.compute.release(lid)


# ------------------------------------------------------------------ sessions
def test_session_only_on_worker_and_denylist_enforced(gpu_host: Host):
    ctx = gpu_host.agent_context()
    train = ctx.compute.request(_spec(Role.TRAIN, gpu=1))
    with pytest.raises(LeaseRejected):
        ctx.compute.open_session(train)
    ctx.compute.release(train)

    worker = ctx.compute.request(_spec(Role.WORKER, gpu=1))
    with ctx.compute.session(worker) as sh:
        ok = sh.run("python train.py --epochs 1")
        assert ok.ok
        for bad in ("ssh gpu-node-3", "curl http://evil", "echo hi && scp x host:", "nvidia-smi -r"):
            with pytest.raises(CommandDenied):
                sh.run(bad)
    cmds = gpu_host.ledger.of_kind(LedgerKind.SESSION_CMD)
    assert len(cmds) == 5
    assert sum(1 for c in cmds if c.data["denied"]) == 4
    ctx.compute.release(worker)


# ------------------------------------------------------------- quota / budget
def test_concurrency_quota(gpu_host: Host):
    ctx = gpu_host.agent_context()
    leases = [ctx.compute.request(_spec(Role.ENV)) for _ in range(4)]
    with pytest.raises(LeaseRejected) as ei:
        ctx.compute.request(_spec(Role.ENV))
    assert ei.value.code == "quota"
    for l in leases:
        ctx.compute.release(l)
    ctx.compute.release(ctx.compute.request(_spec(Role.ENV)))  # freed


def test_missing_secret_is_infra_failure_not_agent_fault(fake_backend, tmp_path):
    from multivac_rsi.compute.backend import BackendError
    task = make_task(strict=True)
    h = Host.create(task, fake_backend, tmp_path / "r", secrets={})  # AGENT_LLM_KEY not provisioned
    with pytest.raises(BackendError):
        h.agent_context().compute.request(_spec(Role.WORKER, gpu=1))
    assert h.ledger.of_kind(LedgerKind.INFRA_FAILURE)
    assert h.ledger.of_kind(LedgerKind.REJECTED) == []
    h.close()


def test_agent_cannot_operate_host_heval_lease(gpu_host: Host):
    """Ownership AuthZ: agent ComputeClient cannot exec/release a Host HEVAL lease."""
    heval = gpu_host.host_compute().request(_spec(Role.HEVAL, gpu=1))
    agent = gpu_host.agent_context().compute
    with pytest.raises(LeaseRejected) as ei:
        agent.exec(heval, ["echo"], timeout_s=5)
    assert ei.value.code == "authz"
    with pytest.raises(LeaseRejected) as ei2:
        agent.release(heval)
    assert ei2.value.code == "authz"
    gpu_host.host_compute().release(heval)
