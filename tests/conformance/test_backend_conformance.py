"""Backend conformance suite.

Any ``ComputeBackend`` adapter should pass these. Add your backend to
``BACKENDS`` (or parametrize from an environment variable in your own CI).
The suite only uses the protocol surface plus ``capabilities()``; behaviour
that a backend declares it does not support is skipped, never faked.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from multivac_rsi.compute.backend import BackendState, ComputeBackend, Mount, NetworkMode, Policy, ResolvedLease
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.backends.mock_pjlab import MockOpenSandboxBackend, MockRjobBackend
from multivac_rsi.compute.lease import LeaseSpec, Requester, Role, new_lease_id

from fakes import FakeGpuBackend

BACKENDS = {
    "local": lambda tmp: LocalProcessBackend(tmp / "units"),
    "fake-gpu": lambda tmp: FakeGpuBackend(),
    "mock-rjob": lambda tmp: MockRjobBackend(tmp / "mock-rjob"),
    "mock-sandbox": lambda tmp: MockOpenSandboxBackend(tmp / "mock-sandbox"),
}


@pytest.fixture(params=sorted(BACKENDS))
def backend(request, tmp_path) -> ComputeBackend:
    return BACKENDS[request.param](tmp_path)


def _resolved(backend: ComputeBackend, gpu: int = 0, session: bool = False) -> ResolvedLease:
    caps = backend.capabilities()
    net = NetworkMode.NONE if NetworkMode.NONE in caps.network_modes else sorted(caps.network_modes, key=lambda m: m.value)[0]
    spec = LeaseSpec(role=Role.WORKER if session else Role.ENV, image="test-image", timeout_s=60, gpu=gpu)
    return ResolvedLease(id=new_lease_id(), spec=spec, requester=Requester.HOST, task_id="t", run_id="r",
                         policy=Policy(network=net, env={"MULTIVAC_RSI_TEST": "1"}, allow_session=session))


def test_is_protocol_instance(backend):
    assert isinstance(backend, ComputeBackend)
    caps = backend.capabilities()
    assert caps.name and caps.network_modes


def test_provision_status_destroy(backend):
    h = backend.provision(_resolved(backend))
    st = backend.status(h)
    assert st in (BackendState.PENDING, BackendState.STARTING, BackendState.RUNNING)
    for _ in range(100):
        if backend.status(h) == BackendState.RUNNING:
            break
    assert backend.status(h) == BackendState.RUNNING
    rep = backend.destroy(h)
    assert rep.final_state in (BackendState.GONE, BackendState.EXITED)
    assert backend.status(h) == BackendState.GONE
    # usage never reports a measured zero for unmeasured GPU time
    caps = backend.capabilities()
    if not caps.measures_gpu_time:
        assert rep.usage.gpu_s is None


def test_exec_env_and_exit_code(backend):
    h = backend.provision(_resolved(backend))
    while backend.status(h) != BackendState.RUNNING:
        pass
    r = backend.exec(h, ["python", "-c", "import os,sys;print(os.environ.get('MULTIVAC_RSI_TEST'));sys.exit(0)"],
                     {"MULTIVAC_RSI_TEST": "1"}, timeout_s=30)
    assert r.exit_code == 0 and "1" in r.stdout
    backend.destroy(h)


def test_copy_roundtrip_and_missing(backend, tmp_path):
    h = backend.provision(_resolved(backend))
    while backend.status(h) != BackendState.RUNNING:
        pass
    src = tmp_path / "in.bin"
    src.write_bytes(b"\x00\x01payload")
    backend.copy_in(h, str(src), "/job/in.bin")
    out_dir = tmp_path / "out"
    backend.copy_out(h, "/job/in.bin", str(out_dir))
    assert (out_dir / "in.bin").read_bytes() == b"\x00\x01payload"
    with pytest.raises(FileNotFoundError):
        backend.copy_out(h, "/job/nope", str(tmp_path / "o2"))
    backend.destroy(h)


def test_sessions_match_capabilities(backend):
    caps = backend.capabilities()
    h = backend.provision(_resolved(backend, session=caps.sessions))
    while backend.status(h) != BackendState.RUNNING:
        pass
    if not caps.sessions:
        with pytest.raises(Exception):
            backend.open_channel(h)
    else:
        ch = backend.open_channel(h)
        r = ch.run(["python", "-c", "print('hi')"], 30)
        assert r.exit_code == 0 and "hi" in r.stdout
        ch.close()
    backend.destroy(h)


def test_capabilities_reject_unsupported(backend):
    caps = backend.capabilities()
    spec = LeaseSpec(role=Role.TRAIN, image="x", timeout_s=10, gpu=caps.max_gpu_per_lease + 1)
    pol = Policy(network=NetworkMode.NONE, mounts=(Mount("a", "/b", True),), allow_session=True)
    why = caps.unsupported(ResolvedLease(id=new_lease_id(), spec=spec, policy=pol, requester=Requester.HOST,
                                         task_id="t", run_id="r"))
    assert any("GPU" in w for w in why)
    if not caps.read_only_mounts:
        assert any("read-only mounts" in w for w in why)
    if NetworkMode.NONE not in caps.network_modes:
        assert any("network=none" in w for w in why)
