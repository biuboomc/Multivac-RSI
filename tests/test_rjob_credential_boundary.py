import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest

from multivac_rsi.compute.backend import BackendError
from multivac_rsi.compute.backends.rjob_rlaunch import RjobRlaunchBackend, _NO_SERVICE_ACCOUNT_SUBMIT
from rjob_site import rjob_site
from multivac_rsi.compute.lease import ExecResult
from test_rjob_rlaunch import FakeTransport


def test_sdk_submission_disables_tokens_on_every_task_before_create(monkeypatch):
    struct, entry = ModuleType("brainpp.rjob.struct"), ModuleType("brainpp.rjob.__main__")
    class Job:
        def to_k8s_template(self, namespace):
            return {"spec":{"taskSpecs":{
                "agent":{"template":{"spec":{"containers":[{"image":"agent-image"}]}}},
                "train":{"template":{"spec":{"containers":[{"image":"train-image"}]}}}}}}
    observed = []
    struct.Job = Job
    entry.main = lambda: observed.append(Job().to_k8s_template("research"))
    monkeypatch.setitem(sys.modules,"brainpp.rjob.struct",struct)
    monkeypatch.setitem(sys.modules,"brainpp.rjob.__main__",entry)
    exec(_NO_SERVICE_ACCOUNT_SUBMIT,{})
    assert observed
    tasks = observed[0]["spec"]["taskSpecs"]
    assert all(task["template"]["spec"]["automountServiceAccountToken"] is False for task in tasks.values())
    assert tasks["train"]["template"]["spec"]["containers"][0]["image"] == "train-image"


def test_secure_submit_uses_control_sdk_but_other_operations_keep_cli():
    transport = FakeTransport()
    backend = RjobRlaunchBackend(**rjob_site(transport=transport))
    backend._run_rjob(["submit","--gpu=0"],timeout_s=30)
    assert transport.wire_calls[0][:2] == ["/usr/bin/python3","-c"]
    assert "automountServiceAccountToken" in transport.wire_calls[0][2]
    assert transport.wire_calls[0][3:] == ["submit","--gpu=0"]
    backend._run_rjob(["get","owned-job"],timeout_s=30)
    assert transport.wire_calls[-1] == ["rjob","get","owned-job"]


@pytest.mark.parametrize("exit_code",[0,23])
def test_credential_probe_rejects_exposure_and_only_caches_success(tmp_path,monkeypatch,exit_code):
    backend = RjobRlaunchBackend(**rjob_site(transport=FakeTransport()))
    job = SimpleNamespace(lock=threading.RLock(),credential_boundary_checked=False)
    commands, closed = [], []
    channel = SimpleNamespace(run=lambda argv,timeout: commands.append(argv) or ExecResult(exit_code,"path presence only","",0),
                              close=lambda:closed.append(True))
    monkeypatch.setattr(backend,"_channel_for",lambda _:channel)
    monkeypatch.setattr(backend,"_log",lambda *args:None)
    if exit_code:
        with pytest.raises(BackendError,match="refusing execution"):
            backend._check_credential_boundary(job)
        assert job.credential_boundary_checked is False
    else:
        backend._check_credential_boundary(job)
        backend._check_credential_boundary(job)
        assert job.credential_boundary_checked is True and len(commands) == 1
    assert closed == [True]
    assert "serviceaccount/token" in commands[0][-1]
    assert "BRAINPP_SECRET_ACCESS_KEY" in commands[0][-1]
