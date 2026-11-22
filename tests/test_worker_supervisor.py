"""Real CPU subprocess supervision; launcher is an explicit unconfined fixture."""
import os
import subprocess
import sys
import time
import pytest
from multivac_rsi.compute.execution_admission import DurableExecutionAdmission
from multivac_rsi.compute.worker_supervisor import WorkerExecutionSupervisor
from multivac_rsi.compute.execution import ExecutionRequest
from multivac_rsi.compute.backend import BackendObservationError


@pytest.fixture
def worker(tmp_path):
    calls=[]
    def launch(resource,request):
        calls.append((resource,request.request_id))
        return subprocess.Popen(list(request.argv),env={**os.environ,**dict(request.env)},
            stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    admission=DurableExecutionAdmission(tmp_path,authority_sha256='a'*64)
    supervisor=WorkerExecutionSupervisor(admission,launcher=launch,max_output_bytes=128)
    try:yield supervisor,calls,tmp_path
    finally:supervisor.close()


def terminal(supervisor,resource,handle):
    deadline=time.monotonic()+5
    while time.monotonic()<deadline:
        observed=supervisor.observe(resource,handle)
        if observed.terminal:return observed
        time.sleep(.01)
    pytest.fail('original worker command did not become terminal')


def test_original_worker_result_is_collected_once_with_bounded_output(worker):
    supervisor,calls,_=worker
    request=ExecutionRequest('one',(sys.executable,'-c',"import sys; print('original'); print('diagnostic',file=sys.stderr)"),{},5)
    handle=supervisor.begin('worker-one',request)
    assert supervisor.begin('worker-one',request)==handle and supervisor.lookup('worker-one','one')==handle
    result=terminal(supervisor,'worker-one',handle)
    assert result.state=='completed' and result.result.stdout.strip()=='original'
    assert result.result.stderr.strip()=='diagnostic' and result.result.duration_s>=0
    assert supervisor.observe('worker-one',handle)==result and calls==[('worker-one','one')]
    with pytest.raises(BackendObservationError):supervisor.observe('different-worker',handle)


def test_cancel_observes_original_process_exit_before_terminal(worker):
    supervisor,calls,_=worker
    request=ExecutionRequest('sleep',(sys.executable,'-c','import time;time.sleep(10)'),{},15)
    handle=supervisor.begin('worker-one',request)
    immediate=supervisor.cancel('worker-one',handle)
    assert immediate.state in {'running','cancelled'}
    observed=terminal(supervisor,'worker-one',handle)
    assert observed.state=='cancelled' and observed.result is None
    assert supervisor.cancel('worker-one',handle)==observed and len(calls)==1


def test_timeout_returns_actual_exit_and_output_overflow_is_not_accepted(worker):
    supervisor,_,_=worker
    request=ExecutionRequest('timeout',(sys.executable,'-c','import time;time.sleep(5)'),{},1)
    handle=supervisor.begin('worker-one',request)
    observed=terminal(supervisor,'worker-one',handle)
    assert observed.state=='completed' and observed.result.timed_out and not observed.result.ok
    huge=ExecutionRequest('huge',(sys.executable,'-c',"print('a'*10000)"),{},5)
    exceeded=terminal(supervisor,'worker-one',supervisor.begin('worker-one',huge))
    assert exceeded.state=='failed' and exceeded.result is None


def test_admitted_command_is_pending_until_its_process_is_registered(tmp_path):
    import threading
    released,launched=threading.Event(),threading.Event()
    def launch(resource,request):
        launched.set();assert released.wait(5)
        return subprocess.Popen(list(request.argv),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,start_new_session=True)
    supervisor=WorkerExecutionSupervisor(DurableExecutionAdmission(tmp_path,authority_sha256='a'*64),launcher=launch)
    request=ExecutionRequest('slow-start',(sys.executable,'-c','pass'),{},5)
    began=[]
    thread=threading.Thread(target=lambda:began.append(supervisor.begin('worker-one',request)))
    try:
        thread.start();assert launched.wait(5)
        handle=supervisor.lookup('worker-one','slow-start')
        assert supervisor.observe('worker-one',handle).state=='pending'
        with pytest.raises(BackendObservationError):supervisor.observe('different-worker',handle)
        released.set();thread.join(5)
        assert began==[handle] and terminal(supervisor,'worker-one',handle).state=='completed'
    finally:
        released.set();thread.join(5);supervisor.close()


def test_lost_supervisor_does_not_restart_admitted_work(worker):
    supervisor,calls,root=worker
    request=ExecutionRequest('one',(sys.executable,'-c','pass'),{},5)
    handle=supervisor.begin('worker-one',request);terminal(supervisor,'worker-one',handle)
    fresh=WorkerExecutionSupervisor(DurableExecutionAdmission(root,authority_sha256='a'*64),
        launcher=lambda *a:pytest.fail('cannot dispatch admitted work'))
    try:
        assert fresh.begin('worker-one',request)==handle
        with pytest.raises(BackendObservationError,match='unavailable'):fresh.observe('worker-one',handle)
        assert len(calls)==1
    finally:fresh.close()


def test_inherited_open_streams_are_unresolved_not_invented_completed(worker):
    supervisor,_,root=worker
    release=root/'release-descendant'
    script=("import os,time\nfrom pathlib import Path\nif os.fork()==0:\n"
        " deadline=time.monotonic()+10\n"
        f" while not Path({str(release)!r}).exists() and time.monotonic()<deadline: time.sleep(.01)\n"
        " os._exit(0)\nos._exit(0)")
    request=ExecutionRequest('fork',(sys.executable,'-c',script),{},5)
    handle=supervisor.begin('worker-one',request)
    deadline=time.monotonic()+5
    try:
        while time.monotonic()<deadline:
            try:supervisor.observe('worker-one',handle)
            except BackendObservationError as error:
                assert 'streams remain unresolved' in str(error)
                return
            time.sleep(.01)
        pytest.fail('inherited stream ownership was not retained as unresolved')
    finally:release.touch()
