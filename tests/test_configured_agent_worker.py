"""Transport wiring evidence, not a real-model autonomy claim."""
import json
from pathlib import Path

import pytest

from fakes import TEST_RUNNER_IMAGE
from multivac_rsi.agent_cpu import agent_cpu_lease_spec, agent_cpu_argv
from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.agent_process import AgentProcessSpec
from multivac_rsi.agent_worker import run_configured_worker
from multivac_rsi.compute.lease import ExecResult, Role


def test_worker_resource_and_interpreter_selection():
    spec=agent_cpu_lease_spec(timeout_s=7200,image=TEST_RUNNER_IMAGE,cpu=8,mem_gb=128,disk_gb=40)
    assert (spec.role,spec.gpu,spec.cpu,spec.mem_gb,spec.disk_gb)==(Role.WORKER,0,8,128,40)
    argv=agent_cpu_argv(harness='dsh', prompt='task',python='python',session_id='configured')
    assert argv[0]=='python'
    assert argv[-2:]==['--session-id','configured']


@pytest.mark.parametrize('code,timed_out,stop,ok',[(0,False,'agent',True),(1,False,'turn_error',False),(0,True,'process_timeout',False)])
def test_worker_uses_selected_driver_once_and_redacts_evidence(gpu_host,tmp_path,monkeypatch,code,timed_out,stop,ok):
    from dataclasses import replace
    from multivac_rsi.compute.backend import NetworkMode
    roles=dict(gpu_host.gateway.task.roles)
    roles[Role.AGENT]=replace(roles[Role.AGENT],network=NetworkMode.OPEN)
    gpu_host.gateway.task=replace(gpu_host.gateway.task,roles=roles)
    monkeypatch.setenv('SELECTED_KEY','selected-test-key')
    monkeypatch.setenv('DSH_API_KEY','unrelated-ambient-key')
    spec=AgentProcessSpec(harness='dsh',python='python',timeout_s=7200,session_id='run-agent',
        driver=AgentDriverSpec(kind='local_serve',base_url='http://model.internal:8000/v1',model='controller',api_key_env='SELECTED_KEY',timeout_s=7200))
    worker={'image':'registry.example/agent@sha256:'+'a'*64,'workdir':'/workspace',
            'gate':{'listen':'tcp://0.0.0.0:0','advertise_host':'192.0.2.1'},
            'resources':{'cpu':8,'mem_gb':128,'disk_gb':40}}
    launches=[]
    def launch(compute,**kwargs):
        launches.append(kwargs)
        env=kwargs['env']
        assert env['OPENAI_API_KEY']=='selected-test-key'
        assert 'DSH_API_KEY' not in env
        assert env['RSI_AGENT_MODEL']=='controller'
        assert env['RSI_AGENT_TOOL_GATE_TRANSPORT']=='unix_relay'
        assert json.loads(env['RSI_AGENT_RUNTIME_CONFIG'])['agent_driver']['kind']=='local_serve'
        assert kwargs['cpu']==8 and kwargs['mem_gb']==128
        assert kwargs['timeout_s']==7200 and kwargs['python']=='python'
        assert kwargs['lease_role'] is Role.AGENT
        assert not kwargs['gate_endpoint'].endswith(':0')
        assert kwargs['session_id']=='run-agent'
        return ExecResult(code,json.dumps({'ok':code==0,'stop':stop})+'\nselected-test-key '+kwargs['gate_token'],
                          'selected-test-key '+kwargs['gate_token'],1,timed_out=timed_out)
    monkeypatch.setattr('multivac_rsi.agent_worker.run_agent_cpu_worker',launch)
    try:
        report=run_configured_worker(gpu_host,spec,worker,stage_dir=tmp_path)
        assert report['ok']==ok and report['stop']==stop
        assert len(launches)==1
        for path in (gpu_host.run_dir/'agent_process').iterdir():
            body=path.read_text()
            assert 'selected-test-key' not in body
            assert launches[0]['gate_token'] not in body
        assert launches[0]['gate_token'] not in (gpu_host.run_dir/'monitor_trajectory.jsonl').read_text()
    finally:
        gpu_host.close()


def test_missing_selected_credential_fails_before_worker_or_gate(gpu_host,tmp_path,monkeypatch):
    from dataclasses import replace
    from multivac_rsi.compute.backend import NetworkMode
    roles=dict(gpu_host.gateway.task.roles)
    roles[Role.AGENT]=replace(roles[Role.AGENT],network=NetworkMode.OPEN)
    gpu_host.gateway.task=replace(gpu_host.gateway.task,roles=roles)
    monkeypatch.delenv('MISSING_DRIVER_KEY',raising=False)
    spec=AgentProcessSpec(harness='dsh',driver=AgentDriverSpec(base_url='http://driver/v1',model='driver',api_key_env='MISSING_DRIVER_KEY'))
    with pytest.raises(ValueError,match='credential'):
        run_configured_worker(gpu_host,spec,{},stage_dir=tmp_path)
    assert gpu_host._agent_gate is None
    assert not gpu_host.backend.provisioned


def test_configured_driver_cannot_inherit_offline_research_worker(gpu_host,tmp_path):
    from dataclasses import replace
    from multivac_rsi.compute.backend import NetworkMode
    # Other research roles keep their original policies; only the selected
    # runtime role is checked. This is an early refusal, never a network fallback.
    roles = dict(gpu_host.gateway.task.roles)
    roles[Role.WORKER] = replace(roles[Role.WORKER],network=NetworkMode.NONE)
    gpu_host.gateway.task = replace(gpu_host.gateway.task,roles=roles)
    spec = AgentProcessSpec(harness='dsh', driver=AgentDriverSpec(kind='local_serve',base_url='http://driver/v1',model='controller'))
    with pytest.raises(ValueError,match='connected runtime'):
        run_configured_worker(gpu_host,spec,{'role':'worker'},stage_dir=tmp_path)
    assert gpu_host._agent_gate is None
    assert not gpu_host.backend.provisioned


def test_runtime_agent_role_retains_sealed_compute_ownership():
    selected=agent_cpu_lease_spec(timeout_s=7200,image=TEST_RUNNER_IMAGE,lease_role=Role.AGENT)
    assert selected.role is Role.AGENT and selected.gpu==0
    with pytest.raises(ValueError,match='runtime lease role'):
        agent_cpu_lease_spec(timeout_s=7200,lease_role=Role.INFER)


def test_explicit_tcp_only_gate_authentication_and_cleanup(gpu_host,monkeypatch):
    from multivac_rsi.agent_gate import call_gate
    monkeypatch.setenv('RSI_AGENT_GATE_TOKEN','ambient-unused-token')
    gpu_host.start_agent_gate(listen_tcp='tcp://127.0.0.1:0',token='explicit-token',unix_socket=False)
    gate=gpu_host._agent_gate
    endpoint=gate.tcp_endpoint
    assert call_gate(endpoint,{'op':'ping'},token='explicit-token')['ok']
    assert not call_gate(endpoint,{'op':'ping'},token='ambient-unused-token')['ok']
    assert gate._listen is None
    gpu_host.close()
    assert gate._tcp_listen is None


def test_worker_failure_dump_redacts_before_persistence(tmp_path):
    from multivac_rsi.agent_cpu import _dump_exec_evidence
    result=ExecResult(1,'selected-key gate-token','gate-token selected-key',1)
    _dump_exec_evidence(tmp_path,result,redact_values=('selected-key','gate-token'))
    assert (tmp_path/'exec_stdout.txt').read_text()=='[REDACTED] [REDACTED]'
    assert (tmp_path/'exec_stderr.txt').read_text()=='[REDACTED] [REDACTED]'


def test_live_evidence_failure_releases_worker_and_redacts_dump(gpu_host,tmp_path,monkeypatch):
    from multivac_rsi.agent_cpu import run_agent_cpu_worker
    from multivac_rsi.compute.backend import BackendState
    compute=gpu_host.host_compute()
    monkeypatch.setattr(compute,'exec',lambda *args,**kwargs:ExecResult(0,'custom-key gate-token','custom-key',1))
    def fail(*args,**kwargs): raise RuntimeError('missing live evidence')
    monkeypatch.setattr('multivac_rsi.agent_cpu._pull_worker_live_env',fail)
    with pytest.raises(RuntimeError,match='missing live evidence'):
        run_agent_cpu_worker(compute,harness='dsh', prompt='task',image=TEST_RUNNER_IMAGE,evidence_dir=tmp_path,
                             env={'MY_CREDENTIAL':'custom-key','RSI_AGENT_API_KEY_ENV':'MY_CREDENTIAL',
                                  'RSI_AGENT_GATE_TOKEN':'gate-token'})
    assert 'custom-key' not in (tmp_path/'exec_stdout.txt').read_text()
    assert 'gate-token' not in (tmp_path/'exec_stdout.txt').read_text()
    assert all(unit.state is BackendState.GONE for unit in gpu_host.backend.units.values())


def test_relay_requires_worker_unix_socket_capability(monkeypatch):
    import socket
    from multivac_rsi.gate_relay import WorkerGateRelay
    monkeypatch.delattr(socket,'AF_UNIX',raising=False)
    with pytest.raises(RuntimeError,match='Unix socket support'):
        WorkerGateRelay('tcp://127.0.0.1:1','test-only-placeholder')


def test_runner_classifies_missing_relay_identity_before_harness(tmp_path,monkeypatch,capsys):
    from multivac_rsi.runner.main import main
    monkeypatch.setenv('RSI_AGENT_GATE','tcp://127.0.0.1:1')
    monkeypatch.delenv('RSI_AGENT_GATE_TOKEN',raising=False)
    monkeypatch.setenv('RSI_AGENT_TOOL_GATE_TRANSPORT','unix_relay')
    def unexpected(*args):raise AssertionError('Harness must not start without Gate transport')
    monkeypatch.setattr('multivac_rsi.runner.main.load_harness',unexpected)
    assert main(['--harness','dsh','--workdir',str(tmp_path),'--prompt','unused'])==2
    report=json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report['ok'] is False and report['stop']=='gate_transport_error'
    assert report['error_kind']=='infrastructure'


def _required_trace_worker(gpu_host, monkeypatch):
    """The setup both snapshot cases share: a required trace and an open role."""
    from dataclasses import replace
    from multivac_rsi.compute.backend import NetworkMode
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec
    roles = dict(gpu_host.gateway.task.roles)
    roles[Role.AGENT] = replace(roles[Role.AGENT], network=NetworkMode.OPEN)
    gpu_host.gateway.task = replace(gpu_host.gateway.task, roles=roles)
    monkeypatch.setenv('SELECTED_KEY', 'selected-test-key')
    spec = AgentProcessSpec(harness='dsh', python='python', timeout_s=60, session_id='run-agent',
        evidence=AgentEvidenceSpec(native_trace='required'),
        driver=AgentDriverSpec(kind='local_serve', base_url='http://model.internal:8000/v1',
            model='controller', api_key_env='SELECTED_KEY', timeout_s=60))
    worker = {'image': 'registry.example/agent@sha256:' + 'a' * 64, 'workdir': '/workspace',
              'gate': {'listen': 'tcp://0.0.0.0:0', 'advertise_host': '192.0.2.1'},
              'resources': {'cpu': 1, 'mem_gb': 2, 'disk_gb': 4}}
    return spec, worker


def _launch_with_lost_trace(*, snapshot):
    """A worker whose session reported fine but whose end-of-session trace was lost."""
    def launch(compute, **kwargs):
        native = Path(kwargs['evidence_dir']) / 'native_trace'
        native.mkdir(parents=True, exist_ok=True)
        (native / 'retention_receipt.json').write_text(json.dumps(
            {'ok': False, 'retained': False, 'mode': 'required', 'engine': 'dsh',
             'reason': 'native trace retrieval or verification failed'}))
        if snapshot:
            # What pull_native_trace_snapshot leaves behind mid-session.
            (native / 'session_evidence_snapshot.tar.gz').write_bytes(b'archive')
            (native / 'snapshot.json').write_text(json.dumps(
                {'schema_version': 'multivac_rsi.native_trace_snapshot.v1', 'engine': 'dsh',
                 'session_id': kwargs['session_id'], 'archive_sha256': 'f' * 64,
                 'pulled_at': 1700.5, 'archive': 'session_evidence_snapshot.tar.gz',
                 'is_prefix_of_session': True}))
        return ExecResult(0, json.dumps({'ok': True, 'stop': 'agent'}) + '\n', '', 1.0)
    return launch


def test_an_accepted_snapshot_keeps_a_required_session_from_failing(gpu_host, tmp_path, monkeypatch):
    """Both layers have to agree, or accepting one changes nothing.

    agent_cpu declines to fail the session when a mid-session snapshot was
    pulled; this layer re-reads retention_receipt.json and used to fail a
    "required" session on retained: false alone, which would have undone that
    decision one call later.
    """
    spec, worker = _required_trace_worker(gpu_host, monkeypatch)
    monkeypatch.setattr('multivac_rsi.agent_worker.run_agent_cpu_worker',
                        _launch_with_lost_trace(snapshot=True))
    try:
        report = run_configured_worker(gpu_host, spec, worker, stage_dir=tmp_path)
        assert report['ok'] is True and report['stop'] == 'agent'
        # And it says the trace stops short of the end, where a person reads it.
        snapshot = report['native_evidence']['snapshot']
        assert snapshot['is_prefix_of_session'] is True
        assert report['native_evidence']['retained'] is False
        recorded = json.loads((gpu_host.run_dir / 'agent_process/report.json').read_text())
        assert recorded['native_evidence']['snapshot']['archive_sha256'] == 'f' * 64
        rows = [json.loads(line) for line
                in (gpu_host.run_dir / 'monitor_trajectory.jsonl').read_text().splitlines()]
        retained = [r for r in rows if r.get('event') == 'native_trace_retained']
        assert retained and retained[-1]['from_snapshot'] is True
        assert retained[-1]['snapshot_is_prefix_of_session'] is True
        assert retained[-1]['ok'] is True
    finally:
        gpu_host.close()


def test_without_a_snapshot_a_required_session_still_fails(gpu_host, tmp_path, monkeypatch):
    """The acceptance is not a way out of the requirement."""
    spec, worker = _required_trace_worker(gpu_host, monkeypatch)
    monkeypatch.setattr('multivac_rsi.agent_worker.run_agent_cpu_worker',
                        _launch_with_lost_trace(snapshot=False))
    try:
        report = run_configured_worker(gpu_host, spec, worker, stage_dir=tmp_path)
        assert report['ok'] is False and report['stop'] == 'evidence_capture_error'
        assert report['agent_stop'] == 'agent'
        assert 'snapshot' not in report['native_evidence']
        rows = [json.loads(line) for line
                in (gpu_host.run_dir / 'monitor_trajectory.jsonl').read_text().splitlines()]
        retained = [r for r in rows if r.get('event') == 'native_trace_retained']
        assert retained and retained[-1]['from_snapshot'] is False and retained[-1]['ok'] is False
    finally:
        gpu_host.close()


def test_the_recorded_report_keeps_the_stop_under_an_evidence_failure(gpu_host,tmp_path,monkeypatch):
    """What epfl6-single-20261104j's agent_process/report.json should have said.

    Two layers wrap the same report -- the Host's stdout marker and this
    worker's receipt check -- and both used to overwrite stop and agent_stop
    with "evidence_capture_error". The second wrap must keep an agent_stop the
    first one already established, or the real stop is lost again one line later.
    """
    from multivac_rsi.agent_cpu import _evidence_marker
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec
    from dataclasses import replace
    from multivac_rsi.compute.backend import NetworkMode
    roles=dict(gpu_host.gateway.task.roles)
    roles[Role.AGENT]=replace(roles[Role.AGENT],network=NetworkMode.OPEN)
    gpu_host.gateway.task=replace(gpu_host.gateway.task,roles=roles)
    monkeypatch.setenv('SELECTED_KEY','selected-test-key')
    spec=AgentProcessSpec(harness='dsh',python='python',timeout_s=60,session_id='run-agent',
        evidence=AgentEvidenceSpec(native_trace='required'),
        driver=AgentDriverSpec(kind='local_serve',base_url='http://model.internal:8000/v1',
            model='controller',api_key_env='SELECTED_KEY',timeout_s=60))
    worker={'image':'registry.example/agent@sha256:'+'a'*64,'workdir':'/workspace',
            'gate':{'listen':'tcp://0.0.0.0:0','advertise_host':'192.0.2.1'},
            'resources':{'cpu':1,'mem_gb':2,'disk_gb':4}}
    def launch(compute,**kwargs):
        # A worker that died before reporting: a traceback on stderr, no report
        # line on stdout, and the Host's evidence marker appended to it.
        died=ExecResult(1,"ValueError: unknown harness 'dsh'\n",'',1.0)
        marker=_evidence_marker(died,stop='evidence_capture_error',harness='dsh',
            error='required native trace was not retained',session_id=kwargs['session_id'])
        return ExecResult(1,died.stdout+marker+'\n','',1.0)
    monkeypatch.setattr('multivac_rsi.agent_worker.run_agent_cpu_worker',launch)
    try:
        report=run_configured_worker(gpu_host,spec,worker,stage_dir=tmp_path)
        assert report['ok'] is False and report['stop']=='evidence_capture_error'
        assert report['agent_stop']=='missing_session_report'
        recorded=json.loads((gpu_host.run_dir/'agent_process/report.json').read_text())
        assert recorded['agent_stop']=='missing_session_report'
        assert recorded['native_evidence']['retained'] is not True
    finally:
        gpu_host.close()


def test_codex_on_a_compute_worker_runs_without_the_bwrap_sandbox_unless_told():
    """v02bfix-b3-20261112a: workspace-write failed every command with
    "bwrap: setting up uid map: Operation not permitted" inside the worker lease."""
    from multivac_rsi.agent_worker import compute_worker_engine_env
    assert compute_worker_engine_env("codex", {"A": "1"}) == {"RSI_CODEX_SANDBOX": "danger-full-access", "A": "1"}
    assert compute_worker_engine_env("codex", {"RSI_CODEX_SANDBOX": "workspace-write"})["RSI_CODEX_SANDBOX"] == "workspace-write"
    assert compute_worker_engine_env("dsh", {"A": "1"}) == {"A": "1"}


def test_compute_worker_defaults_are_the_engines_declaration_not_a_core_table():
    """The core reads the default off the engine class; an unknown engine adds nothing."""
    from multivac_rsi.harness_engine import compute_worker_env
    from multivac_rsi.runner.engines import CodexHarness
    assert compute_worker_env("codex") == dict(CodexHarness.compute_worker_env)
    assert compute_worker_env("no-such-engine") == {}
    import multivac_rsi.agent_worker as agent_worker
    assert not hasattr(agent_worker, "COMPUTE_WORKER_ENGINE_DEFAULTS")


def test_a_session_that_found_no_engine_says_which_image_it_ran_on(gpu_host,tmp_path,monkeypatch):
    """Which engine died is in the session's stop; what it ran on is the host's to say.

    A runner in a container is not told its own image, so its refusal names the
    engine and the binaries it searched for and stops there. The thing somebody
    would rebuild is the image, and this is what leased it -- so the image goes
    on agent_session_start, one event before the end, under the same session_id.
    Without it, epfl6-layered-20261102b's reader had the engine from the agent
    process stdout and had to find the image in the run configuration four
    files away.
    """
    from dataclasses import replace
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.compute.backend import NetworkMode
    roles=dict(gpu_host.gateway.task.roles)
    roles[Role.AGENT]=replace(roles[Role.AGENT],network=NetworkMode.OPEN)
    gpu_host.gateway.task=replace(gpu_host.gateway.task,roles=roles)
    monkeypatch.setenv('SELECTED_KEY','selected-test-key')
    spec=AgentProcessSpec(harness='claude-code',python='python',timeout_s=60,session_id='run-agent',
        driver=AgentDriverSpec(kind='local_serve',base_url='http://model.internal:8000/v1',
            model='controller',api_key_env='SELECTED_KEY',timeout_s=60))
    image='registry.example/task@sha256:'+'b'*64
    worker={'image':image,'workdir':'/workspace',
            'gate':{'listen':'tcp://0.0.0.0:0','advertise_host':'192.0.2.1'},
            'resources':{'cpu':1,'mem_gb':2,'disk_gb':4}}
    refusal=('claude-code engine is not installed: searched for claude on PATH, '
             '$RSI_CLAUDE_CODE_HOME and /opt/harness')
    def launch(compute,**kwargs):
        return ExecResult(1,json.dumps({'ok':False,'stop':'harness_not_installed','turns':1,
                                        'error':refusal})+chr(10),'',1.0)
    monkeypatch.setattr('multivac_rsi.agent_worker.run_agent_cpu_worker',launch)
    try:
        report=run_configured_worker(gpu_host,spec,worker,stage_dir=tmp_path)
        assert report['ok'] is False and report['stop']=='harness_not_installed'
        assert report['error']==refusal
        rows=[json.loads(line) for line in
              (gpu_host.run_dir/'monitor_trajectory.jsonl').read_text().splitlines() if line.strip()]
        starts=[row for row in rows if row.get('event')=='agent_session_start']
        ends=[row for row in rows if row.get('event')=='agent_session_end']
        assert starts and starts[0]['image']==image
        assert ends and ends[-1]['session_id']==starts[0]['session_id']
    finally:
        gpu_host.close()
