import hashlib
from pathlib import Path
import tarfile

import pytest


def isolated_scoring_record(runner,compute):
    """Command/layout fixture only; scoring evidence has separate contract tests."""
    from types import SimpleNamespace
    record=SimpleNamespace(record_collection=lambda *a,**kw:None,finish=lambda *a,**kw:None)
    capture=SimpleNamespace(compute=compute,note=lambda *a:None)
    runner._formal_operation=lambda source,checkpoint,token:(record,capture,{
        'source':source,'checkpoint':checkpoint,'model':getattr(runner,'asset_dir',Path('/fixture'))/'policy_start',
        'formal':getattr(runner,'final_file',Path('/fixture/formal'))})
    runner.host.trajectory_journal=lambda:SimpleNamespace(append=lambda *a,**kw:None)

from multivac_rsi_evals_ai4ai.ai4ai_dpo_runtime import build_dpo_runtime, resolve_layout
from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner, _SOURCE_FILES
from multivac_rsi.candidate import ArtifactRef
from rjob_site import rjob_site
from multivac_rsi.service_execution import ServiceExecutionPolicy
from multivac_rsi.task_package import load_task_package
from test_ai4ai_configured_setup import setup
from test_ai4ai_dpo_evaluation import PACKAGE


def test_adapted_agent_source_is_the_exact_patch_and_replay_baseline(tmp_path):
    task = setup(tmp_path)
    shell = tmp_path / 'upstream/tasks/dpo_preference_alignment/solution/run.sh'
    shell.write_text('OUTPUT_DIR=${OUTPUT_DIR:-/out}\ncase "$X" in /assets/*) ;; esac\npython3 /workspace/train.py\npython3 /opt/harness/save_checkpoint.py\n')
    package = task.prepare_package(load_task_package(PACKAGE))
    from types import SimpleNamespace
    host = SimpleNamespace(run_dir=tmp_path / 'host')
    stage = task.prepare_agent(host, package)
    plugin = task.plugin
    runner = object.__new__(Ai4aiDpoLeaseRunner)
    runner.execution=ServiceExecutionPolicy(ready_timeout_s=172800)
    runner.forbidden_agent_root=tmp_path/'agent-boundary'
    runner.runtime, runner.upstream = plugin.runtime, plugin.frozen_upstream
    archive_dir = tmp_path / 'archive'
    archive_dir.mkdir()
    archive = runner._source_archive(archive_dir)
    with tarfile.open(archive) as packed:
        for name in ('run.sh', 'train.py', 'runtime_guard.py'):
            assert packed.extractfile('workspace/' + name).read() == (stage / 'source' / name).read_bytes()
    text = (stage / 'source/run.sh').read_text()
    assert '/job/assets/*' in text and 'OUTPUT_DIR=${OUTPUT_DIR:-/job/out}' in text
    assert '/job/workspace/train.py' in text and plugin.runtime.harness + '/save_checkpoint.py' in text
    assert plugin.source_manifest == plugin.runtime.protocol()['adapted_source_files']
    assert plugin.protocol['original_source_files'] != plugin.protocol['source_files']
    assert plugin.protocol['protected_runtime']['bundle_sha256'] == plugin.runtime.bundle.sha256
    import difflib
    original = (stage / 'source/train.py').read_text()
    changed = original + '# candidate-only change\n'
    candidate = tmp_path / 'candidate.patch'
    candidate.write_text('diff --git a/train.py b/train.py\n' + ''.join(difflib.unified_diff(
        original.splitlines(keepends=True), changed.splitlines(keepends=True), fromfile='a/train.py', tofile='b/train.py')))
    runner._preflight_patch(candidate, archive)


def test_runtime_and_source_digest_change_with_configuration(tmp_path):
    setup(tmp_path)
    upstream = tmp_path / 'upstream'
    first = build_dpo_runtime(upstream, _SOURCE_FILES, 'a' * 64, policy_start='fixture/model')
    assert build_dpo_runtime(upstream, _SOURCE_FILES, 'a' * 64, policy_start='fixture/model').bundle.sha256 == first.bundle.sha256
    changed_model = build_dpo_runtime(upstream, _SOURCE_FILES, 'b' * 64, policy_start='fixture/model')
    assert changed_model.bundle.sha256 != first.bundle.sha256
    shell = upstream / 'tasks/dpo_preference_alignment/solution/run.sh'
    shell.write_text('echo /workspace /assets /out\n')
    alternate = build_dpo_runtime(upstream, _SOURCE_FILES, 'a' * 64, policy_start='fixture/model',
        layout={'workspace': '/job/research', 'assets': '/job/inputs', 'output': '/job/results'})
    assert b'/job/research /job/inputs /job/results' in alternate.source_bytes['tasks/dpo_preference_alignment/solution/run.sh']


def test_frozen_upstream_loadability_validator_is_in_protected_bundle(tmp_path):
    import io
    setup(tmp_path)
    upstream = tmp_path / 'upstream'
    name = 'orchestrator/container_harness/validate_checkpoint.py'
    source = upstream / name
    source.write_bytes(b'# pinned loader implementation\n')
    first = build_dpo_runtime(upstream, _SOURCE_FILES, 'a' * 64, policy_start='fixture/model')
    with tarfile.open(fileobj=io.BytesIO(first.bundle.payload)) as archive:
        blob = archive.extractfile('src/multivac_rsi/task_protocol/validate_checkpoint.py').read()
    assert blob == source.read_bytes() == first.source_bytes[name]
    source.write_bytes(b'# different loader implementation\n')
    changed = build_dpo_runtime(upstream, _SOURCE_FILES, 'a' * 64, policy_start='fixture/model')
    assert changed.bundle.sha256 != first.bundle.sha256
    assert changed.protocol()['adapted_source_files'][name] != first.protocol()['adapted_source_files'][name]


@pytest.mark.parametrize('layout', [{}, {'workspace': '/job/w', 'assets': '/job/a', 'output': '/out'},
    {'workspace': '/job/w', 'assets': '/job/w/assets', 'output': '/job/out'},
    {'workspace': '/job/w;cmd', 'assets': '/job/a', 'output': '/job/out'}])
def test_bad_runtime_layout_rejected(layout):
    with pytest.raises(ValueError, match='runtime_layout'):
        resolve_layout(layout)


def test_configured_replay_requires_offline_and_protected_capabilities_before_staging(tmp_path):
    task = setup(tmp_path)
    task.plugin.formal_compute['options'] = rjob_site()
    with pytest.raises(ValueError, match='protected runtime installation and offline'):
        task.prepare_package(load_task_package(PACKAGE))
    assert not (tmp_path / 'host').exists()


@pytest.mark.parametrize('phase', ['proxy', 'formal'])
def test_fixed_scoring_binds_output_guard_to_configured_layout(tmp_path, monkeypatch, phase):
    import json
    from types import SimpleNamespace
    scripts = []
    class Compute:
        def host_mount_path(self,*args):
            mount=tmp_path/'sealed-worker';mount.mkdir(exist_ok=True);return mount
        def put(self, *args): pass
        def get(self, *args): return ArtifactRef('fixture-artifact','a'*64,1,'archive.tar.gz')
        def release(self, *args): pass
        def exec(self, lease, argv, timeout_s,env=None):
            command = argv[-1]
            scripts.append(command)
            if 'train_summary.json' in command:
                payload = {'offline': True, 'steps_completed': 1}
            else:
                payload = {'score': .5}
            return SimpleNamespace(ok=True, stdout='RSI_DPO_RECEIPT_BEGIN\n' + json.dumps(payload))
    compute = Compute()
    runner = object.__new__(Ai4aiDpoLeaseRunner)
    runner.execution=ServiceExecutionPolicy(ready_timeout_s=172800)
    runner.forbidden_agent_root=tmp_path/'agent-boundary'
    runner.host = SimpleNamespace(run_dir=tmp_path, host_compute=lambda: compute)
    runner.runtime = SimpleNamespace(harness='/opt/fixed-grader',layout={'workspace':'/job/research','assets':'/job/inputs','output':'/job/results'})
    runner.proxy_train_timeout_s = runner.train_timeout_s = runner.score_timeout_s = 60
    runner.final_file = tmp_path / 'private.jsonl'
    runner.asset_dir = tmp_path/'public-assets'
    layout = ('/job/research', '/job/inputs', '/job/results', '/opt/fixed-grader', '', '-c')
    isolated_scoring_record(runner,compute)
    monkeypatch.setattr(runner, '_lease', lambda *args: 'fixed-lease')
    monkeypatch.setattr(runner, '_execution_layout', lambda *args: layout)
    monkeypatch.setattr(runner, '_prepare_training', lambda *args: layout)
    if phase == 'proxy':
        runner._proxy_score(compute,'fixed-lease','fixture')
        command = next(text for text in scripts if '/fast_eval.py ' in text)
    else:
        runner._formal_score(tmp_path / 'source.tar.gz', ArtifactRef('checkpoint','a'*64,1,'checkpoint.tar.gz'), 'fixture')
        command = next(text for text in scripts if '/score_checkpoints.py ' in text)
    # Grader CLI paths alone do not override runtime_guard's legacy /out root.
    # Both phases must carry the declared layout to every grader subprocess.
    assert 'OUTPUT_DIR=/job/results' in command
    assert 'AI4AI_LOCK_ROOT=/job/results' in command
    assert '/out/.ai4ai-operation.lock' not in command


def test_guard_preflight_failure_is_infrastructure_before_training(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from multivac_rsi.compute.backend import BackendError
    from multivac_rsi.compute.lease import ExecResult
    calls = []
    class Compute:
        def host_mount_path(self,*args):
            mount=tmp_path/'sealed-worker';mount.mkdir(exist_ok=True);return mount
        def put(self, *args): pass
        def exec(self, lease, argv, timeout_s,env=None):
            calls.append(argv[-1])
            if 'platform_score_preflight' in argv[-1]:
                return ExecResult(1, '', 'PRIVATE_GUARD_PATH permission denied', 0)
            return SimpleNamespace(ok=True)
        def release(self, *args): pass
    runner = object.__new__(Ai4aiDpoLeaseRunner)
    runner.execution=ServiceExecutionPolicy(ready_timeout_s=172800)
    runner.forbidden_agent_root=tmp_path/'agent-boundary'
    runner.runtime = SimpleNamespace(harness='/opt/fixed-grader')
    runner.host = SimpleNamespace(run_dir=tmp_path, host_compute=lambda: Compute())
    runner.proxy_file = tmp_path / 'proxy.jsonl'
    runner.asset_dir = tmp_path/'public-assets'
    monkeypatch.setattr(runner, '_execution_layout', lambda *args:
        ('/job/workspace','/job/assets','/job/out','/opt/fixed-grader','','-c'))
    with pytest.raises(BackendError, match='score setup phase failed'):
        runner._prepare_training(Compute(), 'fixed-lease', tmp_path/'source.tar.gz', None, 'proxy', 'guard')
    assert len(calls) == 2
    assert all('/run.sh > ' not in command for command in calls)
    assert 'AI4AI_LOCK_ROOT=/job/out' in calls[-1]


@pytest.mark.parametrize('phase',['proxy','formal'])
def test_assets_transferred_through_compute_without_guessed_shared_mount(tmp_path,monkeypatch,phase):
    import json
    from types import SimpleNamespace
    transfers=[];commands=[]
    class Compute:
        def host_mount_path(self,*args):
            mount=tmp_path/'sealed-worker';mount.mkdir(exist_ok=True);return mount
        def put(self,lease,source,destination):transfers.append((source,destination))
        def get(self,*args):return ArtifactRef('fixture-artifact','a'*64,1,'archive.tar.gz')
        def release(self,*args):pass
        def exec(self,lease,argv,timeout_s,env=None):
            commands.append(argv[-1])
            return SimpleNamespace(ok=True,stdout='RSI_DPO_RECEIPT_BEGIN\n'+json.dumps({'score':.5}))
    compute=Compute()
    runner=object.__new__(Ai4aiDpoLeaseRunner)
    runner.execution=ServiceExecutionPolicy(ready_timeout_s=172800)
    runner.forbidden_agent_root=tmp_path/'agent-boundary'
    runner.runtime=SimpleNamespace(harness='/opt/pinned-grader')
    runner.host=SimpleNamespace(run_dir=tmp_path,host_compute=lambda:compute)
    runner.asset_dir=tmp_path/'private-stage/assets'
    runner.proxy_file=tmp_path/'public-proxy.jsonl'
    runner.final_file=tmp_path/'private-formal.jsonl'
    runner.score_timeout_s=60
    layout=('/job/research','/job/inputs','/job/results','/opt/pinned-grader','','-c')
    monkeypatch.setattr(runner,'_execution_layout',lambda *args:layout)
    monkeypatch.setattr(runner,'_verify_score_lock',lambda *args:None)
    isolated_scoring_record(runner,compute)
    monkeypatch.setattr(runner,'_lease',lambda *args:'evaluator-lease')
    if phase=='proxy':
        runner._prepare_training(compute,'evaluator-lease',tmp_path/'source.tar.gz',None,phase,'fixture')
        assert (runner.asset_dir/'ultrafeedback','/job/inputs/data/ultrafeedback') in transfers
        assert (runner.proxy_file,'/job/proxy.jsonl') in transfers
        assert all(source!=runner.final_file for source,_destination in transfers)
    else:
        runner._formal_score(tmp_path/'source.tar.gz',ArtifactRef('checkpoint','a'*64,1,'checkpoint.tar.gz'),'fixture')
        assert (runner.final_file,'/job/ifeval_input_data.jsonl') in transfers
        assert all(source!=runner.asset_dir/'ultrafeedback' for source,_destination in transfers)
    assert (runner.asset_dir/'policy_start','/job/inputs/models/policy_start') in transfers
    assert not any('/workspace/mount_space/assets' in command for command in commands)


@pytest.mark.parametrize('alias',['equal','descendant','ancestor'])
@pytest.mark.parametrize('phase',['proxy','formal'])
def test_evaluator_alias_is_rejected_before_input_transfer(tmp_path,alias,phase):
    from types import SimpleNamespace
    from multivac_rsi.compute.backend import BackendError
    agent=tmp_path/'agent';agent.mkdir()
    mount=agent if alias=='equal' else agent/'child' if alias=='descendant' else tmp_path
    mount.mkdir(exist_ok=True)
    released=[]
    class Compute:
        def host_mount_path(self,lease):return mount
        def put(self,*args):pytest.fail('aliased evaluator received an input')
        def release(self,*args):released.append(True)
    compute=Compute()
    runner=object.__new__(Ai4aiDpoLeaseRunner)
    runner.execution=ServiceExecutionPolicy(ready_timeout_s=172800)
    runner.forbidden_agent_root=tmp_path/'agent-boundary'
    runner.host=SimpleNamespace(host_compute=lambda:compute)
    runner.forbidden_agent_root=agent
    runner.score_timeout_s=60
    isolated_scoring_record(runner,compute)
    runner._lease=lambda *args:'evaluator-lease'
    with pytest.raises(BackendError,match='must be distinct'):
        if phase=='proxy':
            runner._prepare_training(compute,'evaluator-lease',tmp_path/'source',None,phase,'fixture')
        else:
            runner._formal_score(tmp_path/'source',ArtifactRef('checkpoint','a'*64,1,'checkpoint.tar.gz'),'fixture')
    if phase=='formal':assert released==[True]
