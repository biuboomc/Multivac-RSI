"""Generic worker-ready plugin binding, candidate ownership and mount ACL."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import Requester
from multivac_rsi.evaluation_runtime import default_evaluation_registry
from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.host import Host
from multivac_rsi.run_config import RunConfig
from multivac_rsi.task_package import load_task_package
from multivac_rsi.task_setups.workspace_evaluation import WorkspaceEvaluationTaskSetup
from test_run_config import setup_config


def test_worker_ready_evaluator_retains_registry_and_scores_actual_agent_file(tmp_path):
    path,_raw=setup_config(tmp_path)
    config=RunConfig.load(path)
    package=load_task_package(config.package)
    registry=AdapterRegistry()
    calls=[]
    original=default_evaluation_registry().describe('evaluation_backend','command').factory
    # Select an external adapter via the same explicit registry, no Kernel branch.
    registry.register('evaluation_backend','command',lambda target:(calls.append(target) or original(target)))
    host=Host.from_task_package(package,LocalProcessBackend(tmp_path/'units'),config.run_dir,
        adapter_registry=registry,defer_evaluation=True)
    setup=WorkspaceEvaluationTaskSetup()
    try:
        assert setup.prepare_agent(host,package)==host.workspace
        assert host._eval_broker is None
        mount=host.run_dir/'agent-child';mount.mkdir()
        setup.bind_worker(host,package,SimpleNamespace(host_mount_path=lambda lease:mount,
            agent_mount_path=lambda lease:'/research/submissions'),'lease-test')
        assert calls and host.adapter_registry is registry
        import json
        public=json.loads((host.workspace/'.rsi/submission_workspace.json').read_text())
        assert public['workspace']=='/research/submissions'
        assert str(mount) not in json.dumps(public)
        assert '/research/submissions' in (host.workspace/'.rsi/opening_brief.md').read_text()
        (mount/'policy.txt').write_text('Fixture policy; wiring evidence, not model autonomy')
        ack=host._eval_broker.submit_attempt({'kind':'code','path':'policy.txt'},requester=Requester.AGENT)
        assert host._eval_broker.wait_attempt({'attempt_id':ack['attempt_id'],'timeout_s':5})['status']=='completed'
        assert setup.finalize(host,package,{'ok':True})['ok'] is False
        host._eval_broker.request_final({'attempt_id':ack['attempt_id']})
        final=setup.finalize(host,package,{'ok':True})
        assert final['ok'] is True and final['selected_attempt_id']==ack['attempt_id']
    finally:
        host.close()


def test_worker_ready_evaluator_rejects_mount_outside_run(tmp_path):
    path,_raw=setup_config(tmp_path)
    config=RunConfig.load(path)
    package=load_task_package(config.package)
    host=Host.from_task_package(package,LocalProcessBackend(tmp_path/'units'),config.run_dir,defer_evaluation=True)
    outside=tmp_path/'outside';outside.mkdir()
    try:
        with pytest.raises(ValueError,match='direct run child'):
            WorkspaceEvaluationTaskSetup().bind_worker(host,package,
                SimpleNamespace(host_mount_path=lambda lease:outside),'lease-test')
        assert host._eval_broker is None
    finally:
        host.close()
