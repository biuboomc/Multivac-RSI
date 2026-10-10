"""Reviewed TRAIN leases use the frozen method and return a Host artifact."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsiplat.artifacts import ArtifactStore
from rsiplat.compute.backend import NetworkMode
from rsiplat.compute.lease import Role
from rsiplat.score_backends import aar_reviewed_train as module


def test_reviewed_training_executes_frozen_closure_on_offline_host_lease(tmp_path,monkeypatch):
    run=tmp_path/'run';run.mkdir()
    store=ArtifactStore(run/'artifacts')
    live=tmp_path/'method';live.mkdir()
    (live/'run.py').write_text('print("reviewed")')
    (live/'method.md').write_text('Complete reviewed method.')
    frozen_ref=store.add_path(live)
    frozen=store.resolve(frozen_ref)
    (live/'run.py').write_text('print("unreviewed edit")')
    base=tmp_path/'base';base.mkdir();(base/'base.txt').write_text('fixed')

    class Compute:
        def __init__(self):
            self.root=tmp_path/'worker';self.root.mkdir()
            self.presents={};self.released=False
        def request(self,spec):
            assert spec.role is Role.TRAIN and spec.gpu==1
            return 'lease-reviewed'
        def wait(self,*_args): pass
        def put(self,_lease,source,dest):
            self.presents[dest]=Path(source)
        def exec(self,_lease,argv,timeout_s,env):
            assert argv==['/usr/bin/python3','/job/method/run.py','--base','/job/base',
                          '--out','/job/final_model']
            assert self.presents['/job/method']==frozen
            assert (self.presents['/job/method']/'run.py').read_text()=='print("reviewed")'
            assert self.presents['/job/base']==base
            assert not any('KEY' in key or 'TOKEN' in key for key in env)
            output=self.root/'final_model';output.mkdir();(output/'model.safetensors').write_bytes(b'trained')
            return SimpleNamespace(exit_code=0)
        def get(self,_lease,path):
            assert path=='/job/final_model'
            return store.add_path(self.root/'final_model')
        def release(self,*_args):self.released=True

    compute=Compute()
    host=SimpleNamespace(run_dir=run,artifacts=store,host_compute=lambda:compute,
        task=SimpleNamespace(roles={Role.TRAIN:SimpleNamespace(network=NetworkMode.NONE)}))
    monkeypatch.setattr(module,'validate_weights',lambda path:('model-digest',{'model.safetensors':'hash'}))
    spec=module.AarReviewedTrainSpec('registry.example/aar@sha256:'+'a'*64,
        '/usr/bin/python3',base)
    binding=SimpleNamespace(method_id='method-1',closure=frozen_ref,sha256='binding-digest')
    agent_root=run/'agent-mount';agent_root.mkdir()
    result=module.AarReviewedTrainer(host,spec,agent_mount_root=agent_root)(frozen,binding,{})
    assert result.is_dir and compute.released
    assert store.resolve(result).joinpath('model.safetensors').read_bytes()==b'trained'
    assert (agent_root/'self/method-1/final_model/model.safetensors').read_bytes()==b'trained'
    assert (run/'reviewed_training/method-1/private_execution_receipt.json').is_file()

    from rsiplat.compute.lease import LeaseRejected
    from rsiplat.task_actions import TaskActionPreExecutionError
    def unavailable(spec):raise LeaseRejected('private held GPU identifier','resource_limit',retryable=True)
    compute.request=unavailable
    with pytest.raises(TaskActionPreExecutionError) as rejected:
        module.AarReviewedTrainer(host,spec,agent_mount_root=agent_root)(frozen,binding,{})
    assert rejected.value.failure.agent_projection()=={
        'kind':'resource','code':'resource_unavailable','retryable':True}
    assert 'private' not in str(rejected.value)

    host.task.roles[Role.TRAIN].network=NetworkMode.OPEN
    with pytest.raises(ValueError,match='no external network'):
        module.AarReviewedTrainer(host,spec,agent_mount_root=agent_root)(frozen,binding,{})
