"""Two distinct physical factory selections, with no process registry mutation."""
import json

import pytest

from multivac_rsi.compute.backends import _REGISTRY, available, builtin_backends
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.resolver import ComputeBackendResolver
from multivac_rsi.run_config import RunConfig, run_from_config
from multivac_rsi.task_setup import DefaultTaskSetup
from test_run_config import setup_config


def test_custom_factories_are_run_scoped_and_do_not_shadow(tmp_path):
    before = available()
    calls = []
    def factory(*, root):
        calls.append(root)
        return LocalProcessBackend(root)
    resolver = ComputeBackendResolver({'user-cluster': factory})
    first = resolver.create({'backend':'user-cluster','options':{'root':str(tmp_path/'one')}})
    second = resolver.create({'backend':'user-cluster','options':{'root':str(tmp_path/'two')}})
    assert first is not second and len(calls) == 2
    assert available() == before
    with pytest.raises(ValueError,match='not explicitly selected'):
        ComputeBackendResolver().create({'backend':'user-cluster'})
    with pytest.raises(ValueError,match='shadow'):
        ComputeBackendResolver({'local':factory})


def test_task_evaluator_receives_same_explicit_compute_factory_selection(tmp_path,monkeypatch):
    path,raw = setup_config(tmp_path)
    raw['plugins']={'compute':['user-cluster']}
    raw['compute']={'backend':'user-cluster','options':{'root':'{run_dir}/driver-units'}}
    raw['task_setup']={'plugin':'user-task','options':{'evaluator_compute':{
        'backend':'user-cluster','options':{'root':'{run_dir}/eval-units'}}}}
    path.write_text(json.dumps(raw))
    roots=[];loads=[]
    def factory(*,root):
        roots.append(root)
        return LocalProcessBackend(root)
    class Setup(DefaultTaskSetup):
        def __init__(self,*,evaluator_compute): self.spec=evaluator_compute
        def configure_compute(self,resolver): self.resolver=resolver
        def prepare_package(self,package):
            self.eval_backend=self.resolver.create(self.spec)
            return package
    class Entry:
        def __init__(self,name,value):self.name,self.value=name,value
        def load(self):loads.append(self.name);return self.value
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',lambda:{
        'multivac_rsi.backends':[Entry('user-cluster',factory),Entry('unused',lambda: pytest.fail('unselected factory loaded'))],
        'multivac_rsi.task_setups':[Entry('user-task',Setup)]})
    config=RunConfig.load(path)
    config.check()
    assert roots==loads==[]
    monkeypatch.setattr('multivac_rsi.run_config.run_agent_process',lambda host,spec:{'ok':True,'stop':'agent'})
    assert run_from_config(config)['ok']
    assert roots == [str(tmp_path/'run')+'/driver-units',str(tmp_path/'run')+'/eval-units']
    # Task factory arguments are checked before creating the compute backend.
    assert loads == ['user-task','user-cluster']
    assert 'user-cluster' not in builtin_backends()
    assert 'user-cluster' not in _REGISTRY


@pytest.mark.parametrize('spec',[{'backend':'not-selected'},{'backend':'local','options':[]},
    {'backend':'local','options':{},'fallback':'local'}])
def test_bad_or_unselected_nested_compute_never_falls_back(spec):
    with pytest.raises(ValueError):ComputeBackendResolver().create(spec)
