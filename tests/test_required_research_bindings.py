"""Task plugins declare required services without task names in startup code."""
import json
import pytest
from multivac_rsi.run_config import RunConfig,run_from_config
from multivac_rsi.task_setup import DefaultTaskSetup,validate_setup
from test_run_config import setup_config


@pytest.mark.parametrize('name',['training','inference'])
def test_missing_declared_service_fails_before_backend_construction(tmp_path,monkeypatch,name):
    path,raw=setup_config(tmp_path)
    raw['task_setup']={'plugin':'custom-lab','options':{}};path.write_text(json.dumps(raw))
    class Setup(DefaultTaskSetup):
        required_research_services=(name,)
        def prepare_package(self,package):raise AssertionError('missing bindings must precede asset preparation')
    class Entry:
        name='custom-lab'
        def load(self):return Setup
    monkeypatch.setattr('multivac_rsi.plugin_reference.metadata.entry_points',lambda:{'multivac_rsi.task_setups':[Entry()]})
    def unexpected(*args,**kwargs):raise AssertionError('missing bindings must precede backend construction')
    monkeypatch.setattr('multivac_rsi.compute.resolver.ComputeBackendResolver.create',unexpected)
    with pytest.raises(ValueError,match='requires configured '+name):run_from_config(RunConfig.load(path))
    assert not (tmp_path/'run').exists()


@pytest.mark.parametrize('names',['training',['other'],['training','training'],[[]]])
def test_plugin_requirement_declaration_rejects_ambiguous_shapes(names):
    setup=DefaultTaskSetup();setup.required_research_services=names
    with pytest.raises(ValueError,match='required_research_services'):validate_setup(setup)
