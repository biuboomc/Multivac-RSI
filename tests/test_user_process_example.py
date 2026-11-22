"""Real CPU copy/exec/release and portable task generation; no Agent substitute."""
import importlib
import json
from pathlib import Path
import sys

import pytest

from multivac_rsi.compute.backend import BackendState, NetworkMode, Policy, ResolvedLease
from multivac_rsi.compute.lease import LeaseId, LeaseSpec, Requester, Role
from multivac_rsi.task_package import load_task_package


@pytest.fixture
def plugin(monkeypatch):
    root = Path(__file__).parents[1]/'examples/plugins'
    monkeypatch.syspath_prepend(str(root/'json_accuracy'))
    monkeypatch.syspath_prepend(str(root/'user_process'))
    return importlib.import_module('user_process'), importlib.import_module('user_task_init')


def test_user_environment_roundtrip_exec_and_honest_capability_rejection(tmp_path, plugin):
    process, _ = plugin
    backend = process.backend_factory(root=str(tmp_path/'units'), python=sys.executable)
    lease = ResolvedLease(LeaseId('contract'), LeaseSpec(Role.ENV, 'label-only', timeout_s=30, gpu=0),
        Policy(network=NetworkMode.OPEN), Requester.AGENT, 'user-task', 'user-run')
    assert backend.capabilities().unsupported(lease) == []
    offline = ResolvedLease(lease.id, lease.spec, Policy(network=NetworkMode.NONE),
        lease.requester, lease.task_id, lease.run_id)
    assert backend.capabilities().unsupported(offline)
    handle = backend.provision(lease)
    try:
        source = tmp_path/'solver.py'
        source.write_text("import json;from pathlib import Path;Path('answers.json').write_text(json.dumps({'one':3}))")
        backend.copy_in(handle, str(source), '/job/solver.py')
        result = backend.exec(handle, ['python', '/job/solver.py'], {}, 30)
        assert result.exit_code == 0, result.stderr
        backend.copy_out(handle, '/answers.json', str(tmp_path/'received'))
        assert json.loads((tmp_path/'received/answers.json').read_text()) == {'one': 3}
    finally:
        report = backend.destroy(handle)
    assert backend.status(handle) is BackendState.GONE
    assert report is not None


def test_generated_user_task_is_loadable_and_cannot_overwrite_old_evidence(tmp_path, plugin, monkeypatch):
    _, init = plugin
    # Packaging is separately checked by installing real distributions.
    monkeypatch.setattr(init.metadata, 'version', lambda name: '0.1.0')
    output = tmp_path/'my-task'
    launch = init.prepare(output, base_url='http://localhost:8000/v1', model='my-controller')
    package = load_task_package(output/'package')
    assert package.host.run_intent.ownership == 'agent_owned'
    assert package.host.run_intent.stop['max_attempts'] == 2
    assert package.host.evaluation_config.primary.adapter == 'source_solver_accuracy'
    assert package.host.evaluation_config.primary.candidate_kind == 'code'
    raw = json.loads(launch.read_text())
    assert raw['plugins'] == {'compute': ['user-process'], 'adapters': ['evaluation_backend.source_solver_accuracy']}
    assert raw['compute']['options']['python'] == sys.executable
    assert raw['agent']['driver']['api_key_env'] == 'RSI_DRIVER_KEY'
    assert not (output/'run').exists()
    assert not any(output.rglob('solver.py'))
    with pytest.raises(FileExistsError):
        init.prepare(output, base_url='http://localhost:8000/v1', model='my-controller')
    assert launch.read_text() == json.dumps(raw, indent=2)+'\n'


@pytest.mark.parametrize('options', [{'max_tokens': 0}, {'driver_kind': 'unsupported'}, {'model': ''}])
def test_invalid_driver_settings_fail_before_creating_output(tmp_path, plugin, options):
    _, init = plugin
    values = {'base_url': 'http://localhost:8000/v1', 'model': 'controller', **options}
    with pytest.raises(ValueError):
        init.prepare(tmp_path/'new', **values)
    assert not (tmp_path/'new').exists()
