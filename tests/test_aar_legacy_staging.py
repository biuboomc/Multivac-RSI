import json
from types import SimpleNamespace
import pytest
from rsiplat.task_setups.aar_sycophancy import AarSycophancyTaskSetup


@pytest.mark.parametrize('case',['ok','missing_evidence','wrong_package'])
def test_missing_legacy_projection_requires_verified_binding_without_rewriting_stage(tmp_path,case):
    stage=tmp_path/'agent_stage/.rsi';stage.mkdir(parents=True)
    (stage/'opening_brief.md').write_text('original')
    (stage/'run_intent.json').write_text('{}')
    package_id='anthropic-aar-sycophancy'
    (stage/'inventory.json').write_text(json.dumps({'package_id':'other' if case=='wrong_package' else package_id}))
    host=SimpleNamespace(resumed=True,run_dir=tmp_path,
        _legacy_workspace_binding=None if case=='missing_evidence' else {'source':'explicit_legacy_collector'})
    package=SimpleNamespace(agent=SimpleNamespace(package_id=package_id))
    setup=object.__new__(AarSycophancyTaskSetup)
    if case!='ok':
        with pytest.raises(ValueError,match='staging context'):setup.restore_agent(host,package)
    else:
        assert setup.restore_agent(host,package)==stage.parent
    assert not (stage/'submission_workspace.json').exists()
    assert (stage/'opening_brief.md').read_text()=='original'
