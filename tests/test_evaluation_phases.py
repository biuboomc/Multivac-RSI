"""Proxy feedback and final acceptance must not become one repeated group."""
import json
import pytest

from multivac_rsi.eval_config import from_mapping
from multivac_rsi.run_config import RunConfig,run_from_config
from test_run_config import setup_config


def target(name,phase='iteration',stop=None):
    return {'id':name,'phase':phase,'adapter':'command','suite':name,'modality':'agent','candidate_kind':'code',
            'metrics':[{'id':'score'}],'stop':stop or {},'evaluator_runtime':{'fingerprint':name+'-protocol'}}


def config(targets):
    return from_mapping({'config_id':'phases','benchmark':'staged','targets':targets})


def test_final_first_does_not_select_private_acceptance_for_iteration():
    cfg=config([target('holdout','final',{'mode':'agent_decides'}),target('proxy',stop={'mode':'attempts','max_attempts':3})])
    assert cfg.primary.id=='proxy'
    assert cfg.execution_target()['id']=='proxy'
    assert cfg.execution_target('final')['id']=='holdout'
    assert [t.id for t in cfg.final_targets]==['holdout']
    assert cfg.agent_projection()['targets'][0]['phase']=='final'


def test_group_executes_only_same_phase_goals():
    cfg=config([target('public-a'),target('private','final'),target('public-b')])
    group=cfg.execution_target()
    assert [t['id'] for t in group['evaluator_runtime']['targets']]==['public-a','public-b']
    assert [m['id'] for m in group['metrics']]==['public-a/score','public-b/score']


@pytest.mark.parametrize('targets', [[target('private','final')],[target('bad','later')]])
def test_invalid_phase_plan_refuses(targets):
    with pytest.raises(ValueError):config(targets)


def test_final_target_without_finalization_plugin_refuses_before_host(tmp_path):
    path,raw=setup_config(tmp_path)
    manifest_path=tmp_path/'package/manifest.json'
    manifest=json.loads(manifest_path.read_text())
    manifest['evaluation_config']['targets'].append(target('final','final'))
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='finalization plugin'):
        run_from_config(RunConfig.load(path))
    # Backend construction may create its local root; no Host authority or
    # resource request is permitted before this capability refusal.
    assert not (tmp_path/'run/control/authority.json').exists()
    assert not (tmp_path/'run/ledger.jsonl').exists()
