"""Framework-neutral authority checks for Agent-authored recipe changes."""
import pytest

from multivac_rsi.training import TrainingRecipePolicy, prepare_training_request
from test_configured_training import prepared


def test_policy_freezes_defaults_and_changes_only_authorized_subtree():
    source={'stage':'sft','learning_rate':1e-5,'optimizer':{'beta':.9}}
    policy=TrainingRecipePolicy(source,('/learning_rate','/optimizer'))
    identity=policy.sha256
    source['stage']='modified';source['optimizer']['beta']=0
    recipe=policy.apply({'/optimizer/beta':.95,'/learning_rate':2e-5})
    assert recipe=={'stage':'sft','learning_rate':2e-5,'optimizer':{'beta':.95}}
    recipe['optimizer']['beta']=0
    assert policy.apply({})['optimizer']['beta']==.9
    assert policy.sha256==identity


@pytest.mark.parametrize('changes',[{'/stage':'dpo'},{'/optimizer':{'beta':0}},
    {'/model_name_or_path':'other'},{'/learning_rate/escape':'other'}])
def test_field_or_parent_replacement_cannot_expand_permission(changes):
    policy=TrainingRecipePolicy({'learning_rate':1e-5,'optimizer':{'beta':.9}},('/optimizer/beta',))
    with pytest.raises(PermissionError):policy.apply(changes)


@pytest.mark.parametrize('changes',[{'learning_rate':1},{'/x~bad':1},{'/optimizer':{},'/optimizer/beta':1},
    {'/optimizer/beta':float('nan')}])
def test_ambiguous_invalid_or_nonfinite_changes_are_rejected(changes):
    policy=TrainingRecipePolicy({'optimizer':{'beta':.9}},('/optimizer',))
    with pytest.raises((ValueError,PermissionError)):policy.apply(changes)


def test_pointer_escaping_is_compared_by_field_tokens():
    policy=TrainingRecipePolicy({'x/y':{'~key':1}},('/x~1y/~0key',))
    assert policy.apply({'/x~1y/~0key':2})=={'x/y':{'~key':2}}
    with pytest.raises(PermissionError):policy.apply({'/x/y/~0key':2})


def test_policy_compiles_actual_library_plan_without_accepting_replacement_recipe(prepared):
    host,adapter,refs,_=prepared
    policy=TrainingRecipePolicy({'stage':'sft','dataset':'train','finetuning_type':'full','learning_rate':1e-5},
                               ('/learning_rate',))
    plan=prepare_training_request(adapter,policy=policy,changes={'/learning_rate':2e-5},
        model=refs['model'],data=refs['data'],artifacts=host.artifacts)
    assert plan.metadata['recipe_policy_sha256']==policy.sha256
    assert plan.metadata['recipe_changes']['/learning_rate']==2e-5
    with pytest.raises(PermissionError):
        prepare_training_request(adapter,policy=policy,changes={'/stage':'dpo'},model=refs['model'],data=refs['data'],artifacts=host.artifacts)
    assert not host.gateway._live
