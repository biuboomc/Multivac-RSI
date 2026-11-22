import pytest

from multivac_rsi.eval_broker import EvalBroker,EvalBrokerError
from multivac_rsi.eval_contract import fixture_profile_path
from multivac_rsi.monitor import Monitor,MonitorRuleSet,load_monitor_rules
from fakes import IdleEvaluationBackend


def broker(tmp_path,**kwargs):
    return EvalBroker.open(fixture_profile_path(),workroot=tmp_path/'workspace',run_dir=tmp_path/'heval',
        evaluation_backend=IdleEvaluationBackend(),monitor=Monitor(rules=MonitorRuleSet(required_submission_fields=('rationale','changed_surface'))),**kwargs)


@pytest.mark.parametrize('metadata',[{}, {'rationale':'reason'}, {'rationale':'reason','changed_surface':' '},
    {'rationale':7,'changed_surface':'weights'}, {'rationale':True,'changed_surface':'weights'}])
def test_metadata_refusal_before_claim_freeze_or_scoring(tmp_path,monkeypatch,metadata):
    value=broker(tmp_path)
    monkeypatch.setattr(value,'_refresh_evaluations',lambda:pytest.fail('no lifecycle dispatch/refresh before refusal'))
    with pytest.raises(EvalBrokerError,match='submission metadata rejected'):
        value.submit_attempt({'attempt_id':'retryable-id','kind':'weights','path':'model',**metadata})
    assert not value._claimed_attempt_ids
    assert not (tmp_path/'heval/attempt_claims/retryable-id').exists()
    assert not value._history


def test_agent_can_fix_metadata_and_reuse_original_id(tmp_path,monkeypatch):
    value=broker(tmp_path)
    with pytest.raises(EvalBrokerError):value.submit_attempt({'attempt_id':'candidate-1','answers':{}})
    # Stop at a later sentinel rather than manufacture a successful evaluation.
    class AcceptedPreflight(Exception):pass
    def sentinel():raise AcceptedPreflight
    monkeypatch.setattr(value,'_refresh_evaluations',sentinel)
    with pytest.raises(AcceptedPreflight):
        value.submit_attempt({'attempt_id':'candidate-1','answers':{},'rationale':'Agent decision','changed_surface':'data'})


def test_configured_requirements_visible_and_custom_fields_supported(tmp_path):
    value=broker(tmp_path)
    assert value.task_view()['required_submission_fields']==['rationale','changed_surface']
    custom=load_monitor_rules({'required_submission_fields':['method_id']})
    assert not Monitor(rules=custom).check_submission_metadata({}).allow
    assert Monitor(rules=custom).check_submission_metadata({'method_id':'agent-method'}).allow
    assert custom.merged_with(MonitorRuleSet(required_submission_fields=('rationale',))).required_submission_fields==('method_id','rationale')


@pytest.mark.parametrize('fields',['rationale',[False],[''],['a','a'],['bad field']])
def test_malformed_required_field_configuration_refused(fields):
    with pytest.raises(ValueError):load_monitor_rules({'required_submission_fields':fields})
