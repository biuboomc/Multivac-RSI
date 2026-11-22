"""Pending evaluation is not a policy failure and does not consume feedback."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import time
from multivac_rsi.evaluation_backend import EvaluationHandle,EvaluationStatus
from multivac_rsi.eval_broker import EvalBroker,EvalBrokerError
from multivac_rsi.monitor import Monitor
from multivac_rsi.iteration_stop import IterationStop
from fakes import IdleEvaluationBackend


def broker():
    return EvalBroker(profile=None,workroot=Path('.'),monitor=Monitor(),evaluation_backend=IdleEvaluationBackend(),
                      iteration_stop=IterationStop())


def test_pending_reference_does_not_return_metrics_or_unlock_feedback(monkeypatch):
    item=broker()
    monkeypatch.setattr(EvalBroker,'_refresh_evaluations',lambda self:None)
    item._pending_evaluations={'ref-1':{'reference_id':'base','finalized':False},
                              'old':{'reference_id':'old','finalized':True}}
    result=item.last_result()
    assert result=={'status':'pending','attempt_ids':['ref-1'],'feedback_read':False,'next_operation':'eval.wait'}
    assert item._saw_last_result is False and item._last_result is None
    assert item._history==[]


def test_absent_evaluation_keeps_policy_refusal(monkeypatch):
    item=broker()
    monkeypatch.setattr(EvalBroker,'_refresh_evaluations',lambda self:None)
    with pytest.raises(EvalBrokerError,match='no eval result'):item.last_result()


def test_status_reports_live_reference_without_private_backend_diagnostics(monkeypatch,tmp_path):
    item=broker()
    monkeypatch.setattr(EvalBroker,'_refresh_evaluations',lambda self:None)
    handle=EvaluationHandle('evaluation-1','preflight-fixture',tmp_path/'eval')
    state=EvaluationStatus(handle,state='running',created_at=time.time()-65,started_at=time.time()-60,ended_at=None,
                          error='PRIVATE_DIAGNOSTIC',failure=None)
    item.evaluation_backend=SimpleNamespace(status=lambda h:state)
    item.evaluation_target={'evaluator_runtime':{'timeout_s':7200,'private_asset':'SECRET_PATH'}}
    item._pending_evaluations={'ref-1':{'handle':handle,'reference_id':'base','finalized':False,'error':None}}
    status=item.iteration_status()
    observed=status['evaluations'][0]
    assert observed['status']=='running' and observed['terminal'] is False
    assert 59 <= observed['elapsed_s'] < 90 and observed['configured_timeout_s']==7200
    assert status['completed_attempts']==0 and status['feedback_read'] is False
    assert 'PRIVATE_DIAGNOSTIC' not in str(status) and 'SECRET_PATH' not in str(status)


# ------------------------------------------------- the invocation level asked for

def test_naming_no_level_is_the_billed_round_score_this_broker_performs():
    from multivac_rsi.eval_levels import GATE_LEVEL
    item = broker()
    for req in (None, {}, {'level': None}, {'kind': 'answers'}):
        assert item._resolve_invocation_level(req).name == GATE_LEVEL.name


@pytest.mark.parametrize('name', ['probe', 'sealed'])
def test_a_level_this_session_cannot_perform_is_refused_not_ignored(name):
    """Ignoring the name billed a probe the caller asked to be free."""
    item = broker()
    with pytest.raises(EvalBrokerError, match='this broker does not do') as caught:
        item._resolve_invocation_level({'level': name})
    assert "'gate'" in str(caught.value) and repr(name) in str(caught.value)


def test_an_unknown_level_name_is_refused_and_the_known_ones_are_named():
    item = broker()
    with pytest.raises(EvalBrokerError, match='unknown invocation level') as caught:
        item._resolve_invocation_level({'level': 'nonsense'})
    for known in ('gate', 'probe', 'sealed'):
        assert known in str(caught.value)


def test_an_empty_level_is_a_name_that_was_given_not_a_name_that_was_omitted():
    """A present-but-empty value must not read as absent."""
    item = broker()
    with pytest.raises(EvalBrokerError, match='unknown invocation level'):
        item._resolve_invocation_level({'level': ''})


def test_a_level_that_is_not_a_string_is_refused():
    item = broker()
    with pytest.raises(EvalBrokerError, match='named by a string'):
        item._resolve_invocation_level({'level': 7})


def test_a_submit_naming_an_unperformable_level_changes_nothing(monkeypatch):
    """Refused before any state moves, so a retry starts from where it was."""
    item = broker()
    monkeypatch.setattr(EvalBroker, '_refresh_evaluations', lambda self: None)
    with pytest.raises(EvalBrokerError, match='this broker does not do'):
        item.submit_attempt({'kind': 'answers', 'answers': {}, 'level': 'probe'})
    assert item._history == [] and item._pending_evaluations == {}


def _scored(item, direction='minimize'):
    """Three completed, scored attempts on a broker, newest last."""
    from multivac_rsi.monitor import SubmitRecord
    item.evaluation_target = {'split': 'validation',
                              'metrics': [{'id': 'mean_lut_ratio', 'direction': direction, 'public': True}]}
    for aid, score in (('att-29bbee1373', 1.19062692868011), ('att-381f6d551a', 1.1975767875321064),
                       ('att-bae8f35fe1', 1.202214507655779)):
        item._history.append(SubmitRecord(attempt_id=aid, kind='candidate', payload_sha256='0' * 64,
                                          saw_last_result=True, rationale='', changed_surface='solver'))
        item._scores[aid] = score
    return item


def test_best_scored_attempt_reads_what_a_stopped_run_already_measured():
    """A run stopped before the Agent selected must still report its measurements.

    The base of epfl6-layered-20261102b had scored three rounds -- 1.19062692868011,
    1.1975767875321064, 1.202214507655779 -- when the layer above it signalled it
    mid-evaluation. Nothing could read those back: attempt_status forgets a score
    once the evaluation leaves _pending_evaluations, _last_result keeps only the
    newest, and finalize is skipped entirely on a stop. Three scored rounds and a
    selectable best attempt were discarded.
    """
    best = _scored(broker()).best_scored_attempt()
    assert best == {'attempt_id': 'att-29bbee1373', 'score': 1.19062692868011, 'scored_attempts': 3,
                    'completed_attempts': 3, 'direction': 'minimize', 'metric': 'mean_lut_ratio',
                    'split': 'validation', 'measured_on': 'gate_session'}


def test_best_scored_attempt_names_the_split_it_was_measured_on():
    """A gate score is not a final score, and the record must say which it is.

    epfl6-single-20261103h recorded mean_lut_ratio 1.1656666328980632 for
    att-89e8f9a1b5 and ended ok false. That number is on the gate's validation
    split; the split a finished epfl6 run is scored on is test, where the same
    frozen baseline-solver measures 1.9255725086499347 against 1.5773059818086757
    on validation. Without the split in the record the two are indistinguishable.
    """
    best = _scored(broker()).best_scored_attempt()
    assert best['split'] == 'validation' and best['measured_on'] == 'gate_session'


def test_best_scored_attempt_reports_no_split_when_the_target_names_none():
    """It reports what the target says and never invents a split."""
    item = _scored(broker())
    item.evaluation_target = {'metrics': [{'id': 'mean_lut_ratio', 'direction': 'minimize', 'public': True}]}
    assert item.best_scored_attempt()['split'] is None


def test_best_scored_attempt_follows_the_configured_direction():
    """On a maximised metric the best of the same three scores is the largest."""
    best = _scored(broker(), direction='maximize').best_scored_attempt()
    assert best['attempt_id'] == 'att-bae8f35fe1' and best['direction'] == 'maximize'


def test_best_scored_attempt_is_none_before_anything_is_scored():
    """It reports what exists and never invents a selection."""
    assert broker().best_scored_attempt() is None


def test_scores_survive_a_persist_and_restore_round_trip(tmp_path, monkeypatch):
    """A resumed run must not lose the scores it had, and an old snapshot is valid."""
    import json
    item = _scored(broker())
    item._state_path = tmp_path / 'broker_state.json'
    item._persist_state()
    saved = json.loads(item._state_path.read_text())
    assert saved['scores']['att-29bbee1373'] == 1.19062692868011
    # A snapshot written before this field existed restores to no scores, not a crash.
    del saved['scores']
    item._state_path.write_text(json.dumps(saved) + '\n')
    fresh = broker()
    fresh._state_path = item._state_path
    monkeypatch.setattr(type(fresh), '_persist_state', lambda self: None)
    fresh._restore_state()
    assert fresh._scores == {} and len(fresh._history) == 3


# -------------------------------- designating a candidate the Agent never selected

def _fallback_broker(tmp_path, monkeypatch):
    item = _scored(broker())
    monkeypatch.setattr(EvalBroker, '_refresh_evaluations', lambda self: None)
    monkeypatch.setattr(EvalBroker, '_run_root', lambda self: tmp_path)
    monkeypatch.setattr(EvalBroker, '_persist_state', lambda self: None)
    return item


def test_designating_an_unselected_attempt_records_who_designated_it(tmp_path, monkeypatch):
    """A fallback selection must be legible as one, not as the Agent's choice.

    27 runs ended with a score and no selection. A run configuration may ask
    for the best measured attempt to be designated anyway, and the record it
    writes is the same file a selection writes -- so it carries selected_by,
    and a reader who sees candidate_selection.json can tell which happened.
    """
    import json
    item = _fallback_broker(tmp_path, monkeypatch)
    answer = item.designate_unselected('att-29bbee1373')
    assert answer == {'attempt_id': 'att-29bbee1373', 'selected': True,
                      'selected_by': 'host_fallback'}
    assert item.selected_attempt_id == 'att-29bbee1373'
    assert json.loads((tmp_path / 'candidate_selection.json').read_text()) == {
        'attempt_id': 'att-29bbee1373', 'kind': 'candidate',
        'selected': True, 'selected_by': 'host_fallback'}


def test_designating_refuses_to_replace_a_selection_the_agent_made(tmp_path, monkeypatch):
    """The Agent's decision stands; a fallback is for its absence, not against it."""
    item = _fallback_broker(tmp_path, monkeypatch)
    item._selected_attempt_id = 'att-381f6d551a'
    with pytest.raises(EvalBrokerError, match='already the final candidate'):
        item.designate_unselected('att-29bbee1373')
    assert item.selected_attempt_id == 'att-381f6d551a'


def test_designating_refuses_an_attempt_that_was_never_scored(tmp_path, monkeypatch):
    """It designates among measurements that exist and invents none."""
    item = _fallback_broker(tmp_path, monkeypatch)
    item._scores.pop('att-29bbee1373')
    with pytest.raises(EvalBrokerError, match='nothing to fall back on'):
        item.designate_unselected('att-29bbee1373')
    with pytest.raises(EvalBrokerError, match='not found'):
        item.designate_unselected('att-never-ran')
    assert item.selected_attempt_id is None


def test_designating_does_not_ask_the_policy_that_holds_the_agent_to_its_research(tmp_path, monkeypatch):
    """request_final refuses here and the fallback does not, on purpose.

    min_attempts holds the Agent to finishing its research before it ends it,
    so the one irreversible operation is not the unguarded one. After the
    session there is no further attempt to keep open, and the runs this exists
    for had one scored attempt each -- asking the same question again would
    refuse exactly the cases it is for.
    """
    item = _fallback_broker(tmp_path, monkeypatch)
    item.iteration_stop = SimpleNamespace(min_attempts=9)
    with pytest.raises(EvalBrokerError, match='6 more attempts are required'):
        item.request_final({'attempt_id': 'att-29bbee1373'})
    assert item.designate_unselected('att-29bbee1373')['selected'] is True
