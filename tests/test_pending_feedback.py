"""Pending evaluation is not a policy failure and does not consume feedback."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import time
from rsiplat.evaluation_backend import EvaluationHandle,EvaluationStatus
from rsiplat.eval_broker import EvalBroker,EvalBrokerError
from rsiplat.monitor import Monitor
from rsiplat.iteration_stop import IterationStop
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
