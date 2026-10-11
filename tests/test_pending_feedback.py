"""Pending evaluation is not a policy failure and does not consume feedback."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from rsiplat.eval_broker import EvalBroker,EvalBrokerError
from rsiplat.monitor import Monitor
from rsiplat.iteration_stop import IterationStop


def broker():
    return EvalBroker(profile=None,workroot=Path('.'),heval=None,monitor=Monitor(),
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
