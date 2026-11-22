"""last_result names where reference metrics live instead of a bare refusal."""
from types import SimpleNamespace
import pytest
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError


def _broker(references):
    broker=EvalBroker.__new__(EvalBroker)
    broker._last_result=None;broker._pending_evaluations={};broker._reference_attempts=dict(references)
    broker.monitor=SimpleNamespace(note_gate=lambda *a,**k:None)
    broker._refresh_evaluations=lambda:None;broker._reject_profile_path=lambda req:None
    return broker


def test_last_result_without_references_keeps_plain_refusal():
    with pytest.raises(EvalBrokerError,match=r"^no eval result in this session$"):_broker({}).last_result({})


def test_last_result_points_at_reference_attempt_status():
    with pytest.raises(EvalBrokerError,match="eval.status for attempt_id ref-1"):_broker({"base":"ref-1"}).last_result({})
