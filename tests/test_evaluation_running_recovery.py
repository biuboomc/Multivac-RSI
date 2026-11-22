"""Explicit recovery callback reuses handle/target; never re-executes scorer."""
import json
from dataclasses import replace
from types import SimpleNamespace
import pytest
from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.evaluation_backend import (EvaluationCapabilities,ThreadedEvaluationBackend,
    EvaluationObservationError,EvaluationBackendError,EvaluationCapabilityError,_digest)


@pytest.fixture
def retained(tmp_path):
    caps=EvaluationCapabilities('custom',modalities={'llm'},candidate_kinds={'weights'})
    target={'adapter':'custom','modality':'llm','candidate_kind':'weights','metrics':[{'id':'score'}],
        'evaluator_runtime':{'fingerprint':'fixed-evaluator'},'execution_context':{'candidate_sha256':'original-model'}}
    receipt=EvaluationReceipt('custom','fixed-evaluator','original-model',{'score':.5})
    calls=[]
    def score(*a,**kw):calls.append('score');return receipt
    first=ThreadedEvaluationBackend(lambda target:SimpleNamespace(score=score),caps)
    handle=first.evaluate('original',target,run_dir=tmp_path/'evaluation')
    assert first.wait(handle,timeout_s=3).state=='completed';first.close()
    path=handle.run_dir/'backend_state.json'
    body=json.loads(path.read_text());body.pop('sha256')
    body.update(state='running',receipt=None,ended_at=None,failure=None)
    body['sha256']=_digest(body);path.write_text(json.dumps(body))
    return caps,handle,target,receipt,path,calls


def test_selected_recovery_uses_original_handle_and_target_once(retained):
    caps,handle,target,receipt,path,calls=retained
    def recover(original,frozen):
        assert original==handle and thaw_json(frozen)==target
        calls.append('recover');return receipt
    backend=ThreadedEvaluationBackend(lambda *a:pytest.fail('cannot construct ordinary scorer'),
        replace(caps,resume_running=True),resume_callback=recover)
    try:
        assert backend.resume(handle)==handle
        assert backend.resume(handle)==handle
        assert backend.wait(handle,timeout_s=3).state=='completed'
        assert backend.receipt(handle)==receipt and calls==['score','recover']
        assert json.loads(path.read_text())['target']==target
    finally:backend.close()


@pytest.mark.parametrize('failure',['observation','wrong-receipt'])
def test_recovery_failure_keeps_persisted_running_and_cannot_retry(retained,failure):
    caps,handle,target,receipt,path,calls=retained;before=path.read_bytes()
    def recover(*a):
        calls.append('recover')
        if failure=='observation':raise TimeoutError('private observation detail')
        return replace(receipt,model_fingerprint='different')
    backend=ThreadedEvaluationBackend(lambda *a:pytest.fail('cannot rescore'),
        replace(caps,resume_running=True),resume_callback=recover)
    try:
        backend.resume(handle)
        with pytest.raises(EvaluationObservationError,match='original handle retained'):backend.wait(handle,timeout_s=3)
        assert backend.resume(handle)==handle
        with pytest.raises(EvaluationObservationError):backend.status(handle)
        assert path.read_bytes()==before and calls==['score','recover']
    finally:backend.close()


@pytest.mark.parametrize('mutation',['target','old-schema'])
def test_target_tampering_rejects_before_recovery_callback(retained,mutation):
    caps,handle,target,receipt,path,calls=retained
    body=json.loads(path.read_text());body.pop('sha256')
    if mutation=='target':body['target']['execution_context']['candidate_sha256']='changed'
    else:body.pop('state_schema_version')
    body['sha256']=_digest(body);path.write_text(json.dumps(body))
    backend=ThreadedEvaluationBackend(lambda *a:pytest.fail('cannot rescore'),replace(caps,resume_running=True),
        resume_callback=lambda *a:calls.append('recover'))
    try:
        with pytest.raises(EvaluationBackendError,match='target differs' if mutation=='target' else 'unsupported evaluation state schema'):backend.resume(handle)
        assert calls==['score']
    finally:backend.close()


def test_default_bridge_still_refuses_running_restore(retained):
    caps,handle,_,_,_,calls=retained
    backend=ThreadedEvaluationBackend(lambda *a:pytest.fail('cannot rescore'),caps)
    try:
        with pytest.raises(EvaluationCapabilityError):backend.resume(handle)
        assert calls==['score']
    finally:backend.close()


def test_cancelling_pending_collector_cannot_cancel_original_running_job(retained,monkeypatch):
    from concurrent.futures import Future
    caps,handle,_,receipt,path,_=retained;before=path.read_bytes()
    backend=ThreadedEvaluationBackend(lambda *a:pytest.fail('cannot rescore'),replace(caps,resume_running=True),
        resume_callback=lambda *a:receipt)
    future=Future();monkeypatch.setattr(backend._pool,'submit',lambda *a,**kw:future)
    try:
        backend.resume(handle)
        with pytest.raises(EvaluationCapabilityError,match='running cancellation'):backend.cancel(handle)
        assert not future.cancelled() and backend.status(handle).state=='running' and path.read_bytes()==before
    finally:backend.close()
