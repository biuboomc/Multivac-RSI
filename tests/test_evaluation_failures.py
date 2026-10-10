"""Agent failure categories must never copy private evaluator diagnostics."""
import json
from types import SimpleNamespace

import pytest

from rsiplat.adapters import AdapterRegistry, EvaluationReceipt
from rsiplat.eval_broker import EvalBroker
from rsiplat.evaluation_backend import (
    EvaluationCapabilities, EvaluationExecutionError, EvaluationFailure, ThreadedEvaluationBackend,
)
from test_eval_broker_adapter import _external_package

PRIVATE = 'PRIVATE_QUESTION_AND_PROVIDER_RESPONSE /control/private-path credential-content'
TARGET = {'adapter': 'failure-contract', 'backend_api_version': 'rsiplat.evaluation_backend.v1',
          'execution_mode': 'async', 'modality': 'llm', 'suite': 'failure-contract',
          'candidate_kind': 'code', 'feedback': 'aggregate', 'metrics': [{'id': 'score'}]}


def broker(tmp_path, *, failure=None, bad_receipt=False, wrong_fingerprint=False, legacy=False):
    calls = []
    class Adapter:
        def score(self, candidate, target, *, run_dir):
            calls.append(candidate)
            if bad_receipt:
                return EvaluationReceipt('failure-contract', None, target['execution_context']['candidate_sha256'],
                                         {'wrong_metric': .5}, metadata={'private': PRIVATE})
            if wrong_fingerprint:
                return EvaluationReceipt('failure-contract', 'eval@sha256:test', 'different-candidate',
                                         {'score': .5}, metadata={'private': PRIVATE})
            if failure is None:
                raise RuntimeError(PRIVATE)
            raise EvaluationExecutionError(PRIVATE, kind=failure.kind, retryable=failure.retryable)
    def factory(target):
        inner = ThreadedEvaluationBackend(lambda _: Adapter(), EvaluationCapabilities(name='failure-contract',
            modalities=frozenset({'llm'}), candidate_kinds=frozenset({'code'})))
        if not legacy:
            return inner
        class Legacy:
            def __getattr__(self, key):
                return getattr(inner, key)
            def status(self, handle):
                state = inner.status(handle)
                return SimpleNamespace(handle=state.handle, state=state.state, error=state.error)
        return Legacy()
    registry = AdapterRegistry()
    registry.register('evaluation_backend', 'failure-contract', factory)
    work = tmp_path / 'work'
    work.mkdir()
    (work / 'solver.py').write_text('print(42)')
    value = EvalBroker.open_from_package(_external_package(TARGET), workroot=work,
                                        run_dir=tmp_path / 'heval', adapter_registry=registry)
    return value, calls


@pytest.mark.parametrize('kind', ['infrastructure', 'candidate', 'evaluator', 'provider', 'unknown'])
def test_category_is_persisted_and_projected_without_private_error_or_retry(tmp_path, kind):
    value, calls = broker(tmp_path, failure=EvaluationFailure(kind, retryable=kind == 'infrastructure'))
    try:
        ack = value.submit_attempt({'kind': 'code', 'path': 'solver.py', 'async': True})
        status = value.wait_attempt({'attempt_id': ack['attempt_id'], 'timeout_s': 5})
        assert status['status'] == 'failed'
        assert status['failure'] == {'kind': kind, 'retryable': kind == 'infrastructure'}
        assert PRIVATE not in json.dumps(status)
        assert '/control/private-path' not in json.dumps(status)
        for _ in range(3):
            assert value.attempt_status({'attempt_id': ack['attempt_id']})['failure'] == status['failure']
        assert len(calls) == 1 and value._history == []
        private = json.loads((tmp_path / 'heval/evaluation_runs' / ack['attempt_id'] / 'backend_state.json').read_text())
        assert private['failure'] == status['failure'] and private['error'] == PRIVATE
        assert value.evaluation_backend.receipt(value._pending_evaluations[ack['attempt_id']]['handle']) is None
    finally:
        value.close()


@pytest.mark.parametrize('legacy', [False, True])
def test_unclassified_or_legacy_failure_is_unknown_without_leaking_text(tmp_path, legacy):
    value, calls = broker(tmp_path, legacy=legacy)
    try:
        ack = value.submit_attempt({'kind': 'code', 'path': 'solver.py', 'async': True})
        status = value.wait_attempt({'attempt_id': ack['attempt_id'], 'timeout_s': 5})
        assert status['failure'] == {'kind': 'unknown', 'retryable': False}
        assert PRIVATE not in json.dumps(status) and len(calls) == 1
    finally:
        value.close()


def test_invalid_receipt_is_evaluator_failure_even_when_native_status_completed(tmp_path):
    value, calls = broker(tmp_path, bad_receipt=True)
    try:
        ack = value.submit_attempt({'kind': 'code', 'path': 'solver.py', 'async': True})
        status = value.wait_attempt({'attempt_id': ack['attempt_id'], 'timeout_s': 5})
        assert status['status'] == 'failed' and status['failure'] == {'kind': 'evaluator', 'retryable': False}
        assert PRIVATE not in json.dumps(status) and value._history == [] and len(calls) == 1
    finally:
        value.close()


def test_scored_candidate_receipt_must_match_frozen_submission(tmp_path):
    value, calls = broker(tmp_path, wrong_fingerprint=True)
    try:
        ack = value.submit_attempt({'kind': 'code', 'path': 'solver.py', 'async': True})
        status = value.wait_attempt({'attempt_id': ack['attempt_id'], 'timeout_s': 5})
        assert status['status'] == 'failed'
        assert status['failure'] == {'kind': 'evaluator', 'retryable': False}
        assert value._history == [] and len(calls) == 1
        assert PRIVATE not in json.dumps(status)
    finally:
        value.close()


@pytest.mark.parametrize('kind,retryable', [('PRIVATE_ARBITRARY_TEXT', False), ({'message': PRIVATE}, False),
                                          ('infrastructure', 'yes'), ('candidate', 1)])
def test_invalid_public_failure_payload_is_rejected(kind, retryable):
    with pytest.raises(ValueError):
        EvaluationFailure(kind, retryable)
