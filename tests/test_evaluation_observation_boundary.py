"""Invalid observations never turn a job into a different or completed job."""
from dataclasses import replace
import time

import pytest

from fakes import IdleEvaluationBackend
from multivac_rsi.adapters import EvaluationReceipt, ArtifactStoreAdapter
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.evaluation_backend import (
    EvaluationCapabilities, EvaluationHandle, EvaluationStatus, EvaluationObservationError,
    validate_evaluation_usage,
)


class NativeBackend(IdleEvaluationBackend):
    fault = None
    state = 'running'
    submissions = 0
    cancellations = 0

    def capabilities(self):
        return EvaluationCapabilities(name='native-observation', candidate_kinds={'code'},
                                      cancel_running=True, cancel_pending=True)

    def evaluate(self, candidate, target, *, run_dir):
        self.submissions += 1
        self.target = target
        self.handle = EvaluationHandle('original-job', 'native-observation', run_dir)
        return self.handle

    def status(self, handle):
        value = EvaluationStatus(handle, self.state, time.time())
        if self.fault == 'shape': return {'state': 'completed'}
        if self.fault == 'handle': return replace(value, handle=replace(handle, id='different-job'))
        if self.fault == 'state': return replace(value, state='unknown-state')
        if self.fault == 'timestamp': return replace(value, created_at=float('nan'))
        return value

    def wait(self, handle, **kwargs): return self.status(handle)
    def cancel(self, handle):
        self.cancellations += 1
        return self.status(handle)
    def resume(self, handle): return replace(handle, id='replacement-job') if self.fault == 'resume' else handle
    def receipt(self, handle):
        return EvaluationReceipt('native-observation', 'fixed',
            self.target['execution_context']['candidate_sha256'], {'score': .75})


def open_broker(tmp_path, backend, resume=False):
    return EvalBroker.open(None, workroot=tmp_path/'work', run_dir=tmp_path/'eval',
        evaluation_backend=backend, evaluation_target={'candidate_kind': 'code',
            'evaluator_runtime': {'fingerprint': 'fixed'}, 'metrics': [{'id': 'score'}]}, resume=resume,
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path/'store')))


@pytest.mark.parametrize('operation', ['status', 'wait', 'cancel'])
@pytest.mark.parametrize('fault', ['shape', 'handle', 'state', 'timestamp'])
def test_bad_observation_preserves_original_pending_handle(tmp_path, operation, fault):
    backend = NativeBackend()
    broker = open_broker(tmp_path, backend)
    (broker.workroot/'candidate').write_text('candidate')
    ack = broker.submit_attempt({'kind': 'code', 'path': 'candidate', 'async': True})
    handle = backend.handle
    backend.fault = fault
    observe = {'status': broker.attempt_status, 'wait': broker.wait_attempt, 'cancel': broker.cancel_attempt}[operation]
    with pytest.raises(EvaluationObservationError): observe({'attempt_id': ack['attempt_id']})
    entry = broker._pending_evaluations[ack['attempt_id']]
    assert entry['handle'] == handle and entry['finalized'] is False
    assert broker.selected_attempt_id is None and not broker._history
    assert backend.submissions == 1
    backend.fault = None
    backend.state = 'completed'
    assert broker.attempt_status({'attempt_id': ack['attempt_id']})['status'] == 'completed'
    assert backend.submissions == 1 and len(broker._history) == 1


def test_terminal_state_cannot_regress_to_running(tmp_path):
    backend = NativeBackend()
    backend.state = 'completed'
    broker = open_broker(tmp_path, backend)
    (broker.workroot/'candidate').write_text('candidate')
    ack = broker.submit_attempt({'kind': 'code', 'path': 'candidate', 'async': True})
    backend.state = 'running'
    with pytest.raises(EvaluationObservationError, match='terminal'):
        broker.attempt_status({'attempt_id': ack['attempt_id']})
    assert len(broker._history) == 1 and backend.submissions == 1


@pytest.mark.parametrize('fault', ['shape', 'backend', 'directory', 'empty-id'])
def test_invalid_returned_handle_is_not_accepted_or_resubmitted(tmp_path, fault):
    class Backend(NativeBackend):
        def evaluate(self, *args, **kwargs):
            handle = super().evaluate(*args, **kwargs)
            if fault == 'shape': return {'id': handle.id}
            if fault == 'backend': return replace(handle, backend='other-backend')
            if fault == 'directory': return replace(handle, run_dir=tmp_path/'outside')
            return replace(handle, id='')
    backend = Backend()
    broker = open_broker(tmp_path, backend)
    (broker.workroot/'candidate').write_text('candidate')
    with pytest.raises(EvaluationObservationError):
        broker.submit_attempt({'kind': 'code', 'path': 'candidate', 'async': True})
    assert backend.submissions == 1 and not broker._history and not broker._pending_evaluations


@pytest.mark.parametrize('operation', ['wait', 'cancel'])
def test_operation_result_cannot_swap_handle_even_when_status_is_correct(tmp_path, operation):
    class Backend(NativeBackend):
        def wait(self, handle, **kwargs): return replace(self.status(handle), handle=replace(handle, id='other'))
        def cancel(self, handle): return replace(self.status(handle), handle=replace(handle, id='other'))
    backend = Backend()
    broker = open_broker(tmp_path, backend)
    (broker.workroot/'candidate').write_text('candidate')
    ack = broker.submit_attempt({'kind': 'code', 'path': 'candidate', 'async': True})
    observe = broker.wait_attempt if operation == 'wait' else broker.cancel_attempt
    with pytest.raises(EvaluationObservationError): observe({'attempt_id': ack['attempt_id']})
    assert not broker._history and backend.submissions == 1
    assert broker.attempt_status({'attempt_id': ack['attempt_id']})['status'] == 'running'


def test_resume_cannot_silently_replace_the_job(tmp_path):
    backend = NativeBackend()
    broker = open_broker(tmp_path, backend)
    (broker.workroot/'candidate').write_text('candidate')
    broker.submit_attempt({'kind': 'code', 'path': 'candidate', 'async': True})
    backend.fault = 'resume'
    with pytest.raises(EvaluationObservationError, match='original'):
        open_broker(tmp_path, backend, resume=True)
    assert backend.submissions == 1


def test_cancellation_does_not_override_negotiated_capability(tmp_path):
    class Backend(NativeBackend):
        def capabilities(self): return replace(super().capabilities(), cancel_running=False)
    backend = Backend()
    broker = open_broker(tmp_path, backend)
    (broker.workroot/'candidate').write_text('candidate')
    ack = broker.submit_attempt({'kind': 'code', 'path': 'candidate', 'async': True})
    with pytest.raises(EvalBrokerError, match='cancellation'):
        broker.cancel_attempt({'attempt_id': ack['attempt_id']})
    assert backend.cancellations == 0 and backend.submissions == 1


@pytest.mark.parametrize('usage', [None, {'gpu_s': -1}, {'wall_s': float('nan')}, {'tokens': 1.5}, {'wall_s': True}])
def test_usage_does_not_fabricate_or_accept_invalid_measurements(usage):
    with pytest.raises(EvaluationObservationError): validate_evaluation_usage(usage)


def test_unknown_usage_is_allowed_without_becoming_zero():
    usage = {'wall_s': None, 'gpu_s': None, 'tokens': None}
    assert validate_evaluation_usage(usage) == usage
