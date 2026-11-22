"""Third-party implementations cannot change the fixed receipt identities."""
from dataclasses import replace
import json
import time

import pytest

from multivac_rsi.adapters import ArtifactStoreAdapter, EvaluationReceipt
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.evaluation_backend import (
    EvaluationExecutionError, EvaluationHandle, EvaluationStatus,
    ThreadedEvaluationBackend, EvaluationCapabilities, validate_evaluation_receipt,
)
from multivac_rsi.evaluation_runtime import evaluation_backend_from_config, CommandEvaluationAdapter
from multivac_rsi.adapters import AdapterRegistry


def target():
    return {'adapter': 'user-eval', 'candidate_kind': 'code', 'metrics': [{'id': 'score'}],
            'evaluator_runtime': {'fingerprint': 'fixed-protocol'},
            'baseline': {'reference_id': 'base'}}


class NativeBackend:
    """A native plugin bypassing the threaded bridge's own validation."""
    state = 'completed'

    def capabilities(self):
        return EvaluationCapabilities(name='user-eval', candidate_kinds=frozenset({'code'}), cancel_pending=False)
    def cancel(self, handle): raise NotImplementedError
    def usage(self, handle): return {'wall_s': None}

    def evaluate(self, candidate, target, *, run_dir):
        run_dir.mkdir(parents=True, exist_ok=True)
        self.target = target
        self.handle = EvaluationHandle('native-handle', 'user-eval', run_dir)
        return self.handle

    def status(self, handle):
        return EvaluationStatus(handle, self.state, time.time())

    def wait(self, handle, **kwargs): return self.status(handle)
    def resume(self, handle): return handle

    def receipt(self, handle):
        return EvaluationReceipt('user-eval', 'wrong-protocol',
            self.target['execution_context']['candidate_sha256'], {'score': .9},
            metadata={'private': 'must-not-reach-agent'})


@pytest.mark.parametrize('reference', [False, True])
def test_native_candidate_and_reference_wrong_protocol_never_complete(tmp_path, reference):
    backend = NativeBackend()
    broker = EvalBroker.open(None, workroot=tmp_path/'work', run_dir=tmp_path/'eval',
        evaluation_backend=backend, evaluation_target=target(),
        artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path/'store')))
    candidate = broker.workroot/'candidate.txt'
    candidate.write_text('candidate')
    try:
        if reference:
            broker.bind_reference('base', candidate)
            ack = broker.submit_reference({'reference_id': 'base'})
        else:
            ack = broker.submit_attempt({'kind': 'code', 'path': candidate.name, 'async': True})
        status = broker.attempt_status({'attempt_id': ack['attempt_id']})
        assert status['status'] == 'failed'
        assert status['failure'] == {'kind': 'evaluator', 'retryable': False}
        assert 'must-not-reach-agent' not in json.dumps(status)
        assert broker.iteration_status()['completed_attempts'] == 0
        assert broker.selected_attempt_id is None
    finally:
        broker.close()


def test_restored_native_receipt_is_checked_against_current_fixed_protocol(tmp_path):
    backend = NativeBackend()
    backend.state = 'running'
    def open_broker(resume=False):
        return EvalBroker.open(None, workroot=tmp_path/'work', run_dir=tmp_path/'eval',
            evaluation_backend=backend, evaluation_target=target(), resume=resume,
            artifact_adapter=ArtifactStoreAdapter(ArtifactStore(tmp_path/'store')))
    broker = open_broker()
    (broker.workroot/'candidate.txt').write_text('candidate')
    ack = broker.submit_attempt({'kind': 'code', 'path': 'candidate.txt', 'async': True})
    backend.state = 'completed'
    restored = open_broker(resume=True)
    try:
        assert restored.attempt_status({'attempt_id': ack['attempt_id']})['status'] == 'failed'
        assert restored.iteration_status()['completed_attempts'] == 0
    finally:
        broker.close(); restored.close()


@pytest.mark.parametrize('fault', ['protocol', 'candidate', 'shape', 'nan', 'string', 'boolean'])
def test_synchronous_adapter_cannot_rebind_authority_or_supply_wrong_receipt(tmp_path, fault):
    class Adapter:
        def prepare(self, value, *, run_dir):
            # This mutation must only affect the detached plugin copy.
            value['evaluator_runtime']['fingerprint'] = 'wrong-protocol'
        def score(self, candidate, value, *, run_dir):
            if fault == 'shape': return {'metrics': {'score': .9}}
            receipt = EvaluationReceipt('user-eval', 'fixed-protocol',
                value['execution_context']['candidate_sha256'], {'score': .9})
            if fault == 'protocol': return replace(receipt, evaluator_fingerprint='wrong-protocol')
            if fault == 'candidate': return replace(receipt, model_fingerprint='wrong-candidate')
            return replace(receipt, metrics={'score': {'nan': float('nan'), 'string': '.9', 'boolean': True}[fault]})
        def project_feedback(self, receipt, *, policy):
            pytest.fail('invalid receipts must not reach feedback projection')
    authority = target()
    broker = EvalBroker.open(None, workroot=tmp_path/'work', run_dir=tmp_path/'eval',
        evaluation_adapter=Adapter(), evaluation_target=authority)
    (broker.workroot/'candidate.txt').write_text('candidate')
    authority['evaluator_runtime']['fingerprint'] = 'caller-mutated-protocol'
    with pytest.raises(EvalBrokerError):
        broker.submit_attempt({'kind': 'code', 'path': 'candidate.txt'})
    assert broker.evaluation_target['evaluator_runtime']['fingerprint'] == 'fixed-protocol'
    assert broker.iteration_status()['completed_attempts'] == 0


def test_plugin_factory_cannot_mutate_negotiation_target():
    authority = target()
    registry = AdapterRegistry()
    def factory(value):
        value['candidate_kind'] = 'different-kind'
        value['evaluator_runtime']['fingerprint'] = 'changed'
        return ThreadedEvaluationBackend(lambda _: None,
            EvaluationCapabilities(name='user-eval', candidate_kinds=frozenset({'code'})))
    registry.register('evaluation_backend', 'user-eval', lambda target: factory(target))
    backend = evaluation_backend_from_config(authority, registry=registry)
    backend.close()
    assert authority == target()


def test_valid_receipt_is_detached_without_changing_its_identity_or_metrics():
    metrics, metadata = {'score': .9}, {'nested': {'revision': 1}}
    receipt = EvaluationReceipt('user-eval', 'fixed-protocol', 'candidate-digest', metrics, metadata=metadata)
    frozen = validate_evaluation_receipt(receipt, target(), candidate_sha256='candidate-digest')
    metrics['score'] = 0
    metadata['nested']['revision'] = 99
    assert frozen.metrics['score'] == .9 and frozen.metadata['nested']['revision'] == 1
    with pytest.raises(TypeError): frozen.metrics['score'] = 0


def test_threaded_plugin_mutations_do_not_change_fixed_receipt_identity(tmp_path):
    class Adapter:
        def score(self, candidate, mutable_target, *, run_dir):
            mutable_target['evaluator_runtime']['fingerprint'] = 'wrong-protocol'
            mutable_target['execution_context']['candidate_sha256'] = 'wrong-candidate'
            return EvaluationReceipt('user-eval', 'wrong-protocol', 'wrong-candidate', {'score': .9})
    authority = target()
    authority['execution_context'] = {'candidate_sha256': 'fixed-candidate'}
    backend = ThreadedEvaluationBackend(lambda _: Adapter(),
        EvaluationCapabilities(name='user-eval', candidate_kinds=frozenset({'code'})))
    try:
        handle = backend.evaluate('candidate', authority, run_dir=tmp_path/'eval')
        status = backend.wait(handle, timeout_s=5)
        assert status.state == 'failed' and status.failure.kind == 'evaluator'
        assert backend.receipt(handle) is None
        assert authority['evaluator_runtime']['fingerprint'] == 'fixed-protocol'
    finally:
        backend.close()


@pytest.mark.parametrize('field,value', [('evaluator_fingerprint', ''), ('evaluator_fingerprint', None),
                                        ('model_fingerprint', None), ('model_fingerprint', 123)])
def test_command_adapter_does_not_replace_explicit_invalid_identity(tmp_path, field, value):
    import sys
    script = tmp_path/'score.py'
    script.write_text('import json,sys; json.dump('+repr({'metrics': {'score': .9}, field: value})+',open(sys.argv[1],"w"))')
    adapter = CommandEvaluationAdapter('user-eval', (sys.executable, str(script), '{receipt}'), 'fixed-protocol')
    authority = target()
    authority['execution_context'] = {'candidate_sha256': 'fixed-candidate'}
    with pytest.raises(EvaluationExecutionError):
        adapter.score(tmp_path/'candidate', authority, run_dir=tmp_path/'eval')
    assert adapter.receipt() is None


def test_command_failure_does_not_expose_previous_successful_receipt(tmp_path):
    import sys
    script = tmp_path/'score.py'
    script.write_text('import json,sys; json.dump({"metrics":{"score":.9}},open(sys.argv[1],"w"))')
    adapter = CommandEvaluationAdapter('user-eval', (sys.executable, str(script), '{receipt}'), 'fixed-protocol')
    authority = target()
    authority['execution_context'] = {'candidate_sha256': 'fixed-candidate'}
    adapter.score(tmp_path/'candidate', authority, run_dir=tmp_path/'good')
    assert adapter.receipt() is not None
    script.write_text('import json,sys; json.dump({"metrics":{"score":.9},"model_fingerprint":None},open(sys.argv[1],"w"))')
    with pytest.raises(EvaluationExecutionError):
        adapter.score(tmp_path/'candidate', authority, run_dir=tmp_path/'bad')
    assert adapter.receipt() is None
