"""Reusable evaluation contract tests, with a controlled CPU command fixture.

External plugin CI can inherit EvaluationBackendConformance and supply
evaluation_backend_factory and evaluation_case. The fixture must let tests hold,
release and count actual scorer starts. This is not a benchmark accuracy test.
"""
from dataclasses import replace
import sys
import time
import uuid

import pytest

from multivac_rsi.evaluation_backend import (
    EvaluationBackendError, EvaluationCapabilityError, EvaluationCapabilities,
    ThreadedEvaluationBackend, negotiate_evaluation_backend,
    validate_evaluation_handle, validate_evaluation_status, validate_evaluation_receipt,
    validate_evaluation_usage,
)
from multivac_rsi.evaluation_runtime import CommandEvaluationAdapter
from multivac_rsi.monitor import payload_digest


class EvaluationBackendConformance:
    def begin(self, backend, case, run_dir, *, failure=False):
        candidate = case['failure_candidate'] if failure else case['candidate']
        target = {**case['target'], 'execution_context': {
            'candidate_sha256': case['fingerprint'](candidate),
            'purpose': 'candidate', 'requester': 'agent', 'attempt_id': run_dir.name}}
        caps = negotiate_evaluation_backend(backend, target)
        handle = backend.evaluate(candidate, target, run_dir=run_dir)
        validate_evaluation_handle(handle, backend_name=caps.name, run_dir=run_dir)
        return handle, target

    def finish(self, backend, case, handle):
        case['release'](handle)
        return validate_evaluation_status(backend.wait(handle, timeout_s=case['timeout_s']), handle)

    def test_completed_identity_receipt_and_usage(self, evaluation_backend_factory, evaluation_case, tmp_path):
        backend = evaluation_backend_factory()
        handle, target = self.begin(backend, evaluation_case, tmp_path/'success')
        try:
            evaluation_case['wait_started'](handle)
            live = validate_evaluation_status(backend.status(handle), handle)
            assert live.state == 'running' and backend.receipt(handle) is None
            completed = self.finish(backend, evaluation_case, handle)
            assert completed.state == 'completed'
            receipt = validate_evaluation_receipt(backend.receipt(handle), target)
            for _ in range(2):
                validate_evaluation_status(backend.status(handle), handle, previous=completed)
                assert backend.receipt(handle) == receipt
            usage = validate_evaluation_usage(backend.usage(handle))
            for field in evaluation_case['unmeasured_usage']:
                assert usage[field] is None
            assert evaluation_case['started_count'](handle) == 1
        finally:
            evaluation_case['release'](handle)
            backend.close()

    def test_observation_timeout_keeps_one_live_job(self, evaluation_backend_factory, evaluation_case, tmp_path):
        backend = evaluation_backend_factory()
        handle, _ = self.begin(backend, evaluation_case, tmp_path/'timeout')
        try:
            evaluation_case['wait_started'](handle)
            with pytest.raises(TimeoutError): backend.wait(handle, timeout_s=evaluation_case['observation_timeout_s'])
            assert validate_evaluation_status(backend.status(handle), handle).state == 'running'
            assert backend.receipt(handle) is None
            assert self.finish(backend, evaluation_case, handle).state == 'completed'
            assert evaluation_case['started_count'](handle) == 1
        finally:
            evaluation_case['release'](handle)
            backend.close()

    def test_failed_scorer_has_no_completed_receipt(self, evaluation_backend_factory, evaluation_case, tmp_path):
        backend = evaluation_backend_factory()
        handle, _ = self.begin(backend, evaluation_case, tmp_path/'failure', failure=True)
        try:
            evaluation_case['wait_started'](handle)
            failed = self.finish(backend, evaluation_case, handle)
            assert failed.state == 'failed' and backend.receipt(handle) is None
            validate_evaluation_status(backend.status(handle), handle, previous=failed)
            assert evaluation_case['started_count'](handle) == 1
        finally:
            evaluation_case['release'](handle)
            backend.close()

    def test_queued_cancellation_never_starts_scorer(self, evaluation_backend_factory, evaluation_case, tmp_path):
        backend = evaluation_backend_factory()
        first, _ = self.begin(backend, evaluation_case, tmp_path/'occupied')
        second = None
        try:
            evaluation_case['wait_started'](first)
            if not backend.capabilities().cancel_pending: pytest.skip('queued cancellation not declared')
            second, _ = self.begin(backend, evaluation_case, tmp_path/'queued')
            assert validate_evaluation_status(backend.status(second), second).state == 'queued'
            cancelled = validate_evaluation_status(backend.cancel(second), second)
            assert cancelled.state == 'cancelled'
            validate_evaluation_status(backend.wait(second, timeout_s=.01), second, previous=cancelled)
            assert backend.receipt(second) is None and evaluation_case['started_count'](second) == 0
        finally:
            evaluation_case['release'](first)
            if second is not None: evaluation_case['release'](second)
            backend.close()

    def test_running_cancellation_matches_declaration(self, evaluation_backend_factory, evaluation_case, tmp_path):
        backend = evaluation_backend_factory()
        handle, _ = self.begin(backend, evaluation_case, tmp_path/'cancel-running')
        try:
            evaluation_case['wait_started'](handle)
            if backend.capabilities().cancel_running:
                validate_evaluation_status(backend.cancel(handle), handle)
                assert validate_evaluation_status(backend.wait(handle, timeout_s=evaluation_case['timeout_s']), handle).state == 'cancelled'
                assert backend.receipt(handle) is None
            else:
                with pytest.raises(EvaluationCapabilityError): backend.cancel(handle)
                assert validate_evaluation_status(backend.status(handle), handle).state == 'running'
        finally:
            evaluation_case['release'](handle)
            backend.close()

    def test_completed_resume_uses_original_job_and_receipt(self, evaluation_backend_factory, evaluation_case, tmp_path):
        backend = evaluation_backend_factory()
        handle, target = self.begin(backend, evaluation_case, tmp_path/'resume-complete')
        try:
            assert self.finish(backend, evaluation_case, handle).state == 'completed'
            original = validate_evaluation_receipt(backend.receipt(handle), target)
        finally:
            evaluation_case['release'](handle)
            backend.close()
        restored = evaluation_backend_factory()
        try:
            if restored.capabilities().resume_completed:
                assert restored.resume(handle) == handle
                assert validate_evaluation_status(restored.status(handle), handle).state == 'completed'
                assert validate_evaluation_receipt(restored.receipt(handle), target) == original
            else:
                with pytest.raises(EvaluationCapabilityError): restored.resume(handle)
            assert evaluation_case['started_count'](handle) == 1
        finally:
            restored.close()

    def test_running_resume_matches_declaration(self, evaluation_backend_factory, evaluation_case, tmp_path):
        backend = evaluation_backend_factory()
        handle, _ = self.begin(backend, evaluation_case, tmp_path/'resume-running')
        restored = evaluation_backend_factory()
        try:
            evaluation_case['wait_started'](handle)
            if restored.capabilities().resume_running:
                assert restored.resume(handle) == handle
                assert validate_evaluation_status(restored.status(handle), handle).state == 'running'
            else:
                with pytest.raises(EvaluationCapabilityError): restored.resume(handle)
            assert evaluation_case['started_count'](handle) == 1
        finally:
            evaluation_case['release'](handle)
            backend.close(); restored.close()

    def test_unknown_handle_is_not_success(self, evaluation_backend_factory, evaluation_case, tmp_path):
        backend = evaluation_backend_factory()
        handle, _ = self.begin(backend, evaluation_case, tmp_path/'unknown')
        try:
            with pytest.raises(EvaluationBackendError):
                backend.status(replace(handle, id='missing-'+uuid.uuid4().hex))
        finally:
            evaluation_case['release'](handle)
            backend.close()


class TestThreadedCommandBackend(EvaluationBackendConformance):
    @pytest.fixture
    def evaluation_case(self, tmp_path):
        candidate, failure = tmp_path/'candidate', tmp_path/'failure-candidate'
        candidate.write_text('.75'); failure.write_text('invalid metric')
        def release(handle): (handle.run_dir/'release').touch()
        def count(handle):
            path = handle.run_dir/'starts'
            return len(path.read_text().splitlines()) if path.exists() else 0
        def started(handle):
            deadline = time.monotonic()+5
            while not count(handle):
                if time.monotonic() >= deadline: pytest.fail('controlled scorer did not start')
                time.sleep(.01)
        return {'candidate': candidate, 'failure_candidate': failure, 'release': release,
            'fingerprint': lambda value: payload_digest(kind='code', answers={}, path=value),
            'started_count': count, 'wait_started': started, 'timeout_s': 10, 'observation_timeout_s': .01, 'unmeasured_usage': ('gpu_s','tokens'),
            'target': {'adapter':'controlled', 'candidate_kind':'code', 'modality':'llm',
                'metrics':[{'id':'score'}], 'evaluator_runtime':{'fingerprint':'controlled-protocol'}}}

    @pytest.fixture
    def evaluation_backend_factory(self, tmp_path):
        script = tmp_path/'controlled.py'
        script.write_text('''import json,pathlib,sys,time
candidate,receipt=map(pathlib.Path,sys.argv[1:])
run=receipt.parent
with (run/'starts').open('a') as output: output.write('started\\n')
while not (run/'release').exists(): time.sleep(.01)
receipt.write_text(json.dumps({'metrics':{'score':float(candidate.read_text())}}))
''')
        return lambda: ThreadedEvaluationBackend(
            lambda target: CommandEvaluationAdapter('controlled', (sys.executable,str(script),'{candidate}','{receipt}'),
                                                     'controlled-protocol', timeout_s=10),
            EvaluationCapabilities(name='controlled', modalities={'llm'}, candidate_kinds={'code'}), max_workers=1)


class TestLmEvalHarnessBackend(EvaluationBackendConformance):
    """Native-result protocol fixture; this does not execute lm_eval itself."""
    @pytest.fixture
    def evaluation_case(self, tmp_path):
        candidate,failure=tmp_path/'model',tmp_path/'failure-model'
        candidate.mkdir();failure.mkdir()
        (candidate/'weights').write_text('.75');(failure/'weights').write_text('invalid metric')
        def release(handle): (handle.run_dir/'release').touch()
        def count(handle):
            path=handle.run_dir/'starts'
            return len(path.read_text().splitlines()) if path.exists() else 0
        def started(handle):
            deadline=time.monotonic()+5
            while not count(handle):
                if time.monotonic()>=deadline:pytest.fail('controlled native-result scorer did not start')
                time.sleep(.01)
        return {'candidate':candidate,'failure_candidate':failure,'release':release,
            'fingerprint':lambda value:payload_digest(kind='final_model',answers={},path=value),
            'started_count':count,'wait_started':started,'timeout_s':10,'observation_timeout_s':.01,
            'unmeasured_usage':('gpu_s','tokens'),
            'target':{'adapter':'lm_eval_harness','candidate_kind':'final_model','modality':'llm',
                'suite':'demo','split':'test','metrics':[{'id':'demo.acc,none'}],
                'evaluator_runtime':{'fingerprint':'lm-eval@sha256:'+'a'*64}}}

    @pytest.fixture
    def evaluation_backend_factory(self,tmp_path):
        from multivac_rsi_evals_frameworks.lm_eval_harness import LmEvalHarnessAdapter
        script=tmp_path/'native_results.py'
        script.write_text('''import json,pathlib,sys,time
candidate,results=map(pathlib.Path,sys.argv[1:])
run=results.parent
with (run/'starts').open('a') as output: output.write('started\\n')
while not (run/'release').exists(): time.sleep(.01)
results.write_text(json.dumps({'results':{'demo':{'acc,none':float((candidate/'weights').read_text())}},
    'configs':{'demo':{'test_split':'test'}}}))
''')
        return lambda:ThreadedEvaluationBackend(
            lambda target:LmEvalHarnessAdapter('lm-eval@sha256:'+'a'*64,
                (sys.executable,str(script),'{candidate}','{results}'),native_cli=True,timeout_s=10),
            EvaluationCapabilities(name='lm_eval_harness',modalities={'llm'},candidate_kinds={'final_model'}),
            max_workers=1)
