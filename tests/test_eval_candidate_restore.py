"""Candidate completion survives loss of the Broker observer without rescore."""
import json
import threading

import pytest

from multivac_rsi.adapters import ArtifactStoreAdapter, EvaluationReceipt
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationCapabilityError, ThreadedEvaluationBackend
from multivac_rsi.iteration_stop import IterationStop


@pytest.mark.parametrize('case', ['completed', 'running', 'tampered_candidate', 'missing_identity'])
def test_restore_candidate_preserves_identity_and_does_not_rescore(tmp_path, case):
    entered, release = threading.Event(), threading.Event()
    calls = []
    class Adapter:
        def score(self, candidate, target, *, run_dir):
            calls.append(str(candidate))
            entered.set()
            assert release.wait(5)
            return EvaluationReceipt('fixture', 'fixed', target['execution_context']['candidate_sha256'], {'score':0.75})
    def backend():
        return ThreadedEvaluationBackend(lambda _:Adapter(), EvaluationCapabilities('fixture', modalities=frozenset({'llm'}), candidate_kinds=frozenset({'code'})))
    work, run = tmp_path/'work', tmp_path/'heval'
    store = ArtifactStoreAdapter(ArtifactStore(tmp_path/'store'))
    target = {'adapter':'fixture', 'candidate_kind':'code', 'modality':'llm', 'execution_mode':'async',
              'feedback':'aggregate', 'metrics':[{'id':'score', 'public':True}]}
    def broker(engine, resume=False):
        return EvalBroker.open(None, workroot=work, run_dir=run, evaluation_target=target,
            evaluation_backend=engine, artifact_adapter=store,
            iteration_stop=IterationStop(mode='attempts', max_attempts=1, min_attempts=1), resume=resume)
    first_backend, second_backend = backend(), backend()
    original = broker(first_backend)
    (work/'solver.py').write_text('original solver')
    try:
        ack = original.submit_attempt({'kind':'code', 'path':'solver.py', 'rationale':'Agent seed', 'changed_surface':'solver'})
        assert entered.wait(2)
        aid = ack['attempt_id']
        saved = json.loads((run/'broker_state.json').read_text())
        assert saved['history'] == []
        assert saved['candidate_evaluations'][aid]['record']['attempt_id'] == aid
        handle = original._pending_evaluations[aid]['handle']
        if case == 'running':
            with pytest.raises(EvaluationCapabilityError, match='completed'):
                broker(second_backend, resume=True)
        else:
            release.set()
            assert first_backend.wait(handle, timeout_s=2).state == 'completed'
            if case == 'tampered_candidate':
                from pathlib import Path
                Path(saved['candidate_evaluations'][aid]['record']['candidate_ref']['frozen_path']).write_text('changed solver')
            elif case == 'missing_identity':
                saved.pop('candidate_evaluations')
                (run/'broker_state.json').write_text(json.dumps(saved))
            if case != 'completed':
                with pytest.raises(EvalBrokerError, match='cannot be restored'):
                    broker(second_backend, resume=True)
            else:
                restored = broker(second_backend, resume=True)
                with pytest.raises(EvalBrokerError, match='attempt limit'):
                    restored.submit_attempt({'kind':'code', 'path':'solver.py'})
                assert restored.attempt_status({'attempt_id':aid})['status'] == 'completed'
                assert restored.last_result()['metrics'] == {'score':0.75}
                assert restored.iteration_status()['completed_attempts'] == 1
                assert restored.attempt_status({'attempt_id':aid})['status'] == 'completed'
                assert len(restored._history) == 1
                restored.request_final({'attempt_id':aid})
                third_backend = backend()
                try:
                    again = broker(third_backend, resume=True)
                    assert again._selected_attempt_id == aid
                    assert again._started_at_wall == original._started_at_wall
                    assert len(again._history) == 1
                finally:
                    third_backend.close()
        assert len(calls) == 1
    finally:
        release.set()
        first_backend.close()
        second_backend.close()
