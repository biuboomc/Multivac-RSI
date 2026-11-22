"""A real evaluator lease through Host-injected dependencies; no model calls."""
import json
from pathlib import Path
import sys

import pytest

from multivac_rsi.adapters import AdapterRegistry, EvaluationReceipt
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import Requester
from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend
from multivac_rsi.evaluation_runtime import EvaluationRuntimeError, evaluation_backend_from_config
from multivac_rsi.host import Host
from test_eval_broker_adapter import _external_package


TARGET={'adapter':'leased-evaluator','backend_api_version':'multivac_rsi.evaluation_backend.v1','execution_mode':'async',
        'modality':'llm','suite':'lease-contract','candidate_kind':'code','feedback':'aggregate',
        'metrics':[{'id':'score','direction':'maximize'}]}


def test_plugin_executes_and_releases_evaluation_compute_without_provider_api(tmp_path):
    contexts=[]
    registry=AdapterRegistry()
    class Evaluator:
        def __init__(self,context): self.context=context
        def prepare(self,target,*,run_dir): return run_dir
        def score(self,candidate,target,*,run_dir):
            ctx=self.context
            lease=ctx.compute.lease({'role':'heval','image':'python:3.12-slim','gpu':0,'cpu':1,'mem_gb':1,'timeout_s':30})
            try:
                ctx.compute.wait(lease,'READY',30)
                # argv belongs to the worker image, not the Host interpreter.
                result=ctx.compute.exec(lease,['python','-c',"import json; print(json.dumps({'score':.75}))"],timeout_s=30)
                assert result.exit_code==0
                score=json.loads(result.stdout)['score']
                ctx.journal.append('external_evaluator_compute',lease_id=str(lease),research_owner='agent',protocol_executor='evaluation_plugin')
                frozen=ctx.artifacts.freeze(candidate,metadata={'source_root':str(Path(candidate).parent)})
                assert frozen['artifact']['sha256']
                return EvaluationReceipt('leased-evaluator','test@sha256:leased',
                    target['execution_context']['candidate_sha256'],{'score':score})
            finally:
                ctx.compute.release(lease)
                assert ctx.compute.usage(lease)['wall_s']>=0
        def receipt(self): return None
        def project_feedback(self,receipt,*,policy): return {'metrics':dict(receipt.metrics)}
    def factory(target,*,runtime_context):
        contexts.append(runtime_context)
        return ThreadedEvaluationBackend(lambda t:Evaluator(runtime_context),
            EvaluationCapabilities(name='leased-evaluator',modalities=frozenset({'llm'}),candidate_kinds=frozenset({'code'})))
    registry.register('evaluation_backend','leased-evaluator',factory)
    package=_external_package(TARGET)
    host=Host.from_task_package(package,LocalProcessBackend(tmp_path/'units'),tmp_path/'run',adapter_registry=registry)
    try:
        assert contexts[0].compute.client._requester is Requester.HOST
        assert contexts[0].journal is host.trajectory_journal()
        assert contexts[0].run_dir==host.run_dir
        (host.workspace/'solver.py').write_text('print(42)')
        ack=host._eval_broker.submit_attempt({'kind':'code','path':'solver.py'},requester=Requester.AGENT)
        assert host._eval_broker.wait_attempt({'attempt_id':ack['attempt_id'],'timeout_s':30})['status']=='completed'
        assert host._eval_broker.last_result()['metrics']['score']==.75
        assert all(live.rec.state.terminal for live in host.gateway._live.values())
        public=(host.workspace/'.rsi/run_intent.json').read_text()
        assert 'runtime_context' not in public
        assert 'external_evaluator_compute' in host.trajectory_journal().path.read_text()
    finally:host.close()


def test_context_is_explicit_and_never_forwarded_to_legacy_kwargs_factory():
    registry=AdapterRegistry()
    observed=[]
    def legacy(**kwargs):
        observed.append(kwargs)
        return ThreadedEvaluationBackend(lambda target:None,EvaluationCapabilities(name='leased-evaluator',
            modalities=frozenset({'llm'}),candidate_kinds=frozenset({'code'})))
    registry.register('evaluation_backend','leased-evaluator',legacy)
    backend=evaluation_backend_from_config(TARGET,registry=registry,runtime_context=object())
    try: assert set(observed[0])=={'target'}
    finally:backend.close()
    requires=AdapterRegistry()
    requires.register('evaluation_backend','leased-evaluator',lambda target,*,runtime_context:None)
    with pytest.raises(EvaluationRuntimeError,match='Host runtime_context'):
        evaluation_backend_from_config(TARGET,registry=requires)
