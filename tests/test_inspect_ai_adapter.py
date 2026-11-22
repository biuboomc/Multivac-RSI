"""Bridge invariants and real Inspect library with explicitly mocked model."""
import json
import os
from pathlib import Path
import sys
from types import MappingProxyType

import pytest
from multivac_rsi_evals_frameworks.inspect_ai import InspectAiAdapter, native_receipt, protocol_fingerprint
from multivac_rsi.monitor import payload_digest
from multivac_rsi.evaluation_runtime import default_evaluation_registry
from multivac_rsi.evaluation_runtime import evaluation_backend_from_config
from multivac_rsi.evaluation_runtime import CommandEvaluationAdapter, EvaluationRuntimeError
from multivac_rsi.evaluation_backend import EvaluationExecutionError


def target_for(tmp_path,version='0.3.278'):
    candidate=tmp_path/'policy.txt'
    candidate.write_text('Use the provided tools and answer accurately.',encoding='utf-8')
    task=Path(__file__).parents[1]/'examples/evaluators/inspect_tool_math.py'
    target={'adapter':'inspect_ai','suite':'tool_math','split':'test','modality':'agent',
        'candidate_kind':'code','feedback':'aggregate',
        'metrics':[{'id':'match.accuracy','direction':'maximize'}],
        'execution_context':{'candidate_sha256':payload_digest(kind='code',answers={},path=candidate)},
        'evaluator_runtime':{'task':str(task)+'@tool_math','version':version,
            'model':'mockllm/diagnostic','python':sys.executable,'generation':{'max_tokens':1024}}}
    target['evaluator_runtime']['fingerprint']=protocol_fingerprint(target)
    return candidate,target


def test_inspect_protocol_binds_task_and_rejects_candidate_override(tmp_path):
    candidate,target=target_for(tmp_path)
    adapter=InspectAiAdapter.from_target(target)
    candidate.write_text('changed')
    with pytest.raises(ValueError,match='frozen submission'):
        adapter.score(candidate,target,run_dir=tmp_path/'run')
    target['evaluator_runtime']['task_args']={'candidate':'alternate'}
    with pytest.raises(ValueError,match='bound by the platform'):
        protocol_fingerprint(target)
    assert 'inspect_ai' in default_evaluation_registry().names('evaluation_backend')


def test_inspect_dependency_failure_is_typed_without_private_traceback(tmp_path,monkeypatch):
    candidate,target=target_for(tmp_path)
    adapter=InspectAiAdapter.from_target(target)
    def failing_command(self,candidate,target,*,run_dir):
        Path(run_dir).mkdir()
        (Path(run_dir)/'native_failure.json').write_text(json.dumps(
            {'kind':'infrastructure','retryable':False,'error_type':'PrerequisiteError'}))
        raise EvaluationRuntimeError('private provider configuration and traceback')
    monkeypatch.setattr(CommandEvaluationAdapter,'score',failing_command)
    with pytest.raises(EvaluationExecutionError) as caught:
        adapter.score(candidate,target,run_dir=tmp_path/'failed')
    assert caught.value.failure.kind=='infrastructure'
    assert caught.value.failure.retryable is False
    assert 'configuration' not in str(caught.value)
    assert adapter.receipt() is None


def test_inspect_backend_rejects_invalid_protocol_before_accepting_job(tmp_path):
    _candidate,target=target_for(tmp_path)
    target['evaluator_runtime']['fingerprint']='wrong'
    with pytest.raises(ValueError,match='protocol fingerprint differs'):
        evaluation_backend_from_config(target)


@pytest.mark.parametrize('dependencies',[[],None,{'openai':3},{'':'3.4.0'},{'openai':''}])
def test_inspect_dependency_config_is_validated_before_execution(tmp_path,dependencies):
    _candidate,target=target_for(tmp_path)
    target['evaluator_runtime']['dependencies']=dependencies
    with pytest.raises(ValueError,match='dependency pins'):
        evaluation_backend_from_config(target)


def test_inspect_protocol_accepts_frozen_configuration_mapping(tmp_path):
    _candidate,target=target_for(tmp_path)
    expected=protocol_fingerprint(target)
    target['evaluator_runtime']=MappingProxyType(dict(target['evaluator_runtime'],
        generation=MappingProxyType(target['evaluator_runtime']['generation'])))
    assert protocol_fingerprint(MappingProxyType(target))==expected


def test_inspect_native_library_executes_tool_and_scores_bound_candidate(tmp_path):
    inspect_ai=pytest.importorskip('inspect_ai')
    from inspect_ai.model import get_model, ModelOutput, ChatCompletionChoice, ChatMessageAssistant
    from inspect_ai.tool import ToolCall
    candidate,target=target_for(tmp_path,inspect_ai.__version__)
    outputs=[ModelOutput(model='diagnostic',choices=[ChatCompletionChoice(
        message=ChatMessageAssistant(content='',tool_calls=[ToolCall('one','add',{'a':17,'b':19})]),
        stop_reason='tool_calls')]),ModelOutput.from_content(model='diagnostic',content='36')]
    model=get_model('mockllm/diagnostic',custom_outputs=outputs,memoize=False)
    receipt=native_receipt(candidate,target,run_dir=tmp_path/'run',model_override=model)
    assert receipt['metrics']['match.accuracy']==1.0
    assert receipt['model_fingerprint']==target['execution_context']['candidate_sha256']
    assert receipt['metadata']['completed_samples']==1
    assert receipt['metadata']['native_tool_messages']==1
    assert receipt['metadata']['test_model_override'] is True
    assert list((tmp_path/'run/private_native_logs').glob('*.json'))


def test_inspect_rejects_provider_dependency_drift_before_model_call(tmp_path):
    inspect_ai=pytest.importorskip('inspect_ai')
    candidate,target=target_for(tmp_path,inspect_ai.__version__)
    original=target['evaluator_runtime']['fingerprint']
    target['evaluator_runtime']['dependencies']={'inspect-ai':'0.0.0'}
    target['evaluator_runtime']['fingerprint']=protocol_fingerprint(target)
    assert target['evaluator_runtime']['fingerprint']!=original
    with pytest.raises(ValueError,match='provider dependency version differs'):
        native_receipt(candidate,target,run_dir=tmp_path/'rejected')
    assert not (tmp_path/'rejected/private_native_logs').exists()


def test_inspect_native_command_receipt_through_platform_adapter(tmp_path,monkeypatch):
    inspect_ai=pytest.importorskip('inspect_ai')
    # This model is explicitly mockllm; verifies the real library/command
    # transport, not a provider call or successful autonomous research.
    monkeypatch.setenv('PYTHONPATH',str(Path(__file__).parents[1]/'src')+
        os.pathsep+os.environ.get('PYTHONPATH',''))
    candidate,target=target_for(tmp_path,inspect_ai.__version__)
    adapter=InspectAiAdapter.from_target(target)
    receipt=adapter.score(candidate,target,run_dir=tmp_path/'run')
    assert receipt.model_fingerprint==target['execution_context']['candidate_sha256']
    assert set(receipt.metrics)=={'match.accuracy','match.stderr'}
    assert receipt.metrics['match.accuracy']==0.0
    raw=json.loads((tmp_path/'run/receipt.json').read_text())
    assert raw['metadata']['library_version']==inspect_ai.__version__


def test_inspect_native_vlm_uses_image_and_binds_fixture(tmp_path):
    inspect_ai=pytest.importorskip('inspect_ai')
    from inspect_ai.model import get_model,ModelOutput
    candidate,target=target_for(tmp_path,inspect_ai.__version__)
    assets=Path(__file__).parents[1]/'examples/evaluators'
    target.update(modality='vlm',suite='visual_shapes')
    target['evaluator_runtime'].update(task=str(assets/'inspect_visual_shapes.py')+'@visual_shapes',
        protected_assets={'image':str(assets/'visual_shapes.png')})
    target['evaluator_runtime']['fingerprint']=protocol_fingerprint(target)
    backend=evaluation_backend_from_config(target)
    try:assert 'vlm' in backend.capabilities().modalities
    finally:backend.close()
    model=get_model('mockllm/diagnostic',custom_outputs=[ModelOutput.from_content(
        model='diagnostic',content='2')],memoize=False)
    receipt=native_receipt(candidate,target,run_dir=tmp_path/'vlm',model_override=model)
    assert receipt['metrics']['match.accuracy']==1
    assert receipt['metadata']['native_image_inputs']==1
    assert receipt['metadata']['test_model_override'] is True
    changed=dict(target['evaluator_runtime']['protected_assets'])
    altered=tmp_path/'altered.png';altered.write_bytes(b'changed image')
    target['evaluator_runtime']['protected_assets']={'image':str(altered)}
    assert protocol_fingerprint(target)!=receipt['evaluator_fingerprint']


def test_inspect_vlm_rejects_text_only_task(tmp_path):
    inspect_ai=pytest.importorskip('inspect_ai')
    from inspect_ai.model import get_model,ModelOutput
    candidate,target=target_for(tmp_path,inspect_ai.__version__)
    target['modality']='vlm'
    model=get_model('mockllm/diagnostic',custom_outputs=[ModelOutput.from_content(
        model='diagnostic',content='36')],memoize=False)
    with pytest.raises(ValueError,match='no native image input'):
        native_receipt(candidate,target,run_dir=tmp_path/'vlm',model_override=model)
