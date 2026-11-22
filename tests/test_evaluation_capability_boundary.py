"""Plugin promises and configured requirements are checked before dispatch."""
import pytest

from fakes import IdleEvaluationBackend
from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
from multivac_rsi.eval_config import from_mapping as evaluation_config
from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationCapabilityError
from multivac_rsi.evaluation_runtime import evaluation_backend_from_config
from multivac_rsi.run_intent import from_mapping as run_intent
from test_run_intent import _raw


def target():
    return {'adapter': 'user-eval', 'candidate_kind': 'code', 'modality': 'llm',
            'metrics': [{'id': 'score'}], 'execution_mode': 'sync'}


class SynchronousBackend(IdleEvaluationBackend):
    def capabilities(self):
        return EvaluationCapabilities(name='user-eval', modalities={'llm'}, candidate_kinds={'code'}, asynchronous=False)


@pytest.mark.parametrize('fields', [
    {'asynchronous': 'false'}, {'resume_running': 0}, {'cancel_pending': None},
    {'modalities': 'llm'}, {'candidate_kinds': ['']}, {'feedback_modes': [7]},
    {'name': ''}, {'api_version': True},
])
def test_malformed_backend_declarations_cannot_be_negotiated(fields):
    with pytest.raises(ValueError):
        EvaluationCapabilities(**{'name': 'user-eval', **fields})


def test_capability_sets_are_detached_from_plugin_mutable_lists():
    modalities = ['llm']
    capabilities = EvaluationCapabilities(name='user-eval', modalities=modalities)
    modalities.append('vlm')
    assert capabilities.modalities == frozenset({'llm'})


def test_async_configuration_alone_requires_asynchronous_backend(tmp_path):
    registry = AdapterRegistry()
    closed = []
    class Backend(SynchronousBackend):
        def close(self): closed.append(True)
    registry.register('evaluation_backend', 'user-eval', lambda target: Backend())
    with pytest.raises(EvaluationCapabilityError, match='asynchronous'):
        evaluation_backend_from_config({**target(), 'execution_mode': 'async'}, registry=registry)
    assert closed == [True]
    with pytest.raises(EvaluationCapabilityError, match='asynchronous'):
        EvalBroker.open(None, workroot=tmp_path/'work', run_dir=tmp_path/'eval',
            evaluation_backend=Backend(), evaluation_target={**target(), 'execution_mode': 'async'})
    assert not (tmp_path/'work').exists()


def test_async_request_cannot_override_negotiated_synchronous_capability(tmp_path):
    broker = EvalBroker.open(None, workroot=tmp_path/'work', run_dir=tmp_path/'eval',
        evaluation_backend=SynchronousBackend(), evaluation_target=target())
    with pytest.raises(EvalBrokerError, match='asynchronous'):
        broker.submit_attempt({'kind': 'code', 'path': 'candidate.py', 'async': True})
    assert not (tmp_path/'eval/attempt_claims').exists()


@pytest.mark.parametrize('required', ['asynchronous', None, {}, [True], ['unknown'], ['asynchronous', 'asynchronous']])
def test_bad_requirements_fail_before_plugin_factory_construction(required):
    registry = AdapterRegistry()
    def factory(target): pytest.fail('malformed requirements must not construct a plugin')
    registry.register('evaluation_backend', 'user-eval', factory)
    raw = {**target(), 'required_capabilities': required}
    with pytest.raises(EvaluationCapabilityError):
        evaluation_backend_from_config(raw, registry=registry)
    with pytest.raises(ValueError):
        evaluation_config({'config_id': 'x', 'benchmark': 'x', 'targets': [{'id': 'main', 'suite': 'x', **raw}]})


def test_unknown_api_version_refused_before_constructing_plugin():
    registry = AdapterRegistry()
    registry.register('evaluation_backend', 'user-eval', lambda target: pytest.fail('unsupported API must not construct a plugin'))
    with pytest.raises(EvaluationCapabilityError, match='API version'):
        evaluation_backend_from_config({**target(), 'backend_api_version': 'unknown-version'}, registry=registry)


@pytest.mark.parametrize('backend', [object(), None])
def test_direct_injection_does_not_bypass_backend_contract(tmp_path, backend):
    with pytest.raises((TypeError, ValueError)):
        EvalBroker.open(None, workroot=tmp_path/'work', run_dir=tmp_path/'eval',
            evaluation_backend=backend, evaluation_target=target())
    assert not (tmp_path/'work').exists()


@pytest.mark.parametrize('declaration', [{'execution_mode': 'async'}, {'required_capabilities': ['asynchronous']},
    {'backend_api_version': 'multivac_rsi.evaluation_backend.v1'}, {'feedback': 'per_item'}])
def test_direct_scorer_cannot_bypass_lifecycle_or_feedback_requirements(tmp_path, declaration):
    class Scorer:
        def score(self, *args, **kwargs): pytest.fail('unsupported requirements must not score')
    with pytest.raises(EvaluationCapabilityError):
        EvalBroker.open(None, workroot=tmp_path/'work', run_dir=tmp_path/'eval',
            evaluation_adapter=Scorer(), evaluation_target={**target(), **declaration})
    assert not (tmp_path/'work').exists()


@pytest.mark.parametrize('ownership', ['host_orchestrated', 'host_orchestrated_model_loop',
    'host_orchestrated_feedback_loop', 'host_orchestrated_gpu_adaptation', 'agent_source_loop_host_replay'])
def test_retired_ownership_values_rejected_at_configuration_load(ownership):
    raw = _raw()
    raw['ownership'] = ownership
    with pytest.raises(ValueError): run_intent(raw)
    with pytest.raises(ValueError):
        evaluation_config({'config_id': 'x', 'benchmark': 'x', 'ownership': ownership,
            'targets': [{'id': 'main', 'suite': 'x', **target()}]})


def test_omitted_ownership_defaults_to_agent_in_both_public_configs():
    raw = _raw()
    raw.pop('ownership')
    assert run_intent(raw).ownership == 'agent_owned'
    assert evaluation_config({'config_id': 'x', 'benchmark': 'x',
        'targets': [{'id': 'main', 'suite': 'x', **target()}]}).ownership == 'agent_owned'


def test_user_defined_modality_uses_plugin_negotiation_without_kernel_changes():
    raw = {**target(), 'modality': 'simulation'}
    config = evaluation_config({'config_id': 'x', 'benchmark': 'x',
        'targets': [{'id': 'main', 'suite': 'x', **raw}]})
    registry = AdapterRegistry()
    class Backend(IdleEvaluationBackend):
        def capabilities(self):
            return EvaluationCapabilities(name='user-eval', modalities={'simulation'}, candidate_kinds={'code'})
    registry.register('evaluation_backend', 'user-eval', lambda target: Backend())
    backend = evaluation_backend_from_config(config.execution_target(), registry=registry)
    assert backend.capabilities().modalities == frozenset({'simulation'})
    with pytest.raises(EvaluationCapabilityError, match='modality'):
        evaluation_backend_from_config({**raw, 'modality': 'unsupported-user-domain'}, registry=registry)


@pytest.mark.parametrize('modality', ['', None, 123])
def test_malformed_modality_is_not_silently_coerced(modality):
    with pytest.raises(ValueError, match='modality'):
        evaluation_config({'config_id': 'x', 'benchmark': 'x',
            'targets': [{'id': 'main', 'suite': 'x', **target(), 'modality': modality}]})
