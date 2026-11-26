"""The shared bridge must not serialise a real or scoped model credential."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from types import SimpleNamespace

import pytest

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi_evals_harness_support import leased_command


@pytest.mark.parametrize("fails", [False, True])
def test_scope_cleanup_and_private_environment(monkeypatch, tmp_path, fails):
    import multivac_rsi.driver_transport as transport
    calls, closed, authorizations = [], [], []

    @contextmanager
    def endpoint(*args, **kwargs):
        try:
            yield SimpleNamespace(base_url='http://127.0.0.1:12345/v1',api_key='fixture-scoped-token',
                                  model='fixture-model',delivery='tcp')
        finally:
            closed.append(True)
    monkeypatch.setattr(transport,'budgeted_endpoint',endpoint)
    monkeypatch.setenv('SPEECH_FIXTURE','fixture-speech-token')

    class Compute:
        # What a real backend declares, and the condition for being handed a
        # credential at all: see the refusal below.
        env_out_of_band = True

        def exec(self, handle, argv, *, env, timeout_s):
            calls.append((argv, env))
    @dataclass
    class Context:
        compute: object
    def factory(_factory, target, context):
        assert 'fixture-scoped-token' not in json.dumps(target)
        assert target['adapter']=='command'
        class Adapter:
            def score(self, candidate, target, *, run_dir):
                context.compute.exec('lease', ['python', 'runner'], env={'FIXED':'1'},timeout_s=1)
                if fails: raise RuntimeError('fixture failure')
                return EvaluationReceipt('command','protocol','candidate',{'score':1})
            def usage(self): return {'gpu_s':3}
        return Adapter()
    monkeypatch.setattr(leased_command,'configured_scoring_adapter',factory)
    target={'adapter':'fixture','evaluator_runtime':{'fingerprint':'protocol'}}
    adapter=leased_command.LeasedCommand(target,Context(Compute()),host=object(),name='fixture',
        providers={'text':{'kind':'openai_compatible','base_url':'http://upstream.example/v1','model':'fixture',
                           'api_key_env':'RSI_DRIVER_KEY'}},transport={},
        authorize=lambda *args: authorizations.append(args),credential_env={'PRIVATE_SPEECH':'SPEECH_FIXTURE'})
    if fails:
        with pytest.raises(RuntimeError,match='fixture failure'):
            adapter.score('candidate',target,run_dir=tmp_path)
    else:
        receipt=adapter.score('candidate',target,run_dir=tmp_path)
        assert receipt.adapter=='fixture'
        assert adapter.usage()=={'gpu_s':3}
    assert closed==[True]
    assert adapter.usage()=={'gpu_s':3}  # a failed attempt still consumed its lease
    assert len(authorizations)==1
    assert calls[0][0]==['python','runner']
    assert calls[0][1]['MULTIVAC_EVAL_TEXT_TOKEN']=='fixture-scoped-token'
    assert calls[0][1]['PRIVATE_SPEECH']=='fixture-speech-token'
    assert calls[0][1]['FIXED']=='1'
    assert 'fixture-scoped-token' not in json.dumps(target)


def test_a_backend_without_a_private_environment_is_refused_a_credential(tmp_path):
    """Here rather than in each consumer, because forgetting it was silent.

    A backend that cannot deliver an environment out of band receives these
    values as ``-e NAME=value``: the scoped model token and the package's own
    service credentials, in the lease's argv. One consumer checks this in its
    preflight. This is the check that does not depend on the consumer having
    thought of it, and nothing exec's before it.
    """
    calls = []

    class Compute:
        env_out_of_band = False

        def exec(self, handle, argv, *, env, timeout_s):
            calls.append(argv)

    @dataclass
    class Context:
        compute: object

    target = {'adapter': 'fixture', 'evaluator_runtime': {'fingerprint': 'protocol'}}
    adapter = leased_command.LeasedCommand(
        target, Context(Compute()), host=object(), name='fixture', providers={}, transport={},
        credential_env={'PRIVATE_SPEECH': 'SPEECH_FIXTURE'})
    with pytest.raises(ValueError, match='env_out_of_band'):
        adapter.score('candidate', target, run_dir=tmp_path)
    assert calls == []
    # And an evaluation that asks for no credential at all is not refused one.
    plain = leased_command.LeasedCommand(
        target, Context(Compute()), host=object(), name='fixture', providers={}, transport={})
    assert plain.credential_env == {}
