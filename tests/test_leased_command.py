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
        # The shape the real client has it in -- a method, not a field -- and
        # the condition for being handed a credential at all: see below.
        def env_out_of_band(self):
            return True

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
        def env_out_of_band(self):
            return False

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

    # A backend that does not mention the capability at all: fail closed.
    class Silent:
        def exec(self, handle, argv, *, env, timeout_s):
            calls.append(argv)

    quiet = leased_command.LeasedCommand(
        target, Context(Silent()), host=object(), name='fixture', providers={}, transport={},
        credential_env={'PRIVATE_SPEECH': 'SPEECH_FIXTURE'})
    with pytest.raises(ValueError, match='env_out_of_band'):
        quiet.score('candidate', target, run_dir=tmp_path)

    # And the field shape, which is what the backend capabilities carry.
    class Field:
        env_out_of_band = False

        def exec(self, handle, argv, *, env, timeout_s):
            calls.append(argv)

    field = leased_command.LeasedCommand(
        target, Context(Field()), host=object(), name='fixture', providers={}, transport={},
        credential_env={'PRIVATE_SPEECH': 'SPEECH_FIXTURE'})
    with pytest.raises(ValueError, match='env_out_of_band'):
        field.score('candidate', target, run_dir=tmp_path)
    assert calls == []


def test_the_capability_is_read_off_the_object_in_hand(tmp_path):
    """One step, because the trunk now forwards the capability.

    What a real evaluation context carries is ``ComputeClientAdapter``: it
    wraps the policy-gated client, forwards an explicit list of methods and
    defines no ``__getattr__``. Until the trunk added this capability to that
    list, the attribute was absent on every real run and this check refused --
    correctly by its own rule and wrongly about the backend, which declares
    it. The version in between asked the object the adapter kept
    (``getattr(compute, "client", None)``); that answered for this one wrapper
    and for nothing else, so the real class is the subject here rather than a
    double shaped like it, and the last line below pins that nothing is asked
    behind the object any more.
    """
    from multivac_rsi.adapters import ComputeClientAdapter
    from multivac_rsi_evals_harness_support.leased_command import declared_out_of_band

    class Client:
        def __init__(self, declared):
            self.declared = declared

        def env_out_of_band(self):
            return self.declared

    assert declared_out_of_band(ComputeClientAdapter(Client(True))) is True
    assert declared_out_of_band(ComputeClientAdapter(Client(False))) is False
    assert declared_out_of_band(Client(True)) is True
    assert declared_out_of_band(SimpleNamespace(env_out_of_band=True)) is True
    assert declared_out_of_band(SimpleNamespace(env_out_of_band=False)) is False
    assert declared_out_of_band(SimpleNamespace()) is None

    # A native adapter has nothing behind it to ask, so the one step is the
    # only step that could ever answer for it: silence is still None, and a
    # declaration is now read.
    class Native:
        def env_out_of_band(self):
            return True

    assert declared_out_of_band(Native()) is True
    hidden = SimpleNamespace(client=SimpleNamespace(env_out_of_band=True))
    assert declared_out_of_band(hidden) is None


def test_the_capability_is_read_in_the_shape_the_real_client_has_it():
    """The guard above was written against a fixture, and fixtures are not it.

    On ``ComputeClient`` the capability is a method; on the backend's
    ``Capabilities`` it is a boolean field. A check that compares the
    attribute with ``True`` passes the fixture and refuses the client, which
    is what happened: two evaluations of a timing pilot were refused on a
    backend that declares the capability. So the shapes are read off the real
    classes here, and a change to either of them lands on this line rather
    than in a run.
    """
    import inspect

    from multivac_rsi.compute.backend import Capabilities
    from multivac_rsi.compute.client import ComputeClient

    attribute = inspect.getattr_static(ComputeClient, "env_out_of_band")
    assert inspect.isfunction(attribute), type(attribute).__name__
    assert not isinstance(attribute, property)
    assert "env_out_of_band" in Capabilities.__dataclass_fields__
    assert Capabilities.__dataclass_fields__["env_out_of_band"].default is False

    # And the adapter an evaluation context carries. The trunk forwards this
    # capability now, which is what let the second step of that read go away.
    # The adapter still defines no ``__getattr__``, so only the names it
    # forwards exist on it: a capability it does not forward reads as silence
    # rather than as a refusal the backend made, which is the failure mode
    # this capability already went through once.
    from multivac_rsi.adapters import ComputeClientAdapter

    forwarded = inspect.getattr_static(ComputeClientAdapter, "env_out_of_band")
    assert inspect.isfunction(forwarded), type(forwarded).__name__
    assert not hasattr(ComputeClientAdapter, "__getattr__")
