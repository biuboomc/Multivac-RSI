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


def test_the_capability_is_found_through_the_adapter_that_hides_it(tmp_path):
    """What a real evaluation context carries, which no fixture here did.

    ``ComputeClientAdapter`` wraps the policy-gated client and forwards ten
    methods; this capability is not one of them, and it defines no
    ``__getattr__``. So on every real run the attribute was absent and the
    check refused -- correctly by its own rule and wrongly about the backend,
    which declares it. The shapes are asserted against the real classes below;
    this is the behaviour.
    """
    from multivac_rsi_evals_harness_support.leased_command import declared_out_of_band

    class Client:
        def env_out_of_band(self):
            return True

    class Adapter:
        def __init__(self, client):
            self.client = client

    assert declared_out_of_band(Adapter(Client())) is True
    assert declared_out_of_band(Client()) is True
    assert declared_out_of_band(SimpleNamespace(env_out_of_band=True)) is True
    assert declared_out_of_band(SimpleNamespace(env_out_of_band=False)) is False
    assert declared_out_of_band(SimpleNamespace()) is None
    assert declared_out_of_band(Adapter(SimpleNamespace())) is None

    class Refusing:
        def env_out_of_band(self):
            return False

    assert declared_out_of_band(Adapter(Refusing())) is False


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

    # And the adapter the evaluation context carries, which is why the search
    # above has a second step. When this stops being true -- when the adapter
    # forwards the capability, which is where it belongs -- this assertion is
    # the reminder to drop that step rather than leave it reaching into
    # another module's attribute.
    from multivac_rsi.adapters import ComputeClientAdapter

    assert not hasattr(ComputeClientAdapter, "env_out_of_band"), (
        "the adapter now declares it: simplify declared_out_of_band to one step")
    assert not hasattr(ComputeClientAdapter, "__getattr__")
    assert "client" in inspect.signature(ComputeClientAdapter.__init__).parameters
