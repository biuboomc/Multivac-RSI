"""Credential diagnostics must explain rejection without carrying matched text."""
import json
import pytest

from multivac_rsi.runner.native_checkpoint import NativeCheckpointCredentialError, _session
from multivac_rsi.runner.trace_evidence import TraceEvidenceError, _redact


@pytest.fixture(autouse=True)
def decoded_session_fixture(monkeypatch):
    # These tests exercise credential rejection after decoding. Compression
    # and exact checkpoint round trips belong to test_native_checkpoint.
    monkeypatch.setattr('multivac_rsi.runner.native_checkpoint._decode',
        lambda raw, _format, _limit: raw)


@pytest.mark.parametrize('value,secrets,checked,matched,families', [
    ('private-fixture-value', ('private-fixture-value',), True, True, ()),
    ('sk-fixture12345678', (), False, False, ('sk_token',)),
    ('Bearer fixture', (), False, False, ('bearer',)),
    ('sk-fixture12345678 Bearer fixture', ('unrelated-fixture',), True, False,
        ('sk_token', 'bearer')),
])
def test_credential_rejection_retains_classification_but_never_matched_text(
    value, secrets, checked, matched, families,
):
    raw = json.dumps({'note': value}).encode()
    with pytest.raises(NativeCheckpointCredentialError) as failure:
        _session(raw, session_id='fixture', max_bytes=4096, secrets=secrets)
    error = failure.value
    assert isinstance(error, TraceEvidenceError)
    assert error.known_values_checked is checked
    assert error.known_value_matched is matched
    assert error.pattern_families == families
    assert value not in str(error)
    assert value not in repr(error)
    assert value not in repr(vars(error))


def test_empty_known_value_is_not_reported_as_a_credential_check():
    raw = b'{"note":"Bearer fixture"}'
    with pytest.raises(NativeCheckpointCredentialError) as failure:
        _session(raw, session_id='fixture', max_bytes=4096, secrets=('',))
    assert failure.value.known_values_checked is False
    assert failure.value.known_value_matched is False


def _complete_session(text):
    return '\n'.join(json.dumps(row) for row in [
        {'type':'session','version':3,'id':'fixture','cwd':'/workspace'},
        {'type':'turn/start','seq':0,'data':{'text':text}},
        {'type':'turn/end','seq':1},
    ]).encode()


@pytest.mark.parametrize('text', ['task-selected', 'Task-configured', 'flask-sqlalchemy'])
def test_public_word_suffix_is_not_a_credential_token(text):
    assert _session(_complete_session(text),session_id='fixture',max_bytes=4096)['minimum_seq']==2
    assert _redact(text, ())==text


@pytest.mark.parametrize('text', ['sk-fixture12345678', 'task-sk-fixture12345678',
    'Bearer fixture12345678', '密钥sk-fixture12345678'])
def test_credential_token_still_rejected_and_redacted(text):
    with pytest.raises(NativeCheckpointCredentialError):
        _session(_complete_session(text),session_id='fixture',max_bytes=4096)
    assert '[REDACTED]' in _redact(text, ())


def test_known_value_embedded_inside_word_remains_rejected():
    secret='sk-fixture12345678'
    text='prefix'+secret
    with pytest.raises(NativeCheckpointCredentialError) as failure:
        _session(_complete_session(text),session_id='fixture',max_bytes=4096,secrets=(secret,))
    assert failure.value.known_values_checked and failure.value.known_value_matched
    assert _redact(text, (secret,))=='prefix[REDACTED]'


def test_json_escaped_token_and_sensitive_dictionary_key_are_protected():
    raw=_complete_session('sk-fixture12345678').replace(b'sk-',b'\\u0073k-')
    with pytest.raises(NativeCheckpointCredentialError):
        _session(raw,session_id='fixture',max_bytes=4096)
    assert _redact({'sk-fixture12345678':'metadata'},())=={'[REDACTED]':'metadata'}
