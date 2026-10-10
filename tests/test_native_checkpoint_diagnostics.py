"""Credential diagnostics must explain rejection without carrying matched text."""
import json
import pytest

from rsiplat.runner.native_checkpoint import NativeCheckpointCredentialError, _session
from rsiplat.runner.trace_evidence import TraceEvidenceError


@pytest.fixture(autouse=True)
def decoded_session_fixture(monkeypatch):
    # These tests exercise credential rejection after decoding. Compression
    # and exact checkpoint round trips belong to test_native_checkpoint.
    monkeypatch.setattr('rsiplat.runner.native_checkpoint._decode',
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
