"""What the Agent is shown of a provider's text keeps no credential (audit 五).

``redact_provider_text`` matched ``Authorization: Bearer`` and left the token
after it: the audit ran ``HTTP 401: Authorization: Bearer abcdefghijklmnop1234``
and got ``HTTP 401: [REDACTED] abcdefghijklmnop1234``. Every key here is a
constructed fake.
"""
from __future__ import annotations

import pytest

from multivac_rsi.monitor import TrajectoryJournal
from multivac_rsi.provider_errors import classify_provider_error, redact_provider_text

BODY = "Zq7mR2xW9kLp4NvB8cTy3HdF6gJs1QeU"


def test_the_audit_example_no_longer_leaves_the_token():
    out = redact_provider_text("HTTP 401: Authorization: Bearer abcdefghijklmnop1234")
    assert "abcdefghijklmnop1234" not in out
    assert out.startswith("HTTP 401: Authorization: Bearer ")


@pytest.mark.parametrize("text, secret", [
    ("Authorization: Bearer " + BODY, BODY),
    ("authorization: bearer " + BODY, BODY),
    ("Authorization: Basic dXNlcjpwYXNzd29yZDEyMzQ=", "dXNlcjpwYXNzd29yZDEyMzQ="),
    ("got 401 for bearer " + BODY + " from the gateway", BODY),
    # The review's shapes (prereg 1.3): a key=value slot took the word Bearer as its value.
    ("authorization=Bearer " + BODY + " rest", BODY),
    ("token: Bearer " + BODY, BODY),
    ("token=Bearer " + BODY, BODY),
    ("Authorization: Basic " + BODY, BODY),
    ("Bearer abc:DEF123456789", "DEF123456789"),
    ("Bearer " + BODY[:10] + ":" + BODY[10:], BODY[10:]),
    ("x-api-key: " + BODY, BODY),
    ("X-Api-Key: " + BODY, BODY),
    ("curl -H 'x-api-key: " + BODY + "' https://api.example.invalid/v1", BODY),
    ('{"error": "bad", "api_key": "' + BODY + '"}', BODY),
    ("password: hunter22xyz", "hunter22xyz"),
    ("GET https://api.example.invalid/v1?key=" + BODY + "&alt=json", BODY),
    ("GET https://api.example.invalid/v1?api_key=" + BODY + "&q=1", BODY),
    ("GET https://api.example.invalid/v1?access_token=" + BODY, BODY),
    ("status=429 sk-proj-" + BODY, BODY),
    ("token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0." + BODY, BODY),
])
def test_each_credential_shape_is_hidden(text, secret):
    assert secret not in redact_provider_text(text)
    assert "[REDACTED]" in redact_provider_text(text)


@pytest.mark.parametrize("text", [
    "risk-adjusted score for task-3 on disk-quota",
    "Bearer of bad news",
    "pip install sk-learn",
    "GET https://api.example.invalid/v1?key=1&page=2",
    "HTTP 503 upstream temporarily unavailable",
])
def test_ordinary_text_is_left_as_written(text):
    assert redact_provider_text(text) == text


def test_a_marked_credential_is_removed_by_its_value(monkeypatch):
    # An opaque key no shape or name rule could know: the launcher marks it.
    monkeypatch.setenv("SCHEDULER_SK", "9f8e7d6c5b4a39281706f5e4d3c2b1a0")
    monkeypatch.setenv("RSI_CREDENTIAL_ENV_NAMES", "SCHEDULER_SK")
    out = redact_provider_text("lease refused: credential 9f8e7d6c5b4a39281706f5e4d3c2b1a0 expired")
    assert "9f8e7d6c5b4a39281706f5e4d3c2b1a0" not in out
    assert out.endswith("expired")


def test_the_answer_keeps_the_end_and_is_bounded():
    text = ("noise " * 10_000) + "Authorization: Bearer " + BODY + "\nCUDA out of memory"
    out = redact_provider_text(text)
    assert len(out) <= 1200
    assert BODY not in out
    assert out.endswith("CUDA out of memory")


def test_a_classified_failure_carries_the_redacted_message():
    failure = classify_provider_error(RuntimeError("HTTP 401: Authorization: Bearer " + BODY))
    assert failure.status_code == 401
    assert BODY not in failure.message


def test_the_monitor_hides_a_bare_bearer_token_too(tmp_path):
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl", render_md=False)
    journal.append("lease.exec", error="upstream said bearer " + BODY + " is expired for task-3")
    row = journal.load()[-1]
    assert BODY not in row["error"]
    assert row["error"].endswith("is expired for task-3")


def test_the_monitor_and_provider_share_the_scheme_rule(tmp_path):
    # The Monitor's rows go through the same function.
    from multivac_rsi.provider_errors import redact_credentials
    assert BODY not in redact_credentials("authorization=Bearer " + BODY)
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl", render_md=False)
    journal.append("lease.exec", command="curl -H authorization=Bearer " + BODY + " https://api.example.invalid")
    assert BODY not in journal.path.read_text(encoding="utf-8")
