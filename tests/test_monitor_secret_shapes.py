"""Monitor rows keep ordinary words that hold ``sk-`` and still hide every credential shape (audit 二.28).

The rule this replaces cut a row's text at the first ``sk-``, ``bearer ``,
``api_key=`` or ``gate_token`` anywhere: ``/work/task-3`` became ``/work/ta…``.
Every key below is a constructed fake of the real shape, never a real value.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.monitor import TrajectoryJournal

BODY = "Zq7mR2xW9kLp4NvB8cTy3HdF6gJs1QeU"  # 32 characters, letters and digits

#: Words and paths that hold ``sk-``, ``bearer`` or ``gate_token`` and are not credentials.
ORDINARY = [
    "cd /work/task-3 && python solve.py --instance task-07",
    "OSError: [Errno 122] disk-quota exceeded writing /data/run/out.json",
    "chose the risk-adjusted score; ask-me later",
    "pip install scikit-learn sk-learn",
    "Bearer of bad news",
    "gate_token missing from the request",
]

#: (text, the fake credential that must not survive) in the shapes real keys and headers take.
SECRETS = [
    ("export OPENAI_API_KEY=sk-proj-" + BODY, "sk-proj-" + BODY),
    ("key sk-ant-api03-" + BODY + "-" + BODY, BODY),
    ("used sk-" + BODY + BODY[:16] + " for the judge", BODY),
    ("curl -H 'Authorization: Bearer " + BODY + "' https://api.example.invalid/v1", BODY),
    ("curl -H 'x-api-key: " + BODY + "' https://api.example.invalid/v1", BODY),
    ("GET https://api.example.invalid/v1/models?api_key=" + BODY + "&q=1", BODY),
    ("api_key=" + BODY + " python train.py", BODY),
    ("gate_token=" + BODY, BODY),
    ("auth eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0." + BODY, BODY),
    ("hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789" + " download", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"),
]


def _row(tmp_path: Path, **fields) -> dict:
    journal = TrajectoryJournal(tmp_path / "monitor_trajectory.jsonl", render_md=False)
    journal.append("lease.exec", **fields)
    return journal.load()[-1]


@pytest.mark.parametrize("text", ORDINARY)
@pytest.mark.parametrize("field", ["command", "path", "error", "message"])
def test_an_ordinary_word_holding_sk_is_kept_whole(tmp_path, field, text):
    row = _row(tmp_path, **{field: text})
    assert row[field] == text
    assert "…" not in row[field]


@pytest.mark.parametrize("text, secret", SECRETS)
@pytest.mark.parametrize("field", ["command", "error"])
def test_every_credential_shape_is_hidden_and_the_rest_kept(tmp_path, field, text, secret):
    row = _row(tmp_path, **{field: text})
    blob = (tmp_path / "monitor_trajectory.jsonl").read_text(encoding="utf-8")
    assert secret not in blob
    assert BODY not in blob
    assert "[REDACTED]" in row[field]
    # What stood around the credential is still there: nothing is cut after it.
    tail = text.split(secret)[-1].strip(" '")
    if tail:
        assert tail.split()[-1].strip("'") in row[field]


def test_list_items_and_mapping_values_follow_the_same_rule(tmp_path):
    row = _row(tmp_path, paths=["/work/task-3/a.json", "sk-proj-" + BODY],
               detail={"where": "/data/disk-quota/x", "key_used": "sk-proj-" + BODY})
    assert row["paths"][0] == "/work/task-3/a.json"
    assert BODY not in json.dumps(row)
    assert row["detail"]["where"] == "/data/disk-quota/x"


def test_a_real_secret_value_is_removed_whatever_its_shape(tmp_path, monkeypatch):
    # A key with no published shape (opaque hex) is removed by the value the controller holds.
    monkeypatch.setenv("JUDGE_SK", "9f8e7d6c5b4a39281706f5e4d3c2b1a0")
    monkeypatch.setenv("RSI_CREDENTIAL_ENV_NAMES", "JUDGE_SK")
    row = _row(tmp_path, error="upstream said key 9f8e7d6c5b4a39281706f5e4d3c2b1a0 is invalid for task-3")
    assert "9f8e7d6c5b4a39281706f5e4d3c2b1a0" not in json.dumps(row)
    assert row["error"].endswith("is invalid for task-3")


def test_a_long_error_keeps_its_end_and_hides_a_key_in_it(tmp_path):
    # A header's value is hidden to its closing quote, else to the end of its line.
    error = ("x" * 50_000) + " failed in /work/task-3: Authorization: Bearer " + BODY + "\nrequest rejected"
    row = _row(tmp_path, error=error)
    assert BODY not in row["error"]
    assert row["error"].endswith("rejected")
    assert "/work/task-3" in row["error"]
