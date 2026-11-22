"""DSH's context-compaction request gets the Driver's output allowance, not DSH's fixed 8192.

A thinking Driver spent the whole 8192-token cap of DSH's summarization call
on reasoning (``finish_reason=length``) four times in a row; each attempt
re-billed a ~53k-token prompt and condensed nothing.
"""
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from multivac_rsi.runner.engines import (COMPACTION_MAX_TOKENS_ENV, DshHarness, _dsh_compaction_patch,
                                    dsh_compaction_max_tokens)


def test_the_cap_defaults_to_the_sessions_output_allowance():
    assert dsh_compaction_max_tokens({}, 32768) == 32768
    assert dsh_compaction_max_tokens({COMPACTION_MAX_TOKENS_ENV: "16384"}, 32768) == 16384
    assert dsh_compaction_max_tokens({COMPACTION_MAX_TOKENS_ENV: "harness"}, 32768) is None


@pytest.mark.parametrize("value", ["0", "-1", "lots", "32769"])
def test_a_cap_outside_the_allowance_is_refused(value):
    # Above the allowance the summarized span plus the cap could exceed the
    # window the provider patch sized from that allowance.
    with pytest.raises(ValueError, match=COMPACTION_MAX_TOKENS_ENV):
        dsh_compaction_max_tokens({COMPACTION_MAX_TOKENS_ENV: value}, 32768)


def test_the_patch_targets_the_compaction_row_and_is_stable(tmp_path):
    path = _dsh_compaction_patch(tmp_path, 32768)
    assert json.loads(path.read_text()) == [{"id": "compaction-basic", "name": "@deepseek-ai/dsh-compaction-basic",
                                             "config": {"maxTokens": 32768}}]
    assert _dsh_compaction_patch(tmp_path, 32768) == path
    path.write_text('[{"id": "compaction-basic", "config": {"maxTokens": 8192}}]')
    with pytest.raises(ValueError, match="changed"):
        _dsh_compaction_patch(tmp_path, 32768)


def _turn(tmp_path, monkeypatch, env):
    observed = {}

    class SDK:
        def __init__(self, **options):
            observed.update(options)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def run(self, prompt, session_id=None):
            return SimpleNamespace(final_response="done", finish_reason="stop", events=[])

    module = ModuleType("deepseek_harness")
    module.DeepSeekHarness = SDK
    monkeypatch.setitem(sys.modules, "deepseek_harness", module)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    harness = DshHarness()
    harness.start(workdir=tmp_path, config={})
    try:
        result = harness.run_turn("task", session_id="test")
    finally:
        harness.stop()
    patches = [json.loads(Path(path).read_text()) for path in observed.get("patches", ())]
    return result, observed, [row for patch in patches for row in patch if row.get("id") == "compaction-basic"]


def test_every_dsh_session_carries_the_allowance_to_its_compaction_call(tmp_path, monkeypatch):
    monkeypatch.delenv(COMPACTION_MAX_TOKENS_ENV, raising=False)
    result, observed, rows = _turn(tmp_path, monkeypatch, {"RSI_MAX_TOKENS": "32768"})
    assert result.status == "ok"
    assert observed["max_tokens"] == 32768
    assert rows == [{"id": "compaction-basic", "name": "@deepseek-ai/dsh-compaction-basic",
                     "config": {"maxTokens": 32768}}]


def test_harness_keeps_dshs_own_cap(tmp_path, monkeypatch):
    result, _observed, rows = _turn(tmp_path, monkeypatch, {"RSI_MAX_TOKENS": "32768",
                                                            COMPACTION_MAX_TOKENS_ENV: "harness"})
    assert result.status == "ok" and rows == []


def test_an_invalid_cap_fails_the_turn_before_any_request(tmp_path, monkeypatch):
    result, observed, _rows = _turn(tmp_path, monkeypatch, {"RSI_MAX_TOKENS": "32768",
                                                            COMPACTION_MAX_TOKENS_ENV: "65536"})
    assert result.status == "error" and "compaction" in result.error
    assert "patches" not in observed
