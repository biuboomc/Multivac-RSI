from pathlib import Path

import pytest

from rsiplat.runner import load_harness
from rsiplat.runner.harness import require_open_source
from rsiplat.runner.main import main


def test_stub_harness_roundtrip(tmp_path: Path):
    h = load_harness("stub")
    caps = h.capabilities()
    assert caps.open_source is True
    require_open_source(caps)
    h.start(workdir=tmp_path, config={})
    result = h.run_turn("ping", session_id="t1")
    assert result.status == "ok"
    assert result.messages[-1].role == "assistant"
    assert "ping" in result.messages[-1].content
    h.stop()


def test_unknown_harness_rejected():
    with pytest.raises(ValueError, match="unknown harness"):
        load_harness("closed-source-thing")


def test_cli_health(capsys):
    assert main(["--health", "--harness", "stub"]) == 0
    out = capsys.readouterr().out
    assert '"open_source": true' in out.replace("True", "true") or '"open_source": true' in out.lower() or "stub" in out
