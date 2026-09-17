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


def test_engine_surface_without_binary(tmp_path: Path):
    for name in ("dsh", "codex", "opencode", "pi"):
        h = load_harness(name)
        h.start(workdir=tmp_path, config={})
        r = h.run_turn("hello", session_id="s1")
        # Without binary (and without dsh sdk), surface-ready path returns ok.
        assert r.status == "ok"
        assert "surface_ready" in r.messages[-1].content or "hello" in r.messages[-1].content
        h.stop()


def test_codex_argv_shape(tmp_path: Path, monkeypatch):
    from rsiplat.runner.engines import CodexHarness
    calls = []

    def fake_invoke(self, argv, *, timeout_s=None):
        calls.append(list(argv))
        class P:
            returncode = 0
            stdout = "done"
            stderr = ""
        return P()

    monkeypatch.setattr(CodexHarness, "resolve_binary", lambda self: "/usr/bin/codex")
    monkeypatch.setattr(CodexHarness, "invoke", fake_invoke)
    h = CodexHarness()
    h.start(workdir=tmp_path, config={})
    r = h.run_turn("fix task")
    assert r.status == "ok"
    assert calls and calls[0][0] == "/usr/bin/codex"
    assert "exec" in calls[0]
    assert "-a" in calls[0] and "never" in calls[0]
    assert "fix task" in calls[0]


def test_opencode_and_pi_argv(tmp_path: Path, monkeypatch):
    from rsiplat.runner.engines import OpenCodeHarness, PiHarness

    for cls, needle in ((OpenCodeHarness, "run"), (PiHarness, "-p")):
        calls = []

        def fake_invoke(self, argv, *, timeout_s=None, _c=calls):
            _c.append(list(argv))
            class P:
                returncode = 0
                stdout = "ok"
                stderr = ""
            return P()

        monkeypatch.setattr(cls, "resolve_binary", lambda self, b=f"/bin/{cls.engine_id}": b)
        monkeypatch.setattr(cls, "invoke", fake_invoke)
        h = cls()
        h.start(workdir=tmp_path, config={})
        r = h.run_turn("do it")
        assert r.status == "ok"
        assert any(needle in a for a in calls[0])


def test_opencode_model_flag(tmp_path: Path, monkeypatch):
    from rsiplat.runner.engines import OpenCodeHarness

    monkeypatch.setenv("RSI_OPENCODE_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("RSI_OPENCODE_PROVIDER", "newapi")
    calls = []

    def fake_invoke(self, argv, *, timeout_s=None):
        calls.append(list(argv))
        class P:
            returncode = 0
            stdout = "ok"
            stderr = ""
        return P()

    monkeypatch.setattr(OpenCodeHarness, "resolve_binary", lambda self: "/bin/opencode")
    monkeypatch.setattr(OpenCodeHarness, "invoke", fake_invoke)
    h = OpenCodeHarness()
    h.start(workdir=tmp_path, config={})
    r = h.run_turn("do it")
    assert r.status == "ok"
    assert "-m" in calls[0]
    assert "newapi/gemini-3.8-flash" in calls[0]

def test_codex_model_and_base_url_flags(tmp_path: Path, monkeypatch):
    from rsiplat.runner.engines import CodexHarness

    monkeypatch.setenv("RSI_CODEX_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("RSI_CODEX_BASE_URL", "http://example.test/v1")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    calls = []

    def fake_invoke(self, argv, *, timeout_s=None):
        calls.append(list(argv))
        class P:
            returncode = 0
            stdout = "ok"
            stderr = ""
        return P()

    monkeypatch.setattr(CodexHarness, "resolve_binary", lambda self: "/usr/bin/codex")
    monkeypatch.setattr(CodexHarness, "invoke", fake_invoke)
    h = CodexHarness()
    h.start(workdir=tmp_path, config={})
    r = h.run_turn("fix task")
    assert r.status == "ok"
    argv = calls[0]
    assert "-c" in argv
    assert 'model="gemini-3.8-flash"' in argv
    assert 'openai_base_url="http://example.test/v1"' in argv
    # prompt remains last
    assert argv[-1] == "fix task"


def test_codex_falls_back_to_openai_env(tmp_path: Path, monkeypatch):
    from rsiplat.runner.engines import CodexHarness

    monkeypatch.delenv("RSI_CODEX_MODEL", raising=False)
    monkeypatch.delenv("RSI_CODEX_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://proxy.test/v1")
    calls = []

    def fake_invoke(self, argv, *, timeout_s=None):
        calls.append(list(argv))
        class P:
            returncode = 0
            stdout = "ok"
            stderr = ""
        return P()

    monkeypatch.setattr(CodexHarness, "resolve_binary", lambda self: "/bin/codex")
    monkeypatch.setattr(CodexHarness, "invoke", fake_invoke)
    h = CodexHarness()
    h.start(workdir=tmp_path, config={})
    r = h.run_turn("ping")
    assert r.status == "ok"
    assert 'model="gemini-3.8-flash"' in calls[0]
    assert 'openai_base_url="http://proxy.test/v1"' in calls[0]

