from pathlib import Path

import pytest

from multivac_rsi.runner import load_harness
from multivac_rsi.runner.harness import require_open_source
from multivac_rsi.runner.main import main


def test_harness_adapter_roundtrip(tmp_path: Path):
    h = load_harness("double")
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
    assert main(["--health", "--harness", "double"]) == 0
    out = capsys.readouterr().out
    assert '"open_source": true' in out.replace("True", "true") or '"open_source": true' in out.lower() or "double" in out


def test_engine_without_binary_reports_not_installed(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin")
    for name in ("codex", "opencode", "pi"):
        h = load_harness(name)
        monkeypatch.setattr(type(h), "resolve_binary", lambda self: None)
        h.start(workdir=tmp_path, config={})
        h._binary = None
        r = h.run_turn("hello", session_id="s1")
        assert r.status == "error" and r.error.startswith(f"{name} engine is not installed")
        # And what would have satisfied it, for each real engine: the reader of
        # this line is choosing between rebuilding an image and fixing a PATH.
        assert all(candidate in r.error for candidate in h.binary_candidates), (name, r.error)
        h.stop()


def test_codex_argv_shape(tmp_path: Path, monkeypatch):
    from multivac_rsi.runner.engines import CodexHarness
    from multivac_rsi.runner.harness import HarnessTurnResult
    monkeypatch.delenv("RSI_CODEX_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("RSI_CODEX_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    calls = []

    def fake_invoke(self, argv, *, timeout_s=None, stdin_text=None, use_pty=None):
        calls.append((list(argv), stdin_text))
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
    argv, stdin_text = calls[0]
    assert argv[0] == "/usr/bin/codex"
    assert "exec" in argv
    assert "-a" in argv and "never" in argv
    assert "--ignore-user-config" in argv
    # "-" is how both `codex exec` and `codex exec resume` ask to read the prompt
    # from stdin; passing the text as well makes Codex append it a second time.
    assert argv[-1] == "-"
    assert stdin_text is not None and stdin_text.startswith("fix task")
    assert not any("fix task" in part for part in argv)


def test_opencode_and_pi_argv(tmp_path: Path, monkeypatch):
    from multivac_rsi.runner.engines import OpenCodeHarness, PiHarness

    for cls, needle in ((OpenCodeHarness, "run"), (PiHarness, "-p")):
        calls = []

        def fake_invoke(self, argv, *, timeout_s=None, _c=calls, **kwargs):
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
    from multivac_rsi.runner.engines import OpenCodeHarness

    monkeypatch.setenv("RSI_OPENCODE_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("RSI_OPENCODE_PROVIDER", "newapi")
    calls = []

    def fake_invoke(self, argv, *, timeout_s=None, stdin_text=None, use_pty=None):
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

def test_codex_model_and_base_url_writes_provider_config(tmp_path: Path, monkeypatch):
    from multivac_rsi.runner.engines import CodexHarness

    monkeypatch.setenv("RSI_CODEX_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("RSI_CODEX_BASE_URL", "http://example.test/v1")
    monkeypatch.delenv("RSI_CODEX_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    calls = []
    envs = []

    def fake_invoke(self, argv, *, timeout_s=None, stdin_text=None, use_pty=None):
        calls.append(list(argv))
        envs.append(self._engine_env())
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
    assert "--ignore-user-config" not in argv
    assert "--disable" in argv and "remote_compaction_v2" in argv
    assert "model_auto_compact_token_limit=100000000" in argv
    assert "openai_base_url" not in " ".join(argv)
    # The prompt is piped now, so the command line ends at the stdin marker.
    assert argv[-1] == "-"
    cfg = tmp_path / ".codex" / "config.toml"
    assert cfg.is_file()
    body = cfg.read_text(encoding="utf-8")
    assert 'model = "gemini-3.8-flash"' in body
    assert 'model_provider = "newapi"' in body
    assert "[model_providers.newapi]" in body
    assert 'base_url = "http://example.test/v1"' in body
    assert 'env_key = "OPENAI_API_KEY"' in body
    assert 'wire_api = "responses"' in body
    assert "[features]" in body
    assert "remote_compaction_v2 = false" in body
    assert "model_auto_compact_token_limit = 100000000" in body
    assert envs and envs[0].get("CODEX_HOME") == str(tmp_path / ".codex")


def test_codex_falls_back_to_openai_env(tmp_path: Path, monkeypatch):
    from multivac_rsi.runner.engines import CodexHarness

    monkeypatch.delenv("RSI_CODEX_MODEL", raising=False)
    monkeypatch.delenv("RSI_CODEX_BASE_URL", raising=False)
    monkeypatch.delenv("RSI_CODEX_PROVIDER", raising=False)
    monkeypatch.setenv("OPENAI_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://proxy.test/v1")
    calls = []

    def fake_invoke(self, argv, *, timeout_s=None, stdin_text=None, use_pty=None):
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
    assert "--ignore-user-config" not in calls[0]
    assert "openai_base_url" not in " ".join(calls[0])
    body = (tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8")
    assert 'model = "gemini-3.8-flash"' in body
    assert 'base_url = "http://proxy.test/v1"' in body
    assert "[model_providers.newapi]" in body


def test_codex_resume_keeps_worker_cwd_without_unsupported_dash_c(tmp_path: Path, monkeypatch):
    from multivac_rsi.runner.engines import CodexHarness

    monkeypatch.setenv("RSI_CODEX_RESUME", "1")
    monkeypatch.setenv("RSI_CODEX_COMPUTE_HINT", "0")
    monkeypatch.setenv("RSI_CODEX_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("RSI_CODEX_BASE_URL", "http://proxy.test/v1")
    calls = []

    def fake_invoke(self, argv, *, timeout_s=None, stdin_text=None, use_pty=None):
        calls.append(list(argv))
        class P:
            returncode = 0
            stdout = "ok"
            stderr = ""
        return P()

    monkeypatch.setattr(CodexHarness, "resolve_binary", lambda self: "/bin/codex")
    monkeypatch.setattr(CodexHarness, "invoke", fake_invoke)
    harness = CodexHarness()
    harness.start(workdir=tmp_path, config={})
    assert harness.run_turn("first", session_id="gpqa").status == "ok"
    assert harness.run_turn("continue", session_id="gpqa").status == "ok"
    assert "-C" in calls[0]
    assert "resume" in calls[1] and "--last" in calls[1]
    assert "-C" not in calls[1]
    assert "-o" in calls[1]


def test_codex_custom_provider_id(tmp_path: Path, monkeypatch):
    from multivac_rsi.runner.engines import CodexHarness

    monkeypatch.setenv("RSI_CODEX_MODEL", "m1")
    monkeypatch.setenv("RSI_CODEX_BASE_URL", "http://p.test/v1")
    monkeypatch.setenv("RSI_CODEX_PROVIDER", "myproxy")
    calls = []

    def fake_invoke(self, argv, *, timeout_s=None, stdin_text=None, use_pty=None):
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
    assert h.run_turn("x").status == "ok"
    body = (tmp_path / ".codex" / "config.toml").read_text(encoding="utf-8")
    assert 'model_provider = "myproxy"' in body
    assert "[model_providers.myproxy]" in body
    assert 'name = "myproxy"' in body



@pytest.mark.parametrize("parameter", ["max_tokens", "max_completion_tokens", "max_output_tokens"])
@pytest.mark.parametrize("reasoning_effort", [None, "off", "high"])
def test_dsh_passes_base_url_and_max_tokens(tmp_path: Path, monkeypatch, parameter, reasoning_effort):
    import sys
    import types
    from multivac_rsi.runner.engines import DshHarness

    captured = {}

    class FakeHarness:
        def __init__(self, **kwargs):
            captured.update(kwargs)
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def run(self, prompt, session_id=None):
            class R:
                final_response = "PONG"
                finish_reason = "stop"
            return R()

    mod = types.ModuleType("deepseek_harness")
    mod.DeepSeekHarness = FakeHarness
    monkeypatch.setitem(sys.modules, "deepseek_harness", mod)
    monkeypatch.setenv("DSH_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://example.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("RSI_AGENT_TIMEOUT_S", "7200")
    monkeypatch.setenv("RSI_AGENT_OUTPUT_LIMIT_PARAMETER", parameter)
    monkeypatch.setenv("RSI_AGENT_API_PROTOCOL", "responses" if parameter == "max_output_tokens" else "chat_completions")
    monkeypatch.delenv("DSH_PROVIDER", raising=False)
    monkeypatch.delenv("RSI_DSH_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("RSI_DSH_REASONING_LEVELS", raising=False)
    if reasoning_effort is not None:
        monkeypatch.setenv("RSI_DSH_REASONING_EFFORT", reasoning_effort)
        monkeypatch.setenv("RSI_DSH_REASONING_LEVELS", '{"off":"none","high":"high"}')
    h = DshHarness()
    h.start(workdir=tmp_path, config={})
    r = h.run_turn("hi")
    assert r.status == "ok"
    assert captured.get("base_url") == "http://example.test/v1"
    assert captured.get("api_key") == "sk-test"
    assert captured.get("max_tokens") == 128_000
    assert captured.get("model") == "gemini-3.8-flash"
    assert captured.get("reasoning_effort") == reasoning_effort
    # SDK request_timeout_seconds is a JSON-RPC deadline. Provider stream
    # reads need their own configured deadline; otherwise SDK defaults to 5m.
    assert captured.get("request_timeout_seconds") == 7200
    patches = captured.get("patches")
    import json
    # The provider patch, then the compaction cap: the session's allowance.
    assert patches and len(patches) == 2
    assert json.loads(Path(patches[1]).read_text(encoding="utf-8")) == [
        {"id": "compaction-basic", "name": "@deepseek-ai/dsh-compaction-basic", "config": {"maxTokens": 128_000}}]
    body = Path(patches[0]).read_text(encoding="utf-8")
    if parameter == "max_tokens" and reasoning_effort is None:
        assert json.loads(body) == [{"id": "llm-deepseek", "name": "@deepseek-ai/dsh-llm-deepseek",
                                   "config": {"streamIdleTimeoutMs": 7200000}}]
        assert "example.test" not in body
    else:
        assert captured["provider"] == "multivac-rsi-compatible"
        assert json.loads(body)[0]["id"] == "llm-pi-ai"
        route = json.loads(body)[0]["config"]["providers"]["multivac-rsi-compatible"]
        assert route["baseURL"] == "http://example.test/v1"
        if parameter == "max_output_tokens":
            assert route["api"] == "openai-responses"
            assert route["compat"] == {"supportsMaxOutputTokens": True}
        else:
            assert route["compat"]["maxTokensField"] == parameter
            assert route["compat"]["supportsReasoningEffort"] == (reasoning_effort is not None)
        assert route["streamIdleTimeoutMs"] == route["timeoutMs"] == 7200000
        expected = {"id": "gemini-3.8-flash", "maxTokens": 128000}
        if reasoning_effort is not None:
            expected["reasoningEfforts"] = {"off":"none","high":"high"}
        assert route["models"] == [expected]
    assert "sk-test" not in body


@pytest.mark.parametrize("api_key_env", [None, "RSI_TEST_DRIVER_KEY"])
def test_dsh_keyless_local_serve_sends_a_placeholder_bearer(tmp_path: Path, monkeypatch, api_key_env):
    import sys
    import types
    from multivac_rsi.runner.engines import DshHarness, KEYLESS_LOCAL_SERVE_KEY

    captured = {}

    class FakeHarness:
        def __init__(self, **kwargs):
            captured.update(kwargs)
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def run(self, prompt, session_id=None):
            class R:
                final_response = "PONG"
                finish_reason = "stop"
            return R()

    mod = types.ModuleType("deepseek_harness")
    mod.DeepSeekHarness = FakeHarness
    monkeypatch.setitem(sys.modules, "deepseek_harness", mod)
    for name in ("OPENAI_API_KEY", "DSH_API_KEY", "DEEPSEEK_API_KEY", "RSI_LLM_API_KEY", "DSH_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RSI_DSH_CONTEXT_WINDOW", "131072")
    monkeypatch.setenv("RSI_MAX_TOKENS", "16384")
    monkeypatch.setenv("RSI_TEST_DRIVER_KEY", "sk-test-real")
    driver = {"kind": "local_serve", "base_url": "http://10.0.0.2:8000/v1", "model": "minicpm-driver"}
    if api_key_env:
        driver["api_key_env"] = api_key_env
    h = DshHarness()
    h.start(workdir=tmp_path, config={"agent_driver": driver})
    assert h.run_turn("hi").status == "ok"
    assert captured["provider"] == "multivac-rsi-compatible"
    assert captured["api_key"] == ("sk-test-real" if api_key_env else KEYLESS_LOCAL_SERVE_KEY)


def test_dsh_rejects_openai_provider_name(tmp_path: Path, monkeypatch):
    from multivac_rsi.runner.engines import DshHarness
    monkeypatch.setenv("DSH_PROVIDER", "openai")
    h = DshHarness()
    h.start(workdir=tmp_path, config={})
    r = h.run_turn("hi")
    assert r.status == "error"
    assert "deepseek-official" in (r.error or "")


@pytest.mark.parametrize("levels", [{"off":"none"}, {"off":"none","high":42},
    {"off":"none","invalid":"high"}, None])
def test_dsh_reasoning_map_refuses_unsupported_selection(tmp_path, levels):
    from multivac_rsi.runner.engines import _dsh_compatible_provider_patch
    with pytest.raises(ValueError):
        _dsh_compatible_provider_patch(tmp_path,base_url="http://example.test/v1",model="configured",
            max_tokens=128000,timeout_s=7200,output_limit_parameter="max_completion_tokens",
            reasoning_effort="off",reasoning_levels=levels)



def test_dsh_context_window_sets_the_compaction_capacity(tmp_path):
    import json
    from multivac_rsi.runner.engines import _dsh_compatible_provider_patch
    patch = _dsh_compatible_provider_patch(tmp_path, base_url="http://example.test/v1", model="glm-5.3-flash",
        max_tokens=65536, timeout_s=7200, output_limit_parameter="max_tokens", context_window=262144)
    route = json.loads(patch.read_text())[0]["config"]["providers"]["multivac-rsi-compatible"]
    # Input capacity: the window less the output allowance every request reserves.
    assert route["models"] == [{"id": "glm-5.3-flash", "maxTokens": 65536, "contextWindow": 196608}]
    for invalid in (65536, 1000, "262144", True):
        with pytest.raises(ValueError):
            _dsh_compatible_provider_patch(tmp_path, base_url="http://example.test/v1", model="glm-5.3-flash",
                max_tokens=65536, timeout_s=7200, output_limit_parameter="max_tokens", context_window=invalid)


def test_pi_writes_models_json_and_flags(tmp_path: Path, monkeypatch):
    import json
    from multivac_rsi.runner.engines import PiHarness

    calls = []

    def fake_invoke(self, argv, *, timeout_s=None, stdin_text=None, use_pty=None):
        calls.append(list(argv))
        class P:
            returncode = 0
            stdout = "PONG"
            stderr = ""
        return P()

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_BASE_URL", "http://example.test/v1")
    monkeypatch.setenv("OPENAI_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(PiHarness, "resolve_binary", lambda self: "/bin/pi")
    monkeypatch.setattr(PiHarness, "invoke", fake_invoke)
    h = PiHarness()
    h.start(workdir=tmp_path, config={})
    r = h.run_turn("hi")
    assert r.status == "ok"
    assert "--provider" in calls[0] and "openai" in calls[0]
    assert "--model" in calls[0] and "gemini-3.8-flash" in calls[0]
    models = json.loads((tmp_path / "home" / ".pi" / "agent" / "models.json").read_text())
    assert models["providers"]["openai"]["baseUrl"] == "http://example.test/v1"
    assert models["providers"]["openai"]["models"][0]["maxTokens"] == 128_000


def test_resolve_max_tokens_preserves_configured_allowances(monkeypatch):
    from multivac_rsi.runner.engines import resolve_max_tokens, DEFAULT_MAX_TOKENS
    monkeypatch.delenv("RSI_MAX_TOKENS", raising=False)
    monkeypatch.delenv("DSH_MAX_TOKENS", raising=False)
    monkeypatch.delenv("RSI_PI_MAX_TOKENS", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("DSH_MODEL", raising=False)
    assert resolve_max_tokens(model="gpt-4o") == DEFAULT_MAX_TOKENS == 128_000
    assert resolve_max_tokens(model="gemini-3.8-flash") == 128_000
    monkeypatch.setenv("RSI_MAX_TOKENS", "262144")
    assert resolve_max_tokens(model="gemini-3.8-flash") == 262_144
    monkeypatch.setenv("RSI_MAX_TOKENS", "4096")
    assert resolve_max_tokens(model="gemini-3.8-flash") == 4096
    # SDK callers use their final child environment, rather than ambient Host
    # overrides that may differ from the frozen worker configuration.
    assert resolve_max_tokens(env={"RSI_MAX_TOKENS": "262144"}) == 262_144


@pytest.mark.parametrize("configured", [True, False])
def test_worker_entrypoint_preserves_complete_driver_protocol(tmp_path, monkeypatch, configured):
    import json
    from types import SimpleNamespace
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.runner.main import _run_harness
    from harness_double import DoubleHarness

    selected = AgentDriverSpec(kind="openai_compatible", base_url="http://controller/v1",
        model="reasoning-driver", timeout_s=7200, api_protocol="responses",
        output_limit_parameter="max_output_tokens", health_path="/custom-models")
    seen = {}
    class CapturedStartup(RuntimeError): pass
    class CaptureHarness(DoubleHarness):
        def start(self, *, workdir, config):
            seen.update(config)
            raise CapturedStartup()

    monkeypatch.setattr("multivac_rsi.runner.main.load_harness", lambda name: CaptureHarness())
    monkeypatch.setenv("RSI_AGENT_BASE_URL", "http://controller/v1")
    monkeypatch.setenv("RSI_AGENT_DRIVER", "openai_compatible")
    monkeypatch.setenv("RSI_AGENT_MODEL", "reasoning-driver")
    monkeypatch.setenv("RSI_AGENT_TIMEOUT_S", "7200")
    monkeypatch.setenv("RSI_AGENT_API_PROTOCOL", "responses")
    monkeypatch.setenv("RSI_AGENT_OUTPUT_LIMIT_PARAMETER", "max_output_tokens")
    monkeypatch.setenv("RSI_AGENT_HEALTH_PATH", "/custom-models")
    monkeypatch.delenv("RSI_AGENT_API_KEY_ENV", raising=False)
    monkeypatch.delenv("RSI_AGENT_RUNTIME_CONFIG", raising=False)
    if configured:
        monkeypatch.setenv("RSI_AGENT_RUNTIME_CONFIG", json.dumps({"agent_driver": selected.to_dict()}))
        # Explicit startup choices win even when compatibility aliases conflict.
        monkeypatch.setenv("RSI_AGENT_API_PROTOCOL", "chat_completions")
        monkeypatch.setenv("RSI_AGENT_OUTPUT_LIMIT_PARAMETER", "max_tokens")
    # A start that raises is a startup failure the runner reports, not an escape.
    assert _run_harness(SimpleNamespace(harness="dsh"), tmp_path) == 2
    assert seen["agent_driver"] == selected.to_dict()

def test_codex_model_turn_end_degrades_when_done(tmp_path: Path, monkeypatch):
    """Post-DONE NewAPI model-turn 400 → ok + residual (not fake lease success)."""
    from subprocess import CompletedProcess
    from multivac_rsi.runner.engines import CodexHarness

    monkeypatch.setenv("RSI_CODEX_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("RSI_CODEX_BASE_URL", "http://example.test/v1")
    err = (
        'ERROR: {"error":{"message":"Requests ending with a model turn are not supported. '
        '(request id: test)","type":"upstream_error","code":400}}\n'
        "tokens used\n109230\n"
    )
    out = tmp_path / ".rsi-last-message.txt"

    def fake_invoke(self, argv, *, timeout_s=None, stdin_text=None, use_pty=None):
        out.write_text("lease release lease-abc\nDONE\n", encoding="utf-8")
        return CompletedProcess(argv, 1, stdout="done body", stderr=err)

    monkeypatch.setattr(CodexHarness, "resolve_binary", lambda self: "/usr/bin/codex")
    monkeypatch.setattr(CodexHarness, "invoke", fake_invoke)
    h = CodexHarness()
    h.start(workdir=tmp_path, config={})
    r = h.run_turn("do lease")
    assert r.status == "ok"
    assert r.error and "residual" in r.error
    assert r.messages[-1].meta.get("codex_turn_end_residual") == "model_turn_400_after_done"


def test_codex_model_turn_end_stays_error_without_done(tmp_path: Path, monkeypatch):
    from subprocess import CompletedProcess
    from multivac_rsi.runner.engines import CodexHarness

    monkeypatch.setenv("RSI_CODEX_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("RSI_CODEX_BASE_URL", "http://example.test/v1")
    err = "Requests ending with a model turn are not supported"

    def fake_invoke(self, argv, *, timeout_s=None, stdin_text=None, use_pty=None):
        return CompletedProcess(argv, 1, stdout="still planning", stderr=err)

    monkeypatch.setattr(CodexHarness, "resolve_binary", lambda self: "/usr/bin/codex")
    monkeypatch.setattr(CodexHarness, "invoke", fake_invoke)
    h = CodexHarness()
    h.start(workdir=tmp_path, config={})
    r = h.run_turn("do lease")
    assert r.status == "error"


@pytest.mark.parametrize("engine", ["opencode", "pi"])
def test_gateway_engine_requires_a_configured_model(tmp_path: Path, monkeypatch, engine):
    from multivac_rsi.runner.engines import OpenCodeHarness, PiHarness
    cls = OpenCodeHarness if engine == "opencode" else PiHarness
    for name in ("RSI_OPENCODE_MODEL", "RSI_PI_MODEL", "OPENAI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://gateway.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cls, "resolve_binary", lambda self: "/bin/" + engine)
    monkeypatch.setattr(cls, "invoke", lambda *a, **k: pytest.fail("no engine without a configured model"))
    h = cls()
    h.start(workdir=tmp_path, config={})
    result = h.run_turn("do it")
    assert result.status == "error" and "MODEL" in result.error


def test_runner_admits_a_proprietary_harness_only_when_the_run_accepts_it(tmp_path: Path, monkeypatch, capsys):
    import argparse
    from multivac_rsi.runner import main as runner_main

    class Accepted(Exception):
        pass

    harness = load_harness("claude-code")
    assert harness.capabilities().open_source is False
    monkeypatch.setattr(runner_main, "load_harness", lambda name: harness)
    def start(**kwargs):
        raise Accepted
    monkeypatch.setattr(harness, "start", start)
    args = argparse.Namespace(harness="claude-code", prompt=None, session_id="t")
    monkeypatch.delenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", raising=False)
    assert runner_main._run_harness(args, tmp_path) == 2
    assert "harness not open source" in capsys.readouterr().err
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "codex, claude-code")
    # Accepted: the runner went on to start the harness (whose start here raises).
    assert runner_main._run_harness(args, tmp_path) == 2
    assert "harness_start_error" in capsys.readouterr().out


def test_claude_code_reads_the_harness_profile_and_its_updates(tmp_path: Path, monkeypatch):
    import subprocess
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "claude-code")
    harness = load_harness("claude-code")
    profile = tmp_path / "harness/claude-code/profile"
    (profile / "skills").mkdir(parents=True)
    (profile / "AGENTS.md").write_text("# rules v1\n")
    (profile / "skills/Check_Answers.md").write_text("# Verify every answer twice\nsteps\n")
    (profile / "skills/tagged.md").write_text("---\nname: tagged\ndescription: kept as written\n---\nbody\n")
    harness.start(workdir=tmp_path, config={})
    config = tmp_path / ".home/.claude"
    assert (config / "CLAUDE.md").read_text() == "# rules v1\n"
    assert (config / "skills/check-answers/SKILL.md").read_text() == (
        '---\nname: check-answers\ndescription: "Verify every answer twice"\n---\n\n# Verify every answer twice\nsteps\n')
    assert (config / "skills/tagged/SKILL.md").read_text().startswith("---\nname: tagged\n")
    (config / "skills/own").mkdir()  # a skill the Agent made itself stays
    # A layer above replaces the profile between turns; the next turn reads the new one.
    (profile / "AGENTS.md").write_text("# rules v2\n")
    (profile / "skills/Check_Answers.md").unlink()
    monkeypatch.setattr(type(harness), "resolve_binary", lambda self: "/bin/claude")
    monkeypatch.setattr(harness, "invoke", lambda argv, **k: subprocess.CompletedProcess(argv, 0, '{"result": "done"}', ""))
    harness.run_turn("continue", session_id="s")
    assert (config / "CLAUDE.md").read_text() == "# rules v2\n"
    assert sorted(path.name for path in (config / "skills").iterdir()) == ["own", "tagged"]


def test_claude_code_passes_the_prompt_on_stdin_not_in_argv(tmp_path: Path, monkeypatch):
    """The Agent kills processes by command line; its own must not carry the prompt."""
    import subprocess
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "claude-code")
    harness = load_harness("claude-code")
    (tmp_path / "harness/claude-code/profile").mkdir(parents=True)
    harness.start(workdir=tmp_path, config={})
    seen = {}

    def invoke(argv, **kwargs):
        seen.update(argv=argv, kwargs=kwargs)
        return subprocess.CompletedProcess(argv, 0, '{"result": "done"}', "")

    monkeypatch.setattr(type(harness), "resolve_binary", lambda self: "/bin/claude")
    monkeypatch.setattr(harness, "invoke", invoke)
    prompt = "run sh solver/run.sh then clean up anything matching run.sh"
    assert harness.run_turn(prompt, session_id="s").status == "ok"
    assert prompt not in seen["argv"] and not any(prompt in word for word in seen["argv"])
    assert seen["kwargs"]["stdin_text"] == prompt


def test_claude_code_falls_back_to_an_argv_prompt_when_stdin_is_unsupported(tmp_path: Path, monkeypatch):
    """A CLI build that wants the prompt as an argument still gets its turn."""
    import subprocess
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "claude-code")
    harness = load_harness("claude-code")
    (tmp_path / "harness/claude-code/profile").mkdir(parents=True)
    harness.start(workdir=tmp_path, config={})
    calls = []

    def invoke(argv, **kwargs):
        calls.append((argv, kwargs.get("stdin_text")))
        if len(calls) == 1:
            return subprocess.CompletedProcess(argv, 1, "", "Error: Input must be provided either through "
                                               "stdin or as a prompt argument when using --print")
        return subprocess.CompletedProcess(argv, 0, '{"result": "done"}', "")

    monkeypatch.setattr(type(harness), "resolve_binary", lambda self: "/bin/claude")
    monkeypatch.setattr(harness, "invoke", invoke)
    assert harness.run_turn("go", session_id="s").status == "ok"
    assert [stdin for _, stdin in calls] == ["go", None]
    assert calls[1][0][-2:] == ["--", "go"]


def test_claude_code_reports_a_model_refusal_as_a_provider_refusal(tmp_path: Path, monkeypatch):
    import json
    import subprocess
    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "claude-code")
    monkeypatch.setenv("RSI_AGENT_MODEL", "m")
    monkeypatch.setenv("RSI_AGENT_BASE_URL", "http://proxy/v1")
    harness = load_harness("claude-code")
    harness.start(workdir=tmp_path, config={})
    transcript = tmp_path / ".home/.claude/projects/p" / f"{harness._session_uuid('s')}.jsonl"
    transcript.parent.mkdir(parents=True)
    # A refusal from an earlier turn is not this turn's.
    transcript.write_text(json.dumps({"type": "assistant", "message": {"stop_reason": "refusal"}}) + "\n")
    replies = iter([
        {"type": "assistant", "message": {"stop_reason": "end_turn"}},
        {"type": "assistant", "isApiErrorMessage": True, "message": {"stop_reason": "refusal"}},
    ])

    def invoke(argv, **kwargs):
        with transcript.open("a") as stream:
            stream.write(json.dumps(next(replies)) + "\n")
        return subprocess.CompletedProcess(argv, 0, json.dumps({"is_error": True, "result": "API Error: flagged"}), "")

    monkeypatch.setattr(type(harness), "resolve_binary", lambda self: "/bin/claude")
    monkeypatch.setattr(harness, "invoke", invoke)
    first = harness.run_turn("go", session_id="s")
    assert first.status == "error" and first.error_kind is None
    second = harness.run_turn("continue", session_id="s")
    assert second.status == "error" and second.error_kind == "provider_refusal"


def test_codex_reads_the_harness_profile_resumes_its_session_and_exports_it(tmp_path: Path, monkeypatch):
    import json
    import subprocess
    monkeypatch.setenv("RSI_CODEX_COMPUTE_HINT", "0")
    monkeypatch.setenv("RSI_CODEX_RESUME", "1")
    monkeypatch.setenv("RSI_DRIVER_PROXY_SCOPE_ID", "a" * 32)
    profile = tmp_path / "harness/codex/profile"
    (profile / "skills").mkdir(parents=True)
    (profile / "AGENTS.md").write_text("# research rules\n")
    (profile / "skills/check.md").write_text("# Check answers\n")
    # This build ships no code-mode host, which its bundled entry for the model requires.
    binary = tmp_path / "bin/codex"
    binary.parent.mkdir()
    catalog = {"models": [{"slug": "gpt-x", "tool_mode": "code_mode_only"}, {"slug": "gpt-y", "tool_mode": "code_mode_only"}]}
    binary.write_text("#!/bin/sh\necho '" + json.dumps(catalog) + "'\n")
    binary.chmod(0o755)
    harness = load_harness("codex")
    monkeypatch.setattr(type(harness), "resolve_binary", lambda self: str(binary))
    harness.start(workdir=tmp_path, config={"agent_driver": {
        "kind": "openai_compatible", "base_url": "http://proxy/v1", "model": "gpt-x",
        "api_protocol": "responses", "output_limit_parameter": "max_output_tokens"}})
    home = tmp_path / ".codex"
    assert not (tmp_path / "AGENTS.md").exists()  # no compute-smoke notes in a research run
    assert (home / "AGENTS.md").read_text() == "# research rules\n"
    assert (home / "skills/check/SKILL.md").read_text().startswith("---\nname: check\n")
    calls = []
    monkeypatch.setenv("RSI_CODEX_STREAM_MAX_RETRIES", "12")
    broken = ("ERROR: Reconnecting... 12/12\n"
              "ERROR: stream disconnected before completion: stream closed before response.completed\n")
    results = iter([(0, ""), (0, ""), (1, "unexpected status 402: budget_exhausted scope=" + "a" * 32), (1, broken)])

    def invoke(argv, **kwargs):
        calls.append(argv)
        rollout = home / "sessions/2026/10/26/rollout-1.jsonl"
        rollout.parent.mkdir(parents=True, exist_ok=True)
        rollout.write_text("{}\n")
        code, stderr = next(results)
        return subprocess.CompletedProcess(argv, code, "", stderr)

    monkeypatch.setattr(harness, "invoke", invoke)
    assert harness.run_turn("go", session_id="s").status == "ok"
    assert harness.run_turn("next", session_id="s").status == "ok"
    assert "resume" not in calls[0] and calls[1][3:7] == ["exec", "resume", "--last", "--skip-git-repo-check"]
    assert 'sandbox_mode="workspace-write"' in calls[1]
    config = (home / "config.toml").read_text()
    assert 'model = "gpt-x"' in config and 'base_url = "http://proxy/v1"' in config
    assert 'web_search = "disabled"' in config and "image_generation = false" in config
    assert "stream_max_retries = 12" in config and "request_max_retries" not in config
    assert f'model_catalog_json = "{home / "model_catalog.json"}"' in config
    assert [m["tool_mode"] for m in json.loads((home / "model_catalog.json").read_text())["models"]] == [None, "code_mode_only"]
    assert [source.label for source in harness.trace_sources("s")] == ["native/rollout-1.jsonl"]
    assert harness.run_turn("again", session_id="s").error_kind == "budget_exhausted"
    assert harness.run_turn("again", session_id="s").error_kind == "driver_upstream_failed"


def test_an_engine_keeps_the_prompt_off_the_command_line():
    """A prompt in argv is readable from /proc by everything in the sandbox.

    A tasr26 turn killed itself that way: the Agent swept /proc for command lines
    matching the task's own run.sh, and its harness argv carried the task prompt.
    OpenCode and Pi kept theirs there because invoke() could not allocate a PTY
    and feed stdin at once; it can now, so no shipped engine has an excuse.
    """
    from multivac_rsi.runner import engines
    from multivac_rsi.runner.cli_glue import CliHarnessGlue

    classes = [value for value in vars(engines).values()
               if isinstance(value, type) and issubclass(value, CliHarnessGlue)
               and value is not CliHarnessGlue and getattr(value, "engine_id", "")]
    assert len(classes) >= 5, [c.__name__ for c in classes]
    for cls in classes:
        mode = cls.prompt_delivery
        assert mode in {"stdin", "sdk"}, (cls.engine_id, mode)


# One configuration shape for every harness -------------------------------------

#: Every harness the platform adapts.  The declaration is what makes one run
#: config mean one thing for all five, so the two that write no gateway file
#: belong to it exactly as much as the three that do.
HARNESSES = ("codex", "opencode", "pi", "dsh", "claude-code")


def harness(name):
    from multivac_rsi.runner.engines import ENGINE_CLASSES
    return ENGINE_CLASSES[name]()


def test_the_declaration_covers_every_engine_the_platform_adapts():
    """A new engine that skips it would quietly read its own names again.

    Read off the module rather than the registry, which a test double joins.
    """
    from multivac_rsi.runner import engines
    from multivac_rsi.runner.cli_glue import CliHarnessGlue
    adapted = {value.engine_id for value in vars(engines).values()
               if isinstance(value, type) and issubclass(value, CliHarnessGlue)
               and value is not CliHarnessGlue and getattr(value, "engine_id", "")}
    assert adapted == set(HARNESSES)


@pytest.mark.parametrize("name", HARNESSES)
def test_a_run_config_outranks_the_worker_environment_for_every_harness(name, monkeypatch):
    """A run config that selects a model must reach the harness, whichever it is.

    Codex consulted the configured driver and OpenCode and Pi did not, so one
    run config produced a different gateway for different harnesses; DSH and
    Claude Code read their own names in their own order and were outside the
    declaration altogether.  The precedence has to hold across names too: a
    worker image still carrying a harness-specific name from an earlier run
    must not outrank the model this run selected, which is what the loops used
    to do while the docstring promised the opposite.
    """
    engine = harness(name)
    for setting in ("base_url", "model"):
        names = engine.driver_settings[setting]
        monkeypatch.setenv(names[0], "from-the-worker-environment")
        engine._agent_driver_env[names[-1]] = "from-the-run-config"
    assert engine.driver_setting("base_url") == "from-the-run-config"
    assert engine.driver_setting("model") == "from-the-run-config"


@pytest.mark.parametrize("name", HARNESSES)
def test_a_harness_specific_name_outranks_the_shared_one_within_one_source(name, monkeypatch):
    """OpenCode read OPENAI_BASE_URL before its own key, the reverse of the others."""
    engine = harness(name)
    names = engine.driver_settings["base_url"]
    if len(names) < 2:
        pytest.skip(f"{name} declares one name for its gateway endpoint")
    monkeypatch.setenv(names[-1], "http://shared")
    monkeypatch.setenv(names[0], "http://specific")
    assert engine.driver_setting("base_url") == "http://specific"


@pytest.mark.parametrize("name", HARNESSES)
def test_every_harness_declares_the_whole_gateway_so_none_is_half_configured(name):
    engine = harness(name)
    declared = set(engine.driver_settings)
    # The three every gateway needs.  A provider is declared by the four CLIs
    # that name one, an api_protocol by the three that read a wire dialect, an
    # output_limit_parameter by the two whose output allowance the run has to
    # reach -- Pi, which picks the field name itself and whose own default is
    # the field the metered driver refuses, and OpenCode, which can only ask
    # by one name and so refuses any other -- and nothing else is a gateway
    # setting.
    assert {"base_url", "model", "api_key"} <= declared
    assert declared <= {"base_url", "model", "api_key", "provider", "api_protocol",
                        "output_limit_parameter"}
    # Each setting names at least one environment variable, most specific first.
    assert all(names for names in engine.driver_settings.values())
    # What a run must supply, and what it may leave out, both come from the
    # declaration rather than from where an engine happens to check.
    assert "model" in engine.driver_required
    assert set(engine.driver_required) <= declared
    assert set(engine.driver_defaults) <= declared


@pytest.mark.parametrize("name", HARNESSES)
def test_every_harness_reports_a_model_a_run_did_not_select_the_same_way(name, monkeypatch):
    """One mistake used to have five answers.

    OpenCode and Pi each raised their own wording, Codex wrote a profile with
    no model line in it and let the CLI pick, DSH left the model to its SDK's
    default, and Claude Code named two settings in one message.
    """
    engine = harness(name)
    for names in engine.driver_settings.values():
        for key in names:
            monkeypatch.delenv(key, raising=False)
    engine._agent_driver_env = {engine.driver_settings["base_url"][-1]: "http://gateway.test/v1"}
    with pytest.raises(ValueError) as raised:
        engine.gateway()
    assert str(raised.value).startswith(f"{name} has no gateway model:")
    assert engine.driver_settings["model"][0] in str(raised.value)


def test_a_harness_with_no_configured_endpoint_requires_nothing_of_a_run(tmp_path: Path, monkeypatch):
    """There is no gateway to half-configure when no endpoint names one.

    DSH against its own builtin DeepSeek provider, and Codex or OpenCode on
    their own authentication, are configurations in their own right, so the
    check belongs where an engine takes a gateway into use and not to every
    turn. Requiring it of every turn broke eight DSH tests that configure no
    endpoint at all, which is how the rule came to be written this way.
    """
    import sys
    import types
    from multivac_rsi.runner.engines import DshHarness

    captured = {}

    class FakeHarness:
        def __init__(self, **kwargs):
            captured.update(kwargs)
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def run(self, prompt, session_id=None):
            class R:
                final_response = "PONG"
                finish_reason = "stop"
            return R()

    module = types.ModuleType("deepseek_harness")
    module.DeepSeekHarness = FakeHarness
    monkeypatch.setitem(sys.modules, "deepseek_harness", module)
    for names in DshHarness.driver_settings.values():
        for key in names:
            monkeypatch.delenv(key, raising=False)
    engine = DshHarness()
    engine.start(workdir=tmp_path, config={})
    assert engine.run_turn("hi").status == "ok"
    # No endpoint, so no model was demanded and none was invented either.
    assert "model" not in captured and "base_url" not in captured
    assert "model" in engine.driver_required


@pytest.mark.parametrize("name", HARNESSES)
def test_a_harness_that_writes_a_gateway_file_says_where_it_goes(name):
    """And one that does not says so, rather than leaving the question open.

    DSH hands the gateway to its SDK as call arguments and a content-addressed
    patch, and Claude Code exports it as environment; both still declare their
    settings and what a run must supply.
    """
    engine = harness(name)
    engine._workdir = Path("/tmp/not-read-by-this-test")
    if "gateway_config_path" not in vars(type(engine)):
        assert name in {"dsh", "claude-code"}
        with pytest.raises(NotImplementedError, match="configures no gateway file"):
            engine.gateway_config_path()
        return
    assert engine.gateway_config_path().name


def test_a_setting_nothing_names_is_empty_rather_than_a_stale_value(monkeypatch):
    engine = harness("codex")
    for name in ("RSI_CODEX_BASE_URL", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    assert engine.driver_setting("base_url") == ""
    assert engine.driver_setting("nothing_declares_this") == ""


def test_opencode_asks_for_the_model_its_own_document_configures(tmp_path: Path, monkeypatch):
    """The document took the run config's model and ``-m`` the environment's.

    So a run could configure one model and request another, which OpenCode
    answers with an unknown-model error naming a model the run never chose.
    """
    import json
    from multivac_rsi.runner.engines import OpenCodeHarness

    calls = []

    def fake_invoke(self, argv, *, timeout_s=None, stdin_text=None, use_pty=None):
        calls.append(list(argv))
        class P:
            returncode = 0
            stdout = "ok"
            stderr = ""
        return P()

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("RSI_OPENCODE_MODEL", "left-over-from-an-earlier-run")
    monkeypatch.setenv("RSI_TEST_DRIVER_KEY", "fixture-key")
    monkeypatch.setattr(OpenCodeHarness, "resolve_binary", lambda self: "/bin/opencode")
    monkeypatch.setattr(OpenCodeHarness, "invoke", fake_invoke)
    engine = OpenCodeHarness()
    engine.start(workdir=tmp_path, config={"agent_driver": {
        "kind": "openai_compatible", "base_url": "http://gateway.test/v1",
        "model": "the-model-this-run-selected", "api_key_env": "RSI_TEST_DRIVER_KEY"}})
    assert engine.run_turn("go").status == "ok"
    assert "-m" in calls[0]
    assert calls[0][calls[0].index("-m") + 1] == "newapi/the-model-this-run-selected"
    written = json.loads(engine.gateway_config_path().read_text(encoding="utf-8"))
    assert list(written["provider"]["newapi"]["models"]) == ["the-model-this-run-selected"]
    # The credential is named, never written.
    assert written["provider"]["newapi"]["options"]["apiKey"] == "{env:OPENAI_API_KEY}"
    assert "fixture-key" not in engine.gateway_config_path().read_text(encoding="utf-8")


def _opencode_gateway(monkeypatch, tmp_path, **env):
    """A started OpenCode adapter with a configured gateway, and nothing running."""
    from multivac_rsi.runner.engines import OpenCodeHarness

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("RSI_OPENCODE_BASE_URL", "http://gateway.test/v1")
    monkeypatch.setenv("RSI_OPENCODE_MODEL", "newapi/gemini-3.8-flash")
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder-not-a-credential")
    monkeypatch.delenv("RSI_AGENT_OUTPUT_LIMIT_PARAMETER", raising=False)
    for name in ("DSH_MAX_TOKENS", "RSI_PI_MAX_TOKENS", "RSI_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    engine = OpenCodeHarness()
    engine.start(workdir=tmp_path, config={})
    return engine


def test_opencode_asks_for_the_allowance_the_run_configured(tmp_path: Path, monkeypatch):
    """It was not sending no allowance -- it was sending OpenCode's own 32000.

    ``ProviderTransform.maxOutputTokens`` is ``Math.min(model.limit.output,
    outputTokenMax) || outputTokenMax`` and reaches the wire as ``max_tokens``,
    so with nothing configured the ``0`` a config-only provider merges to fell
    through to the built-in ``OUTPUT_TOKEN_MAX`` -- a number no run chose, and
    one a bound declared below it refuses outright.  The ceiling is the lever
    that has no second effect: the per-model ``limit`` is the slot the
    models.dev catalogue fills and needs a ``context`` beside it.
    """
    engine = _opencode_gateway(monkeypatch, tmp_path, RSI_MAX_TOKENS="65536")
    assert engine._engine_env()["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"] == "65536"
    model = engine.gateway_document().body["provider"]["newapi"]["models"]["gemini-3.8-flash"]
    assert "limit" not in model, "a written limit would also rewrite the context window"


def test_opencode_takes_the_platform_allowance_when_a_run_names_none(tmp_path: Path, monkeypatch):
    from multivac_rsi.generation_limits import DEFAULT_MAX_TOKENS

    engine = _opencode_gateway(monkeypatch, tmp_path)
    # Larger than OpenCode's own ceiling, which is the whole reason the
    # ceiling has to be named at all.
    assert DEFAULT_MAX_TOKENS > 32_000
    assert engine._engine_env()["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"] == str(DEFAULT_MAX_TOKENS)


def test_opencode_names_the_same_allowance_the_metered_driver_counts(tmp_path: Path, monkeypatch):
    """The two halves agree: what OpenCode asks for, and what the bound admits."""
    from multivac_rsi.declared_driver_bounds import _CHAT_FIELDS
    from multivac_rsi.runner.engines import OUTPUT_LIMIT_FIELD

    engine = _opencode_gateway(monkeypatch, tmp_path, RSI_MAX_TOKENS="4096")
    assert OUTPUT_LIMIT_FIELD in _CHAT_FIELDS
    assert engine.driver_setting("output_limit_parameter") == OUTPUT_LIMIT_FIELD
    assert engine._engine_env()["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"] == "4096"


def test_opencode_refuses_an_allowance_field_it_cannot_send(tmp_path: Path, monkeypatch):
    """The field name is not configurable in this build, so it is refused by name.

    ``@ai-sdk/openai-compatible`` serializes ``maxOutputTokens`` as
    ``max_tokens`` and carries no ``max_completion_tokens`` at all, and
    ``opencode-ai@1.18.31``'s provider configuration schema has no field
    selector -- the ``compatibility.maxTokensField`` key belongs to a later
    schema.  So a run that configures the other field has selected a harness
    that cannot satisfy its own metered driver, and this says so instead of
    writing a document OpenCode would ignore.
    """
    from multivac_rsi.runner.engines import OUTPUT_LIMIT_FIELD

    assert OUTPUT_LIMIT_FIELD == "max_tokens"
    engine = _opencode_gateway(monkeypatch, tmp_path,
                               RSI_AGENT_OUTPUT_LIMIT_PARAMETER="max_completion_tokens")
    with pytest.raises(ValueError) as raised:
        engine.gateway_document()
    assert "max_completion_tokens" in str(raised.value)
    assert "max_tokens" in str(raised.value)
    # The configured field is what the run asked for; the engine does not
    # quietly rewrite the driver's own declaration to the one it can send.
    assert engine.driver_setting("output_limit_parameter") == "max_completion_tokens"


@pytest.mark.parametrize("name", ["opencode", "pi"])
def test_the_pty_engines_type_the_proxys_scoped_refusal(name, tmp_path: Path, monkeypatch):
    """A proxy refusal reached these two as plain text and nothing else.

    DSH, Codex and Claude Code classified it; OpenCode and Pi did not, so the
    loop could not tell a budget stop from an upstream failure it may retry.
    Pi had been recorded as already doing this -- it had not.
    """
    import subprocess

    scope = "ab" * 16
    engine = harness(name)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("RSI_DRIVER_PROXY_SCOPE_ID", scope)
    for key in ("RSI_OPENCODE_BASE_URL", "RSI_PI_BASE_URL", "OPENAI_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(engine.driver_settings["model"][0], "gemini-3.8-flash")
    monkeypatch.setattr(type(engine), "resolve_binary", lambda self: f"/bin/{name}")
    # Under a PTY both streams arrive on stdout, which is where the proxy's
    # line is and why stdout has to be read for it.
    refusal = f"stream error: budget_exhausted scope={scope}\n"
    monkeypatch.setattr(type(engine), "invoke",
                        lambda self, argv, **kw: subprocess.CompletedProcess(argv, 1, refusal, ""))
    engine.start(workdir=tmp_path, config={})
    turn = engine.run_turn("go")
    assert turn.status == "error"
    assert turn.error_kind == "budget_exhausted"

    # Another scope's refusal is not this run's, and an untyped failure stays
    # untyped rather than being guessed at.
    monkeypatch.setenv("RSI_DRIVER_PROXY_SCOPE_ID", "cd" * 16)
    assert engine.run_turn("go").error_kind is None
    monkeypatch.setattr(type(engine), "invoke",
                        lambda self, argv, **kw: subprocess.CompletedProcess(argv, 1, "exit\n", ""))
    monkeypatch.setenv("RSI_DRIVER_PROXY_SCOPE_ID", scope)
    assert engine.run_turn("go").error_kind is None


def test_dsh_takes_the_shared_gateway_names_like_the_other_four(tmp_path: Path, monkeypatch):
    """DSH read a chain of its own, and DSH_MODEL alone.

    A fragment naming only the shared OPENAI_MODEL reached three harnesses and
    not this one, which then ran on whatever model its SDK defaults to.
    """
    import sys
    import types
    from multivac_rsi.runner.engines import DshHarness

    captured = {}

    class FakeHarness:
        def __init__(self, **kwargs):
            captured.update(kwargs)
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def run(self, prompt, session_id=None):
            class R:
                final_response = "PONG"
                finish_reason = "stop"
            return R()

    mod = types.ModuleType("deepseek_harness")
    mod.DeepSeekHarness = FakeHarness
    monkeypatch.setitem(sys.modules, "deepseek_harness", mod)
    for name in ("DSH_MODEL", "DSH_BASE_URL", "DEEPSEEK_BASE_URL", "DSH_API_KEY",
                 "DEEPSEEK_API_KEY", "DSH_PROVIDER", "RSI_DSH_REASONING_EFFORT",
                 "RSI_DSH_CONTEXT_WINDOW"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_MODEL", "the-shared-name-only")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://gateway.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    engine = DshHarness()
    engine.start(workdir=tmp_path, config={})
    assert engine.run_turn("hi").status == "ok"
    assert captured.get("model") == "the-shared-name-only"
    assert captured.get("base_url") == "http://gateway.test/v1"


def test_claude_code_points_every_model_alias_at_the_configured_model(tmp_path: Path, monkeypatch):
    """The CLI picks a model per role -- main, background, subagents -- and the
    Host proxy accepts only the one the run configured, so every alias is that
    model.  A declared list of names, so adding one is not a new code path."""
    from multivac_rsi.runner.engines import ClaudeCodeHarness

    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "claude-code")
    monkeypatch.setenv("RSI_AGENT_BASE_URL", "http://gateway.test/v1")
    monkeypatch.setenv("RSI_AGENT_MODEL", "the-configured-model")
    monkeypatch.setenv("RSI_AGENT_API_PROTOCOL", "messages")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    engine = ClaudeCodeHarness()
    engine.start(workdir=tmp_path, config={})
    env = engine._engine_env()
    assert len(engine.model_aliases) == 6
    assert {env[alias] for alias in engine.model_aliases} == {"the-configured-model"}
    assert env["ANTHROPIC_AUTH_TOKEN"] == "fixture-key"
    # The CLI must not find a second credential and prefer it over the scoped one.
    assert "ANTHROPIC_API_KEY" not in env


def test_claude_code_refuses_a_driver_that_does_not_speak_its_protocol(tmp_path: Path, monkeypatch):
    """The protocol had three different defaults for one setting: this engine
    read it as messages when unset, Pi and DSH as chat completions.  Declared
    per engine now, so the difference is visible instead of being three
    ``.get`` calls apart."""
    from multivac_rsi.runner.engines import ClaudeCodeHarness

    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "claude-code")
    monkeypatch.setenv("RSI_AGENT_BASE_URL", "http://gateway.test/v1")
    monkeypatch.setenv("RSI_AGENT_MODEL", "m")
    monkeypatch.setenv("RSI_AGENT_API_PROTOCOL", "chat_completions")
    engine = ClaudeCodeHarness()
    engine.start(workdir=tmp_path, config={})
    with pytest.raises(ValueError, match="api_protocol=messages"):
        engine._engine_env()
    assert harness("claude-code").driver_defaults["api_protocol"] == "messages"
    assert harness("pi").driver_defaults["api_protocol"] == "chat_completions"


def test_a_malformed_harness_settings_value_is_reported_as_a_configuration_error():
    """A quoteless settings value must not read as an engine defect.

    ac001-val-ai4ai-single-20261105b died seconds after start with a bare
    json.decoder.JSONDecodeError whose traceback named json/decoder.py. The
    value had lost its quotes in transit, so the fault was in the run's own
    configuration; nothing in the failure said which setting to look at.
    """
    import os
    import pytest
    from multivac_rsi.runner.engines import ClaudeCodeHarness
    previous = os.environ.get("RSI_HARNESS_SETTINGS")
    os.environ["RSI_HARNESS_SETTINGS"] = "{skipWebFetchPreflight:true}"
    try:
        with pytest.raises(ValueError, match="RSI_HARNESS_SETTINGS is not valid JSON"):
            ClaudeCodeHarness()._write_settings()
    finally:
        if previous is None:
            os.environ.pop("RSI_HARNESS_SETTINGS", None)
        else:
            os.environ["RSI_HARNESS_SETTINGS"] = previous


def test_codex_continues_one_session_across_turns_by_default(tmp_path: Path, monkeypatch):
    """v02acc-b3-20261111a: without RSI_CODEX_RESUME every turn was --ephemeral, so the
    continuation retry reached a model with no memory of the task (continuation_missing)."""
    from multivac_rsi.runner.engines import CodexHarness

    monkeypatch.delenv("RSI_CODEX_RESUME", raising=False)
    monkeypatch.setenv("RSI_CODEX_COMPUTE_HINT", "0")
    monkeypatch.setenv("RSI_CODEX_MODEL", "deepseek-v4.1-flash")
    monkeypatch.setenv("RSI_CODEX_BASE_URL", "http://proxy.test/v1")
    calls = []

    def fake_invoke(self, argv, *, timeout_s=None, stdin_text=None, use_pty=None):
        calls.append(list(argv))
        class P:
            returncode = 0
            stdout = "ok"
            stderr = ""
        return P()

    monkeypatch.setattr(CodexHarness, "resolve_binary", lambda self: "/bin/codex")
    monkeypatch.setattr(CodexHarness, "invoke", fake_invoke)
    harness = CodexHarness()
    harness.start(workdir=tmp_path, config={})
    assert harness.run_turn("first", session_id="s").status == "ok"
    assert harness.run_turn("continue", session_id="s").status == "ok"
    assert "--ephemeral" not in calls[0]
    assert "resume" in calls[1] and "--last" in calls[1]
    monkeypatch.setenv("RSI_CODEX_RESUME", "0")
    calls.clear()
    (tmp_path / "w2").mkdir()
    other = CodexHarness()
    other.start(workdir=tmp_path / "w2", config={})
    other.run_turn("first", session_id="s")
    other.run_turn("continue", session_id="s")
    assert "--ephemeral" in calls[0] and "resume" not in calls[1]


# ------------------------------------ one engine's allowance knob is only its own
def test_an_allowance_in_another_engines_namespace_is_not_read(monkeypatch):
    """`DSH_MAX_TOKENS` was read first whichever engine ran, and `RSI_PI_MAX_TOKENS` next.

    Options for each engine live in its own namespace and an engine reads only
    its own -- except here. A run that set DSH's allowance and then selected
    Codex, OpenCode, Pi or claude-code had that engine's allowance decided by a
    knob belonging to a different engine, with nothing saying so.
    """
    from multivac_rsi.generation_limits import DEFAULT_MAX_TOKENS, resolve_max_tokens

    # The behaviour first, and in the signature callers already use: with no
    # engine named anywhere, DSH's knob decided the allowance regardless.
    assert resolve_max_tokens(env={"DSH_MAX_TOKENS": "4096", "RSI_MAX_TOKENS": "65536"}) == 65_536

    both = {"DSH_MAX_TOKENS": "4096", "RSI_PI_MAX_TOKENS": "8192", "RSI_MAX_TOKENS": "65536"}
    for engine in ("codex", "opencode", "claude-code"):
        assert resolve_max_tokens(env=both, harness=engine) == 65_536
    # Each engine's own name still wins, for that engine only.
    assert resolve_max_tokens(env=both, harness="dsh") == 4096
    assert resolve_max_tokens(env=both, harness="pi") == 8192

    # Named nowhere: no engine namespace is read, which is the reading that
    # cannot carry one engine's knob into another's session.
    assert resolve_max_tokens(env={"DSH_MAX_TOKENS": "4096"}) == DEFAULT_MAX_TOKENS
    assert resolve_max_tokens(env={"RSI_PI_MAX_TOKENS": "4096"}) == DEFAULT_MAX_TOKENS


def test_the_selected_engine_is_read_from_the_environment_when_a_caller_says_nothing(monkeypatch):
    """``runner.main`` takes ``--harness`` defaulting to RSI_HARNESS, and the images set it."""
    from multivac_rsi.generation_limits import HARNESS_ENV, resolve_max_tokens

    env = {HARNESS_ENV: "dsh", "DSH_MAX_TOKENS": "4096", "RSI_MAX_TOKENS": "65536"}
    assert resolve_max_tokens(env=env) == 4096
    assert resolve_max_tokens(env={**env, HARNESS_ENV: "Codex"}) == 65_536   # case and all
    # An explicit name wins over the environment, so a call site can be exact.
    assert resolve_max_tokens(env=env, harness="codex") == 65_536

    monkeypatch.setenv(HARNESS_ENV, "pi")
    monkeypatch.setenv("RSI_PI_MAX_TOKENS", "2048")
    monkeypatch.setenv("RSI_MAX_TOKENS", "65536")
    monkeypatch.setenv("DSH_MAX_TOKENS", "4096")
    assert resolve_max_tokens() == 2048                                      # os.environ
    assert resolve_max_tokens(harness="dsh") == 4096


def test_every_engine_with_its_own_allowance_name_is_a_registered_engine():
    """The table names engines, so a name that is not one reads nothing for ever."""
    from multivac_rsi.generation_limits import ENGINE_ALLOWANCE_ENV
    from multivac_rsi.harness_engine import harness_engines

    registered = set(harness_engines())
    assert set(ENGINE_ALLOWANCE_ENV) <= registered, sorted(set(ENGINE_ALLOWANCE_ENV) - registered)
    # And each name belongs to the namespace of the engine it is filed under.
    for engine, name in sorted(ENGINE_ALLOWANCE_ENV.items()):
        prefixes = harness_engines()[engine].option_prefixes
        assert any(name.startswith(prefix) for prefix in prefixes), (engine, name, prefixes)


# ----------------------------- each engine names itself where it reads an allowance
def test_every_engine_that_reads_an_allowance_names_itself_when_it_does():
    """Leaving it to RSI_HARNESS makes the reading depend on what the image set.

    The universe is the registry, not a list of engines recalled here: every
    registered engine class is walked for calls to `resolve_max_tokens`, and
    each call must name an engine. Naming it with `self.engine_id` is what
    makes the name the registered one rather than a second copy of it, so a
    literal is refused even when it happens to be right today.
    """
    import ast
    import inspect as _inspect
    import textwrap

    from multivac_rsi.harness_engine import harness_engine_classes

    checked = 0
    for name, engine_class in sorted(harness_engine_classes().items()):
        try:
            source = _inspect.getsource(engine_class)
        except (OSError, TypeError):
            continue                                  # a test double built at runtime
        tree = ast.parse(textwrap.dedent(source))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "resolve_max_tokens"):
                continue
            given = {keyword.arg: keyword.value for keyword in node.keywords}
            assert "harness" in given, (name, "reads an allowance without naming an engine")
            chosen = given["harness"]
            assert (isinstance(chosen, ast.Attribute) and chosen.attr == "engine_id"
                    and isinstance(chosen.value, ast.Name) and chosen.value.id == "self"), (
                name, "names an engine by something other than its own engine_id",
                ast.dump(chosen))
            checked += 1
        if getattr(engine_class, "engine_id", None) is not None:
            # The attribute the call sites use is the name the registry filed
            # the class under, so one cannot drift from the other.
            assert engine_class.engine_id == name, (engine_class.engine_id, name)
    assert checked >= 4, "the four known allowance reads were not all found: %d" % checked


def test_an_allowance_name_of_another_engine_is_now_reported_as_foreign():
    """It was exempted on a reading that no longer holds.

    `CROSS_ENGINE_SETTINGS` kept `DSH_MAX_TOKENS` and `RSI_PI_MAX_TOKENS` out
    of the report because `resolve_max_tokens` "takes [them] for every engine".
    Each is now read only on a run of its own engine, which makes a run that
    sets one and selects another exactly the case this report exists for.
    """
    from multivac_rsi.generation_limits import ENGINE_ALLOWANCE_ENV
    from multivac_rsi.harness_engine import CROSS_ENGINE_SETTINGS, foreign_engine_settings

    # The two pins, over the allowance table rather than a list retyped here:
    # a name in the table is not exempt, and on a run of its own engine it is
    # still not reported, because it is that engine's own option.
    for engine, name in sorted(ENGINE_ALLOWANCE_ENV.items()):
        assert name not in CROSS_ENGINE_SETTINGS, name
        assert foreign_engine_settings(engine, [name]) == {}
        for other in sorted(ENGINE_ALLOWANCE_ENV):
            if other != engine:
                assert foreign_engine_settings(other, [name]) == {name: engine}
    assert foreign_engine_settings("claude-code", ["DSH_MAX_TOKENS"]) == {"DSH_MAX_TOKENS": "dsh"}
    # The compute-hint nail really is read for every engine, and stays exempt.
    assert foreign_engine_settings("pi", ["RSI_CODEX_COMPUTE_HINT"]) == {}


def test_the_runner_puts_the_engine_it_resolved_back_in_the_environment(monkeypatch):
    """`--harness` defaults *from* RSI_HARNESS, so only the wrong case changes.

    An engine selected on the command line while the environment named another
    or named none: everything that is not handed the engine explicitly then
    read the other engine's allowance name, or fell back to the platform's.
    """
    import os

    from multivac_rsi.generation_limits import HARNESS_ENV, resolve_max_tokens
    from multivac_rsi.runner import main as runner_main

    def run(*argv):
        try:
            runner_main.main(list(argv))
        except SystemExit:
            pass

    monkeypatch.setenv(HARNESS_ENV, "dsh")
    monkeypatch.setenv("DSH_MAX_TOKENS", "4096")
    monkeypatch.setenv("RSI_MAX_TOKENS", "65536")
    run("--harness", "opencode", "--list")
    assert os.environ[HARNESS_ENV] == "opencode"
    assert resolve_max_tokens() == 65_536          # not dsh's 4096 any more

    monkeypatch.delenv(HARNESS_ENV, raising=False)
    run("--harness", "pi", "--list")
    assert os.environ[HARNESS_ENV] == "pi"


def _start_claude_code_for_rotation_test(tmp_path: Path, monkeypatch):
    from multivac_rsi.runner.engines import ClaudeCodeHarness

    monkeypatch.setenv("RSI_ACCEPTED_PROPRIETARY_HARNESSES", "claude-code")
    monkeypatch.setenv("RSI_AGENT_BASE_URL", "http://gateway.test/v1")
    monkeypatch.setenv("RSI_AGENT_MODEL", "the-configured-model")
    monkeypatch.setenv("RSI_AGENT_API_PROTOCOL", "messages")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    engine = ClaudeCodeHarness()
    monkeypatch.setattr(engine, "resolve_binary", lambda: "/opt/harness/bin/claude")
    engine.start(workdir=tmp_path, config={})
    return engine


def test_claude_code_refusal_detection_and_epoch_rotation_persistence(tmp_path: Path, monkeypatch):
    import json
    import subprocess
    from multivac_rsi.runner.engines import ClaudeCodeHarness

    engine = _start_claude_code_for_rotation_test(tmp_path, monkeypatch)
    uuid0 = engine._session_uuid_for_epoch("agent", 0)
    uuid1 = engine._session_uuid_for_epoch("agent", 1)
    assert uuid0 == engine._session_uuid("agent")
    assert uuid1 != uuid0

    calls = []
    project_dir = tmp_path / ".home" / ".claude" / "projects" / "-work"
    project_dir.mkdir(parents=True)

    def invoke(argv, **kwargs):
        calls.append(list(argv))
        step = len(calls)
        if step == 1:
            (project_dir / f"{uuid0}.jsonl").write_text(
                json.dumps({"type": "assistant", "message": {"stop_reason": "end_turn"}}) + "\n",
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(argv, 0, json.dumps({"result": "ok", "is_error": False}) + "\n", "")
        if step == 2:
            # Refusal followed by a trailing synthetic non-refusal assistant wrapper (no atis-latch).
            with (project_dir / f"{uuid0}.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"type": "assistant", "message": {"stop_reason": "refusal"}}) + "\n")
                stream.write(json.dumps({"type": "assistant", "message": {"stop_reason": "end_turn"}}) + "\n")
            return subprocess.CompletedProcess(argv, 1, json.dumps({"result": "API Error", "is_error": True}) + "\n", "")
        if step == 3:
            (project_dir / f"{uuid1}.jsonl").write_text(
                json.dumps({"type": "assistant", "message": {"stop_reason": "end_turn"}}) + "\n",
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(argv, 0, json.dumps({"result": "recovered", "is_error": False}) + "\n", "")
        return subprocess.CompletedProcess(argv, 0, json.dumps({"result": "continued", "is_error": False}) + "\n", "")

    monkeypatch.setattr(engine, "invoke", invoke)

    # Turn 1: --session-id uuid0
    r1 = engine.run_turn("first", session_id="agent")
    assert r1.status == "ok"
    assert "--session-id" in calls[0] and "--resume" not in calls[0]
    assert calls[0][calls[0].index("--session-id") + 1] == uuid0

    # Turn 2: --resume uuid0 hits refusal despite trailing non-refusal assistant wrapper
    r2 = engine.run_turn("second", session_id="agent")
    assert r2.status == "error" and r2.error_kind == "provider_refusal"
    assert "--resume" in calls[1] and calls[1][calls[1].index("--resume") + 1] == uuid0

    # Rotate epoch atomically
    epoch = engine.reset_session_for_refusal("agent")
    assert epoch == 1
    epochs_file = tmp_path / ".home" / ".claude" / "multivac_session_epochs.json"
    assert epochs_file.is_file()
    assert json.loads(epochs_file.read_text(encoding="utf-8")) == {"agent": 1}
    assert (epochs_file.stat().st_mode & 0o777) == 0o600

    # Turn 3: fresh --session-id uuid1 (NO --resume!)
    r3 = engine.run_turn("third", session_id="agent")
    assert r3.status == "ok"
    assert "--session-id" in calls[2] and "--resume" not in calls[2]
    assert calls[2][calls[2].index("--session-id") + 1] == uuid1

    # Turn 4: --resume uuid1
    r4 = engine.run_turn("fourth", session_id="agent")
    assert r4.status == "ok"
    assert "--resume" in calls[3] and calls[3][calls[3].index("--resume") + 1] == uuid1

    # Fresh instance restarted on same workdir discovers epoch 1 from disk and from transcripts
    restarted = _start_claude_code_for_rotation_test(tmp_path, monkeypatch)
    assert restarted._current_epoch("agent") == 1
    assert restarted._session_uuid("agent") == uuid1
    epochs_file.unlink()
    restarted_no_file = _start_claude_code_for_rotation_test(tmp_path, monkeypatch)
    assert restarted_no_file._current_epoch("agent") == 1
    assert restarted_no_file._session_uuid("agent") == uuid1

    # Transcript atis-latch alone (with trailing non-refusal assistant record) also classifies as provider_refusal.
    latch_dir = tmp_path / "latch_case"
    latch_engine = _start_claude_code_for_rotation_test(latch_dir, monkeypatch)
    latch_uuid = latch_engine._session_uuid("agent")
    latch_proj = latch_dir / ".home" / ".claude" / "projects" / "-work"
    latch_proj.mkdir(parents=True)
    def invoke_latch(argv, **kwargs):
        (latch_proj / f"{latch_uuid}.jsonl").write_text(
            json.dumps({"type": "atis-latch"}) + "\n"
            + json.dumps({"type": "assistant", "message": {"stop_reason": "end_turn"}}) + "\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(argv, 1, json.dumps({"result": "latched", "is_error": True}) + "\n", "")
    monkeypatch.setattr(latch_engine, "invoke", invoke_latch)
    r_latch = latch_engine.run_turn("hello", session_id="agent")
    assert r_latch.status == "error" and r_latch.error_kind == "provider_refusal"

    # Stdout JSON stop_reason == "refusal" also classifies as provider_refusal without transcript records.
    engine_stdout = _start_claude_code_for_rotation_test(tmp_path / "stdout_case", monkeypatch)
    monkeypatch.setattr(
        engine_stdout,
        "invoke",
        lambda argv, **kwargs: subprocess.CompletedProcess(
            argv, 0, json.dumps({"result": "refused", "is_error": True, "stop_reason": "refusal"}) + "\n", ""
        ),
    )
    r_stdout = engine_stdout.run_turn("hello", session_id="agent")
    assert r_stdout.status == "error" and r_stdout.error_kind == "provider_refusal"

    # Symlink refusal on multivac_session_epochs.json and .home/.claude
    sym_dir = tmp_path / "sym_file_case"
    sym_engine = _start_claude_code_for_rotation_test(sym_dir, monkeypatch)
    cfg = sym_dir / ".home" / ".claude"
    cfg.mkdir(parents=True, exist_ok=True)
    target_file = sym_dir / "target.json"
    target_file.write_text('{"agent": 0}\n', encoding="utf-8")
    (cfg / "multivac_session_epochs.json").symlink_to(target_file)
    with pytest.raises(ValueError, match="symlink"):
        sym_engine.reset_session_for_refusal("agent")

    sym_cfg_dir = tmp_path / "sym_cfg_case"
    sym_cfg_engine = _start_claude_code_for_rotation_test(sym_cfg_dir, monkeypatch)
    real_cfg = sym_cfg_dir / ".home" / ".claude"
    if real_cfg.exists():
        import shutil
        shutil.rmtree(real_cfg)
    real_cfg.parent.mkdir(parents=True, exist_ok=True)
    alt_dir = sym_cfg_dir / "alt_cfg"
    alt_dir.mkdir(parents=True)
    real_cfg.symlink_to(alt_dir)
    with pytest.raises(ValueError, match="symlink"):
        sym_cfg_engine.reset_session_for_refusal("agent")

    sym_home_dir = tmp_path / "sym_home_case"
    sym_home_engine = _start_claude_code_for_rotation_test(sym_home_dir, monkeypatch)
    real_home = sym_home_dir / ".home"
    if real_home.exists():
        import shutil
        shutil.rmtree(real_home)
    alt_home = sym_home_dir / "alt_home"
    alt_home.mkdir(parents=True)
    real_home.symlink_to(alt_home)
    with pytest.raises(ValueError, match="symlink"):
        sym_home_engine.reset_session_for_refusal("agent")


def test_claude_code_multi_epoch_trace_sources_and_export(tmp_path: Path, monkeypatch):
    import json
    import tarfile
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, export_native_trace

    engine = _start_claude_code_for_rotation_test(tmp_path, monkeypatch)
    uuid0 = engine._session_uuid_for_epoch("agent", 0)
    p0_a = tmp_path / ".home" / ".claude" / "projects" / "-work-a"
    p0_b = tmp_path / ".home" / ".claude" / "projects" / "-work-b"
    p0_a.mkdir(parents=True)
    p0_b.mkdir(parents=True)
    (p0_a / f"{uuid0}.jsonl").write_text(json.dumps({"type": "assistant", "epoch": 0}) + "\n", encoding="utf-8")

    assert engine.reset_session_for_refusal("agent") == 1
    uuid1 = engine._session_uuid_for_epoch("agent", 1)
    (p0_a / f"{uuid1}.jsonl").write_text(json.dumps({"type": "assistant", "epoch": 1, "proj": "a"}) + "\n", encoding="utf-8")

    labels = [source.label for source in engine.trace_sources("agent")]
    assert labels == ["native/session.jsonl", "native/session-r1.jsonl"]

    # Disambiguation when multiple project dirs match one epoch
    (p0_b / f"{uuid1}.jsonl").write_text(json.dumps({"type": "assistant", "epoch": 1, "proj": "b"}) + "\n", encoding="utf-8")
    labels_multi = [source.label for source in engine.trace_sources("agent")]
    assert labels_multi == ["native/session.jsonl", "native/session-r1.jsonl", "native/session-r1-p1.jsonl"]

    archive = tmp_path / ".rsi" / "session_evidence.tar.gz"
    receipt = export_native_trace(
        engine,
        session_id="agent",
        destination=archive,
        spec=AgentEvidenceSpec(native_trace="required"),
    )
    assert receipt["ok"] is True and receipt["files"] == 3
    with tarfile.open(archive, "r:gz") as tf:
        names = set(tf.getnames())
        assert {"manifest.json", "native/session.jsonl", "native/session-r1.jsonl", "native/session-r1-p1.jsonl"} <= names


def test_harness_adapter_bridge_forwards_reset_session_for_refusal(tmp_path: Path, monkeypatch):
    from multivac_rsi.runner.engines import DshHarness
    from multivac_rsi.runner.harness import HarnessAdapterBridge

    claude_engine = _start_claude_code_for_rotation_test(tmp_path / "claude", monkeypatch)
    claude_bridge = HarnessAdapterBridge(claude_engine)
    assert claude_bridge.reset_session_for_refusal("agent") == 1

    dsh_bridge = HarnessAdapterBridge(DshHarness())
    assert dsh_bridge.reset_session_for_refusal("agent") is None


def test_cli_glue_session_latch_refusal_is_harness_agnostic(tmp_path: Path, monkeypatch):
    """CliHarnessGlue classifies session-latch refusal text across Codex/Claude/generic CLI engines, never 502/ok."""
    from multivac_rsi.runner.engines import CodexHarness
    from multivac_rsi.runner.harness import HarnessTurnResult

    codex = CodexHarness()
    monkeypatch.setattr(codex, "resolve_binary", lambda: "/usr/bin/codex")
    codex.start(workdir=tmp_path / "codex_latch", config={})
    monkeypatch.setattr(
        codex,
        "_run_engine",
        lambda binary, prompt, *, session_id, surface_files: HarnessTurnResult(
            messages=(),
            status="error",
            error="I can't help with this. Start a new session to continue.",
            error_kind=None,
        ),
    )
    res_latch = codex.run_turn("hi", session_id="agent")
    assert res_latch.status == "error" and res_latch.error_kind == "provider_refusal"

    monkeypatch.setattr(
        codex,
        "_run_engine",
        lambda binary, prompt, *, session_id, surface_files: HarnessTurnResult(
            messages=(),
            status="error",
            error="API Error: 502 Bad Gateway",
            error_kind=None,
        ),
    )
    res_502 = codex.run_turn("hi", session_id="agent")
    assert res_502.status == "error" and res_502.error_kind is None

    monkeypatch.setattr(
        codex,
        "_run_engine",
        lambda binary, prompt, *, session_id, surface_files: HarnessTurnResult(
            messages=(),
            status="ok",
            error=None,
            error_kind=None,
        ),
    )
    res_ok = codex.run_turn("hi", session_id="agent")
    assert res_ok.status == "ok" and res_ok.error_kind is None
