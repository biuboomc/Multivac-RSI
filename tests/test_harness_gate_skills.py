"""Option A: RSI_AGENT_GATE injection + platform skill load on harness surfaces."""

from __future__ import annotations

import json
from pathlib import Path

from multivac_rsi.agent_gate import AGENT_GATE_ENV
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.runner import PLATFORM_COMPUTE_SKILL, PLATFORM_SKILLS, HarnessExecutor, build_executor, harness_session_env, load_harness, load_platform_compute_skill, seed_platform_skills, seed_workspace_skill_docs, skill_loaded
from multivac_rsi.runner.loop_exec import EXECUTE_MODE_ENV
from multivac_rsi.runner.workspace import HarnessSurface

from conftest import make_task


def test_harness_session_env_injects_gate(monkeypatch, tmp_path):
    monkeypatch.setenv(AGENT_GATE_ENV, str(tmp_path / "agent.gate.sock"))
    monkeypatch.setenv("OPENAI_API_KEY", "secret-must-not-leak")
    env = harness_session_env(include_os=False)
    assert env[AGENT_GATE_ENV].endswith("agent.gate.sock")
    assert "OPENAI_API_KEY" not in env
    full = harness_session_env(include_os=True)
    assert full[AGENT_GATE_ENV].endswith("agent.gate.sock")


def test_seed_platform_skills_double_and_opencode(tmp_path: Path):
    body = load_platform_compute_skill()
    assert "multivac-rsi lease" in body
    assert "connect" in body
    assert "release" in body

    double = HarnessSurface(tmp_path, "double")
    oc = HarnessSurface(tmp_path, "opencode")
    codex = HarnessSurface(tmp_path, "codex")
    assert seed_platform_skills(double)
    assert seed_platform_skills(oc)
    assert seed_platform_skills(codex)
    assert skill_loaded(double)
    assert skill_loaded(oc)
    assert skill_loaded(codex)
    assert (double.paths.skills / PLATFORM_COMPUTE_SKILL).read_text(encoding="utf-8") == body
    for name in PLATFORM_SKILLS:
        assert skill_loaded(double, name)
        assert skill_loaded(codex, name)
    docs = seed_workspace_skill_docs(tmp_path)
    assert len(docs) == len(PLATFORM_SKILLS)
    assert (tmp_path / "docs" / "skill" / "multivac-rsi-eval.md").is_file()
    assert "submit-attempt" in (tmp_path / "docs" / "skill" / "multivac-rsi-eval.md").read_text(
        encoding="utf-8"
    )


def test_double_and_opencode_start_load_skill(tmp_path: Path):
    double = load_harness("double")
    double.start(workdir=tmp_path, config={})
    assert skill_loaded(double._surface)  # type: ignore[attr-defined]
    files = double._surface.list_files()  # type: ignore[attr-defined]
    assert f"skills/{PLATFORM_COMPUTE_SKILL}" in files
    double.stop()

    oc = load_harness("opencode")
    oc.start(workdir=tmp_path, config={})
    assert skill_loaded(oc._surface)  # type: ignore[attr-defined]
    assert f"skills/{PLATFORM_COMPUTE_SKILL}" in oc._surface.list_files()  # type: ignore[attr-defined]
    oc.stop()


def test_harness_executor_injects_gate_on_start(tmp_path, monkeypatch):
    sock = tmp_path / "g.sock"
    sock.write_text("", encoding="utf-8")  # path only; no real listen needed for start
    monkeypatch.setenv(AGENT_GATE_ENV, str(sock))
    monkeypatch.delenv(EXECUTE_MODE_ENV, raising=False)

    class _Ctx:
        workspace = tmp_path
        work = None
        compatibility = None

        def log(self, *a, **k):
            return None

    ex = build_executor("double")
    assert isinstance(ex, HarnessExecutor)
    r = ex.run_turn(_Ctx(), "hello")
    assert r.status == "ok"
    meta = r.messages[-1].meta
    assert meta.get("agent_gate_set") is True
    assert meta.get("platform_skill") is True
    assert "gate=set" in r.messages[-1].content
    assert PLATFORM_COMPUTE_SKILL in r.messages[-1].content or "skill=" in r.messages[-1].content
    ex.stop()




def test_codex_start_loads_skill(tmp_path: Path):
    codex = load_harness("codex")
    codex.start(workdir=tmp_path, config={})
    assert skill_loaded(codex._surface)  # type: ignore[attr-defined]
    assert f"skills/{PLATFORM_COMPUTE_SKILL}" in codex._surface.list_files()  # type: ignore[attr-defined]
    assert (tmp_path / "AGENTS.md").is_file()
    codex.stop()
