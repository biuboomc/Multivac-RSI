"""OpenCode and Pi do what Codex and DSH do, where the platform depends on it.

Each section is one gap an audit found between these two engines and the
others, with the run that showed it where there was one.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from rsiplat.runner import load_harness

ENGINES = ("opencode", "pi")


def _profile(root: Path, rules: str, skills: dict[str, str]) -> Path:
    (root / "skills").mkdir(parents=True, exist_ok=True)
    (root / "AGENTS.md").write_text(rules, encoding="utf-8")
    for name, description in skills.items():
        (root / "skills" / (name + ".md")).write_text(
            f"---\nname: {name}\ndescription: {description}\n---\n\n# {name}\n", encoding="utf-8")
    return root


def _gateway_env(monkeypatch, tmp_path: Path) -> None:
    for name in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "PI_CODING_AGENT_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_BASE_URL", "http://gateway.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("OPENAI_MODEL", "m1")


def _config_dir(engine: str, harness) -> Path:
    """Where each CLI reads its global AGENTS.md and skills/ (measured on 1.18.31 and 0.85.1)."""
    return harness.gateway_config_path().parent


# --------------------------------------------------------------- 1. profile
@pytest.mark.parametrize("engine", ENGINES)
def test_a_harness_profile_installs_for_the_engine_and_every_turn_reads_its_latest(tmp_path, monkeypatch, engine):
    """A layered lower run or a self-iteration generation improves the Agent's profile.

    ``install_harness`` refused every engine but DSH, Claude Code and Codex, so
    neither engine could be the lower Agent of a layered run, and nothing
    rendered a profile where either CLI reads one.
    """
    from rsiplat.self_iteration import install_harness, profile_engines

    assert engine in profile_engines()
    _gateway_env(monkeypatch, tmp_path)
    first = _profile(tmp_path / "v1", "# rules v1\n", {"check": "Check answers", "old": "Dropped later"})
    installed = install_harness(first, tmp_path, engine)
    assert sorted(installed) == ["AGENTS.md", "skills/check.md", "skills/old.md"]

    harness = load_harness(engine)
    monkeypatch.setattr(type(harness), "resolve_binary", lambda self: "/bin/" + engine)
    calls = []

    def invoke(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "ok", "")

    monkeypatch.setattr(harness, "invoke", invoke)
    harness.start(workdir=tmp_path, config={})
    config = _config_dir(engine, harness)
    assert (config / "AGENTS.md").read_text() == "# rules v1\n"
    assert (config / "skills/check/SKILL.md").read_text().startswith("---\nname: check\n")
    assert (config / "skills/old/SKILL.md").is_file()

    # The layer above replaces the profile between turns (layer_link.AgentProfile).
    (tmp_path / "harness" / engine / "profile/skills/old.md").unlink()
    second = _profile(tmp_path / "v2", "# rules v2\n", {"check": "Check answers"})
    install_harness(second, tmp_path, engine)
    assert harness.run_turn("go", session_id="s").status == "ok"
    assert (config / "AGENTS.md").read_text() == "# rules v2\n"
    assert not (config / "skills/old").exists()
    if engine == "pi":
        # Pi is pointed at the directory the profile went to, not left to find it.
        assert harness._engine_env()["PI_CODING_AGENT_DIR"] == str(config)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_layered_lower_run_may_select_the_engine_with_a_harness_profile(tmp_path, engine):
    """The static check of a lower run that names the engine and a profile passes."""
    from rsiplat import child_runs
    from rsiplat.run_config import RunConfig
    from test_child_runs import _child_source, _harness

    path = _child_source(tmp_path)
    harness = _harness(tmp_path / "h")
    folder = child_runs._socket_folder()
    try:
        control = {"child_id": "l0-abcdef", "purpose": "layer", "socket": str(folder / "c.sock"),
                   "parent_pid": os.getpid()}
        overlay = {"agent": {"harness": engine, "harness_profile": str(harness)},
                   "run_dir": str(tmp_path / "child-run"), "child_control": control}
        config = RunConfig.load(path, overlay=overlay)
        config.check()
        assert config.harness_profile == harness.resolve()
    finally:
        folder.rmdir()


@pytest.mark.parametrize("engine", ENGINES)
def test_a_self_iteration_generation_may_carry_an_outer_agent_harness_for_the_engine(tmp_path, engine):
    from rsiplat.self_iteration import validate_harness

    profile = _profile(tmp_path / "p", "# rules\n", {"check": "Check answers"})
    assert validate_harness(profile, runtime=engine, scope="outer_rsi_agent") == ["AGENTS.md", "skills/check.md"]
