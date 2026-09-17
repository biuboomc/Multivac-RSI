"""Same-session harness surface pickup + RSI_HARNESS switch retention.

Answers PM verification questions about "consciousness" continuity:
1) edits under harness/<id>/ visible on next turn (HarnessExecutor / glue path)
2) what is retained vs lost when RSI_HARNESS switches engines
3) connect-cli default does NOT load harness surfaces on the main execute path
"""

from __future__ import annotations

import json
from pathlib import Path

from rsiplat.runner import (
    ConnectCliExecutor,
    HarnessExecutor,
    build_executor,
    load_harness,
)
from rsiplat.runner.loop_exec import EXECUTE_MODE_ENV, resolve_execute_mode
from rsiplat.runner.workspace import ensure_all_surfaces


def test_same_session_surface_edit_picked_up_next_turn(tmp_path: Path):
    """Q1: after editing harness/<id>/, next run_turn on same started harness sees it.

    CliHarnessGlue / StubHarness re-list the surface filesystem each turn
    (no cached file list). Paths stay bound to workdir/harness/<engine>.
    """
    h = load_harness("stub")
    h.start(workdir=tmp_path, config={})
    r1 = h.run_turn("t1", session_id="same-sess")
    assert r1.status == "ok"
    n1 = len(r1.messages[-1].meta["surface_files"])

    skills = tmp_path / "harness" / "stub" / "skills"
    (skills / "self_mod.md").write_text("# agent-written skill\n", encoding="utf-8")

    r2 = h.run_turn("t2", session_id="same-sess")
    assert r2.status == "ok"
    files2 = r2.messages[-1].meta["surface_files"]
    assert "skills/self_mod.md" in files2
    assert len(files2) == n1 + 1
    # Same session id echoed; surface change did not require stop/start.
    assert "session=same-sess" in r2.messages[-1].content
    h.stop()


def test_harness_executor_same_instance_picks_up_surface(tmp_path: Path, monkeypatch):
    """Q1 via HarnessExecutor (in-process): one executor, two turns, edit between."""
    monkeypatch.delenv("RSI_SESSION_ID", raising=False)

    class _Ctx:
        workspace = tmp_path
        work = None
        compatibility = None

        def log(self, *a, **k):
            return None

    ctx = _Ctx()
    ex = HarnessExecutor("opencode")
    r1 = ex.run_turn(ctx, "first")
    assert r1.status == "ok"
    meta1 = r1.messages[-1].meta
    n1 = len(meta1.get("surface_files") or [])

    (tmp_path / "harness" / "opencode" / "skills" / "next.md").write_text("x\n", encoding="utf-8")
    r2 = ex.run_turn(ctx, "second")
    assert r2.status == "ok"
    files2 = r2.messages[-1].meta.get("surface_files") or []
    assert "skills/next.md" in files2
    assert len(files2) == n1 + 1
    ex.stop()


def test_rsi_harness_switch_retains_rsi_loses_engine_session(tmp_path: Path):
    """Q2: same workspace consciousness = .rsi/ + all harness/* trees on disk.

    Switching RSI_HARNESS / engine id:
    - retained: workspace .rsi/, every harness/<id>/ tree already written
    - not shared: per-engine surface (skills under stub ≠ opencode), engine
      session state, and a HarnessExecutor already constructed with another id
    """
    rsi = tmp_path / ".rsi"
    rsi.mkdir(parents=True)
    (rsi / "cycles.jsonl").write_text(
        json.dumps({"cycle": 0, "ok": True}) + "\n", encoding="utf-8"
    )
    (rsi / "last_cycle.json").write_text('{"cycle": 0}\n', encoding="utf-8")

    ensure_all_surfaces(tmp_path, ("stub", "opencode", "codex"))
    (tmp_path / "harness" / "stub" / "skills" / "a.md").write_text("stub-skill\n", encoding="utf-8")
    (tmp_path / "harness" / "opencode" / "skills" / "b.md").write_text("oc-skill\n", encoding="utf-8")

    stub = load_harness("stub")
    stub.start(workdir=tmp_path, config={})
    rs = stub.run_turn("s", session_id="sess-stub")
    stub_files = rs.messages[-1].meta["surface_files"]
    assert "skills/a.md" in stub_files
    assert "skills/b.md" not in stub_files  # other engine's tree not mixed in
    stub.stop()

    oc = load_harness("opencode")
    oc.start(workdir=tmp_path, config={})
    ro = oc.run_turn("o", session_id="sess-oc")
    oc_files = ro.messages[-1].meta["surface_files"]
    assert "skills/b.md" in oc_files
    assert "skills/a.md" not in oc_files
    oc.stop()

    # Workspace-level consciousness markers still present after engine switch.
    assert (tmp_path / ".rsi" / "cycles.jsonl").is_file()
    assert (tmp_path / ".rsi" / "last_cycle.json").is_file()
    assert (tmp_path / "harness" / "stub" / "skills" / "a.md").read_text() == "stub-skill\n"
    assert (tmp_path / "harness" / "codex" / "skills").is_dir()  # untouched sibling tree


def test_harness_executor_engine_id_fixed_at_construct(tmp_path: Path, monkeypatch):
    """Q2: changing RSI_HARNESS env does not retarget an already-built executor."""
    monkeypatch.setenv("RSI_HARNESS", "stub")
    ex = HarnessExecutor()  # reads env at construct
    assert ex.engine_id == "stub"
    monkeypatch.setenv("RSI_HARNESS", "codex")
    assert ex.engine_id == "stub"  # still stub — new consciousness switch needs new executor
    ex2 = HarnessExecutor()
    assert ex2.engine_id == "codex"


def test_connect_cli_main_path_ignores_harness_surface(tmp_path: Path, monkeypatch):
    """Q3: default build_executor is ConnectCliExecutor; RSI_HARNESS is ignored.

    Harness self-improve (surface load / run_turn via adapters) is NOT on the
    primary KernelCycleImprover execute path after 82d37df.
    """
    monkeypatch.delenv(EXECUTE_MODE_ENV, raising=False)
    monkeypatch.setenv("RSI_HARNESS", "opencode")
    assert resolve_execute_mode() == "connect-cli"
    ex = build_executor("opencode")
    assert isinstance(ex, ConnectCliExecutor)
    assert not isinstance(ex, HarnessExecutor)
    # ConnectCliExecutor has no surface / engine_id binding.
    assert not hasattr(ex, "engine_id")
    assert getattr(ex, "_harness", None) is None
