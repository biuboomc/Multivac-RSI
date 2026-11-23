"""OpenCode and Pi do what Codex and DSH do, where the platform depends on it.

Each section is one gap an audit found between these two engines and the
others, with the run that showed it where there was one.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from multivac_rsi.runner import load_harness

ENGINES = ("opencode", "pi")


def _profile(root: Path, rules: str, skills: dict[str, str]) -> Path:
    (root / "skills").mkdir(parents=True, exist_ok=True)
    (root / "AGENTS.md").write_text(rules, encoding="utf-8")
    for name, description in skills.items():
        (root / "skills" / (name + ".md")).write_text(
            f"---\nname: {name}\ndescription: {description}\n---\n\n# {name}\n", encoding="utf-8")
    return root


def _gateway_env(monkeypatch, tmp_path: Path) -> None:
    # Set, not deleted: OpenCode's start() fills unset XDG names into the
    # process environment, and a deleted name would not be restored.
    for name in ("config", "data", "state"):
        monkeypatch.setenv("XDG_%s_HOME" % name.upper(), str(tmp_path / ".xdg" / name))
    monkeypatch.delenv("PI_CODING_AGENT_DIR", raising=False)
    for name in ("RSI_OPENCODE_RESUME", "RSI_PI_RESUME", "RSI_SESSION_DEADLINE_AT"):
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
    from multivac_rsi.self_iteration import install_harness, profile_engines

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
    from multivac_rsi import child_runs
    from multivac_rsi.run_config import RunConfig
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


def _rjob_config(tmp_path: Path, engine: str, compute_options: dict) -> Path:
    from test_child_runs import _child_source

    tmp_path.mkdir(parents=True, exist_ok=True)
    path = _child_source(tmp_path)
    raw = json.loads(path.read_text())
    raw["agent"]["harness"] = engine
    raw["compute"] = {"backend": "rjob", "options": compute_options}
    path.write_text(json.dumps(raw))
    return path


@pytest.mark.parametrize("engine", ENGINES)
def test_a_terminal_harness_on_rjob_is_refused_without_pty_devices(tmp_path, engine):
    """The first turn on the worker failed with 'out of pty devices' (v02ocpi-layered-pi-20261114a).

    Both engines drive their CLI through a terminal, and the rjob process
    boundary denies /dev/ptmx unless compute.options.pseudo_terminal_devices
    grants it. The lower run's config did not, and the check accepted it.
    """
    from multivac_rsi.run_config import RunConfig

    with pytest.raises(ValueError, match="pseudo_terminal_devices"):
        RunConfig.load(_rjob_config(tmp_path / "off", engine, {}))
    RunConfig.load(_rjob_config(tmp_path / "on", engine, {"pseudo_terminal_devices": True}))


def test_a_harness_without_a_terminal_needs_no_pty_devices(tmp_path):
    from multivac_rsi.run_config import RunConfig

    RunConfig.load(_rjob_config(tmp_path, "dsh", {}))


@pytest.mark.parametrize("engine", ENGINES)
def test_the_layer_check_refuses_a_terminal_lower_run_without_pty_devices(engine):
    """The top-level check never looked at the lower run; the layer ran 10 minutes to find out."""
    from multivac_rsi.run_config import _check_layer_lower_runs

    base = {"agent": {"harness": "dsh", "transport": "compute_worker"},
            "compute": {"backend": "rjob", "options": {"job_prefix": "x"}}}
    options = {"evaluation": {"plugin": "layer", "options": {
        "base_config": base, "base_patch": [{"agent": {"harness": engine}}]}}}
    with pytest.raises(ValueError, match="lower run.*pseudo_terminal_devices"):
        _check_layer_lower_runs(options)
    options["evaluation"]["options"]["base_patch"].append({"compute": {"options": {"pseudo_terminal_devices": True}}})
    _check_layer_lower_runs(options)
    _check_layer_lower_runs({"evaluation": {"plugin": "layer", "options": {"base_config": base}}})


@pytest.mark.parametrize("engine", ENGINES)
def test_a_self_iteration_generation_may_carry_an_outer_agent_harness_for_the_engine(tmp_path, engine):
    from multivac_rsi.self_iteration import validate_harness

    profile = _profile(tmp_path / "p", "# rules\n", {"check": "Check answers"})
    assert validate_harness(profile, runtime=engine, scope="outer_rsi_agent") == ["AGENTS.md", "skills/check.md"]


# ------------------------------------------------------------ fake CLIs
#: Stand-ins for the two CLIs, keeping just the behaviour the glue relies on:
#: where the prompt arrives, which session a turn joins, and what each keeps
#: on disk. The real behaviour they copy was measured against opencode-ai
#: 1.18.31 and pi 0.85.1 driven by a scripted chat-completions server.
FAKE_OPENCODE = r"""
import json, os, sys
state = os.path.join(os.environ["XDG_DATA_HOME"], "fake-opencode.json")
db = json.load(open(state)) if os.path.exists(state) else {"sessions": []}
args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps({"argv": args, "stdin_tty": os.isatty(0), "stdout_tty": os.isatty(1),
                          "stdin": None if os.isatty(0) else sys.stdin.read()}) + "\n")
def emit(text):
    # opencode (Bun) exits before a pipe drains: FAKE_PIPE_LIMIT copies that
    # (131072 bytes measured on 1.18.31); a regular file gets everything.
    import stat
    limit = os.environ.get("FAKE_PIPE_LIMIT")
    if limit and stat.S_ISFIFO(os.fstat(1).st_mode):
        text = text[:int(limit)]
    sys.stdout.write(text)
    sys.stdout.flush()
if args[:2] == ["session", "list"]:
    emit(json.dumps([{"id": s["id"], "directory": s["directory"], "created": s["created"],
                      "updated": s["created"], "title": "t"} for s in db["sessions"]], indent=2) + "\n")
    sys.exit(0)
if args[:1] == ["export"]:
    sys.stderr.write("Exporting session: %s\n" % args[1])
    s = [x for x in db["sessions"] if x["id"] == args[1]][0]
    emit(json.dumps({"info": {"id": s["id"], "directory": s["directory"]}, "messages": s["messages"]}, indent=2) + "\n")
    sys.exit(0)
assert args[0] == "run", args
if "--session" in args:
    s = [x for x in db["sessions"] if x["id"] == args[args.index("--session") + 1]][0]
elif "--continue" in args:
    s = db["sessions"][-1]
else:
    n = len(db["sessions"]) + 1
    s = {"id": "ses_%03d" % n, "directory": args[args.index("--dir") + 1], "created": n, "messages": []}
    db["sessions"].append(s)
s["messages"].append({"info": {"role": "user"}, "parts": [{"type": "tool", "state": {"status": "running"}}]})
json.dump(db, open(state, "w"))
print("reply in " + s["id"])
if os.environ.get("FAKE_HANG"):
    import time
    time.sleep(600)
"""

FAKE_PI = r"""
import json, os, sys, time
args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps({"argv": args, "stdin_tty": os.isatty(0), "stdout_tty": os.isatty(1),
                          "stdin": None if os.isatty(0) else sys.stdin.read()}) + "\n")
folder = args[args.index("--session-dir") + 1] if "--session-dir" in args else None
sid = args[args.index("--session-id") + 1] if "--session-id" in args else None
if folder and sid:
    os.makedirs(folder, exist_ok=True)
    found = [n for n in os.listdir(folder) if n.endswith("_" + sid + ".jsonl")]
    path = os.path.join(folder, found[0] if found else "2026-11-13T00-00-00-000Z_%s.jsonl" % sid)
    with open(path, "a") as out:
        if not found:
            out.write(json.dumps({"type": "session", "version": 3, "id": sid}) + "\n")
        out.write(json.dumps({"type": "message", "message": {"role": "user"}}) + "\n")
        out.write(json.dumps({"type": "message", "message": {"role": "assistant",
                                                              "content": [{"type": "toolCall"}]}}) + "\n")
print("pi reply")
if os.environ.get("FAKE_HANG"):
    time.sleep(600)
"""


def _fake(tmp_path: Path, monkeypatch, engine: str):
    """A started engine whose CLI is the fake above; returns (harness, log reader)."""
    _gateway_env(monkeypatch, tmp_path)
    binary = tmp_path / "bin" / engine
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text("#!" + sys.executable + "\n" + (FAKE_OPENCODE if engine == "opencode" else FAKE_PI))
    binary.chmod(0o755)
    log = tmp_path / "fake.log"
    monkeypatch.setenv("FAKE_LOG", str(log))
    harness = load_harness(engine)
    monkeypatch.setattr(type(harness), "resolve_binary", lambda self: str(binary))
    harness.start(workdir=tmp_path, config={})

    def calls(kind: str = "turn") -> list[dict]:
        rows = [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []
        turn = (lambda row: row["argv"][:1] == ["run"]) if engine == "opencode" else (lambda row: True)
        return [row for row in rows if turn(row)] if kind == "turn" else rows

    return harness, calls


# ---------------------------------------------------------- 2. continuation
def test_pi_turns_continue_one_native_session_by_default(tmp_path, monkeypatch):
    """Pi's argv carried no session flag, so every turn was a new conversation."""
    harness, calls = _fake(tmp_path, monkeypatch, "pi")
    assert harness.run_turn("first", session_id="agent-s").status == "ok"
    assert harness.run_turn("second", session_id="agent-s").status == "ok"
    first, second = (row["argv"] for row in calls())
    ids = [argv[argv.index("--session-id") + 1] for argv in (first, second)]
    assert ids[0] == ids[1]
    assert first[first.index("--session-dir") + 1] == str(tmp_path / ".rsi" / "pi-sessions")
    sessions = list((tmp_path / ".rsi" / "pi-sessions").glob("*_" + ids[0] + ".jsonl"))
    assert len(sessions) == 1 and len(sessions[0].read_text().splitlines()) == 5

    # A restarted runner (a new adapter on the same workdir) joins the same session.
    again = load_harness("pi")
    monkeypatch.setattr(type(again), "resolve_binary", lambda self: harness._binary)
    again.start(workdir=tmp_path, config={})
    again.run_turn("third", session_id="agent-s")
    third = calls()[-1]["argv"]
    assert third[third.index("--session-id") + 1] == ids[0]


def test_pi_continuation_can_be_switched_off(tmp_path, monkeypatch):
    harness, calls = _fake(tmp_path, monkeypatch, "pi")
    monkeypatch.setenv("RSI_PI_RESUME", "0")
    harness.run_turn("first", session_id="agent-s")
    harness.run_turn("second", session_id="agent-s")
    ids = [row["argv"][row["argv"].index("--session-id") + 1] for row in calls()]
    assert len(set(ids)) == 2


def test_opencode_turns_continue_one_native_session_by_default(tmp_path, monkeypatch):
    """Continuation was opt-in (RSI_OPENCODE_RESUME=1); Codex made it the default in 703e5309."""
    harness, calls = _fake(tmp_path, monkeypatch, "opencode")
    for prompt in ("first", "second", "third"):
        assert harness.run_turn(prompt, session_id="agent-s").status == "ok"
    turns = [row["argv"] for row in calls()]
    assert "--session" not in turns[0] and "--continue" not in turns[0]
    assert all(argv[argv.index("--session") + 1] == "ses_001" for argv in turns[1:])
    state = json.loads((tmp_path / ".xdg/data/fake-opencode.json").read_text())
    assert [len(s["messages"]) for s in state["sessions"]] == [3]

    # A restarted runner continues the session OpenCode already holds for this workdir.
    again = load_harness("opencode")
    monkeypatch.setattr(type(again), "resolve_binary", lambda self: harness._binary)
    again.start(workdir=tmp_path, config={})
    again.run_turn("fourth", session_id="agent-s")
    fourth = calls()[-1]["argv"]
    assert fourth[fourth.index("--session") + 1] == "ses_001"


def test_opencode_continuation_can_be_switched_off(tmp_path, monkeypatch):
    harness, calls = _fake(tmp_path, monkeypatch, "opencode")
    monkeypatch.setenv("RSI_OPENCODE_RESUME", "0")
    harness.run_turn("first", session_id="agent-s")
    harness.run_turn("second", session_id="agent-s")
    assert not any("--session" in row["argv"] or "--continue" in row["argv"] for row in calls())
    state = json.loads((tmp_path / ".xdg/data/fake-opencode.json").read_text())
    assert len(state["sessions"]) == 2


# ------------------------------------------------------------ 3. native trace
def _archive(harness, tmp_path: Path, name: str) -> tuple[dict, dict]:
    import tarfile
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, export_native_trace

    destination = tmp_path / "evidence" / (name + ".tar.gz")
    receipt = export_native_trace(harness, session_id="agent-s", destination=destination,
                                  spec=AgentEvidenceSpec(native_trace="required"), secrets=("fixture-key",))
    with tarfile.open(destination) as archive:
        members = {member.name: archive.extractfile(member).read().decode() for member in archive.getmembers()}
    return receipt, members


@pytest.mark.parametrize("engine", ENGINES)
def test_the_session_is_exported_as_a_native_trace(tmp_path, monkeypatch, engine):
    """Neither engine declared native trace export, so a required trace stopped the run
    and an optional one left only the PTY transcript tail."""
    harness, _ = _fake(tmp_path, monkeypatch, engine)
    assert harness.capabilities().native_trace_export
    harness.run_turn("first", session_id="agent-s")
    harness.run_turn("second", session_id="agent-s")
    receipt, members = _archive(harness, tmp_path, "end")
    assert receipt["ok"] and receipt["files"] == 1
    (label,) = [name for name in members if name != "manifest.json"]
    assert label.startswith(f"native/{engine}-") and label.endswith(".jsonl")
    rows = [json.loads(line) for line in members[label].splitlines()]
    assert rows[0]["type"] == "session"
    assert [row["type"] for row in rows[1:]] == ["message"] * (len(rows) - 1) and len(rows) >= 3


def test_a_long_opencode_session_is_exported_whole(tmp_path, monkeypatch):
    """``opencode export`` exits before a pipe drains, so a long session's JSON arrived cut off.

    v02ocpi-opencode-20261113a: a 7.5 h session, a required native trace, and
    "selected Harness has no native session sources" -- the export read from a
    pipe stopped at 131072 bytes, did not parse, and nothing was written. A
    small session fits in the pipe, which is why every short run passed.
    """
    harness, calls = _fake(tmp_path, monkeypatch, "opencode")
    monkeypatch.setenv("FAKE_PIPE_LIMIT", "64")
    harness.run_turn("first", session_id="agent-s")
    harness.run_turn("second", session_id="agent-s")
    assert "--session" in calls()[-1]["argv"]
    receipt, members = _archive(harness, tmp_path, "long")
    assert receipt["ok"] and receipt["files"] == 1
    (label,) = [name for name in members if name != "manifest.json"]
    rows = [json.loads(line) for line in members[label].splitlines()]
    assert rows[0]["type"] == "session" and len(rows) == 3


@pytest.mark.parametrize("engine", ENGINES)
def test_a_turn_the_session_deadline_ended_still_leaves_its_native_trace(tmp_path, monkeypatch, engine):
    """The evidence the runner exports after a deadline (or a silent turn) names the running tool.

    v02acc-g2-pi-epfl6-20261112a sat inside one pi turn for ten hours and,
    with no native trace, which command it was running could not be recovered.
    """
    import time

    harness, _ = _fake(tmp_path, monkeypatch, engine)
    monkeypatch.setenv("FAKE_HANG", "1")
    monkeypatch.setenv("RSI_SESSION_DEADLINE_AT", str(time.time() + 3))
    started = time.monotonic()
    turn = harness.run_turn("go", session_id="agent-s")
    assert turn.status == "error" and time.monotonic() - started < 30
    monkeypatch.delenv("RSI_SESSION_DEADLINE_AT")
    receipt, members = _archive(harness, tmp_path, "deadline")
    assert receipt["ok"] and receipt["native_records"] >= 2
    text = "".join(payload for name, payload in members.items() if name != "manifest.json")
    assert "running" in text or "toolCall" in text


# ------------------------------------------------------------- 4. PTY stdin
@pytest.mark.parametrize("engine", ENGINES)
def test_the_prompt_arrives_on_stdin_and_the_terminal_carries_only_output(tmp_path, monkeypatch, engine):
    """The PTY slave was the turn's stdin and nothing ever wrote to the master.

    A reader of the engine's stdin -- the engine, or anything it handed that
    stdin to -- would wait for good; and the prompt was in argv, readable from
    /proc by every process in the sandbox.
    """
    harness, calls = _fake(tmp_path, monkeypatch, engine)
    prompt = "solve the task -- and leave run.sh alone\nsecond line"
    assert harness.run_turn(prompt, session_id="agent-s").status == "ok"
    (turn,) = calls()
    assert turn["stdout_tty"] is True
    assert turn["stdin_tty"] is False and turn["stdin"] == prompt
    assert not any("solve the task" in arg for arg in turn["argv"])


def test_a_pty_command_given_no_prompt_reads_end_of_file(tmp_path, monkeypatch):
    """Nothing a PTY engine starts can block on a terminal that never answers."""
    harness, _ = _fake(tmp_path, monkeypatch, "pi")
    reader = tmp_path / "reader"
    reader.write_text("#!" + sys.executable + "\nimport os, sys\n"
                      "print('tty' if os.isatty(0) else 'eof:%r' % sys.stdin.read())\n")
    reader.chmod(0o755)
    proc = harness.invoke([str(reader)], timeout_s=20)
    assert proc.returncode == 0 and "eof:''" in proc.stdout


# ------------------------------------------------------------------ 5. options
def test_an_option_meant_for_another_engine_is_reported_not_silently_ignored(tmp_path, capsys):
    """Each engine reads only its own namespace, so RSI_CODEX_SANDBOX on a Pi run set nothing."""
    from multivac_rsi.run_config import RunConfig, main
    from test_run_config import setup_config

    path, raw = setup_config(tmp_path)
    raw["agent"]["harness"] = "pi"
    raw["agent"].setdefault("env", {}).update({
        "RSI_CODEX_SANDBOX": "danger-full-access",     # Codex's: Pi never reads it
        "RSI_OPENCODE_RESUME": "0",                     # OpenCode's
        "DSH_PERMISSION_MODE": "bypass",                # DSH's SDK name
        "RSI_PI_RESUME": "0",                           # Pi's own
        "RSI_CODEX_COMPUTE_HINT": "0",                  # read by the runner for every engine
        "RSI_PI_MAX_TOKENS": "4096",                    # Pi's own allowance, and this is Pi
    })
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = RunConfig.load(path)
    expected = {"DSH_PERMISSION_MODE": "dsh", "RSI_CODEX_SANDBOX": "codex", "RSI_OPENCODE_RESUME": "opencode"}
    assert config.ignored_agent_env() == expected
    config.check()
    # Found by name rather than by position: ``check`` prints further notes
    # after this one (the loop's two waits, and the evaluator products the
    # levels declare and this build does not perform), and the claim here is
    # that this warning was printed -- not that it was printed last.
    printed = [json.loads(line) for line in capsys.readouterr().err.strip().splitlines()
               if line.startswith("{")]
    warning = next(row for row in printed if row.get("warning") == "agent_env_for_another_harness")
    assert warning["ignored"] == expected

    assert main([str(path), "--check"]) == 0
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["ignored_agent_env"] == expected


def test_an_engines_own_options_are_not_reported():
    from multivac_rsi.harness_engine import foreign_engine_settings

    assert foreign_engine_settings("dsh", ["DSH_PERMISSION_MODE", "RSI_DSH_FILE_TOOLS"]) == {}
    assert foreign_engine_settings("codex", ["RSI_CODEX_SANDBOX", "RSI_MAX_TOKENS"]) == {}
    assert foreign_engine_settings("claude-code", ["RSI_DSH_FILE_TOOLS"]) == {"RSI_DSH_FILE_TOOLS": "dsh"}
