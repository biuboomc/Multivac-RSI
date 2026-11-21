"""Inferred blocks: the measured rules, fed what they were measured on, beside the rows and never in them.

The rules (rsiplat.activity.block_rules) and what they read (rsiplat.activity.block_inputs) were measured
on 2026-11-21 (round 3). These tests pin the two things that measurement depends on -- the rule table's
bytes and the shape of what it reads -- and the switches that turn inference off when either moves.
No test here holds a recorded command: every input is made up.
"""
from __future__ import annotations

import hashlib
import io
import json
import py_compile
import tarfile
import types
import zipfile
from pathlib import Path

import pytest

from rsiplat import activity
from rsiplat.activity import block_inputs, block_rules, inferred, read_run
from rsiplat.activity.__main__ import main

T0 = 1794738827.0  # 2026-11-15T10:33:47Z

# ------------------------------------------------- the rule table's bytes
#: sha256 of the frozen rules_v3.py the measurement ran (review package infer-round3-v3).
FROZEN_SHA256 = "3c0c57ccb112f74481aab430607e63d8a0294dcf499f8ea605c9ba5c67eb8bc1"
#: Every text change block_rules.py makes to that file, as (now, as frozen). Turning each back must give the
#: frozen bytes exactly; a change not listed here fails the test.
REPLACEMENTS = (
    ('    """(block or None, the rule that gave the final answer, every rule that fired -- sorted).\n'
     '\n'
     '    A rule can be in the last item twice: bare and as ``outrank:<rule>``.\n'
     '    """\n',
     '    """(block or None, the rule that gave the final answer, every rule that fired -- sorted, no repeats)."""\n'),
)


def test_the_rule_table_is_the_measured_one_with_only_the_listed_changes():
    text = Path(block_rules.__file__).read_text(encoding="utf-8")
    for now, frozen in REPLACEMENTS:
        assert text.count(now) == 1
        text = text.replace(now, frozen)
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == FROZEN_SHA256


# ------------------------------------------------------ what the rules read
@pytest.mark.parametrize("row, expected", [
    ({"name": "bash", "target": "ls -la", "input": None, "output": {"text": "a\nb"}}, ("bash", "ls -la", {}, "a\nb")),
    ({"name": "read", "target": "/w/a.txt", "input": '{"file_path": "/w/a.txt", "limit": 5}', "output": None},
     ("read", "/w/a.txt", {"file_path": "/w/a.txt", "limit": 5}, "")),
    ({"name": "edit", "target": "/w/a", "input": '{"file_path": "/w/a", "old": "x… (+12 chars)', "output": None},
     ("edit", "/w/a", {}, "")),
    ({"name": "edit", "target": "/w/a", "input": "[1, 2]", "output": {"text": None}}, ("edit", "/w/a", {}, "")),
    ({"name": "edit", "target": None, "input": '"just text"'}, ("edit", "", {}, "")),
    ({"name": "write_stdin", "target": None, "input": '{"chars": "", "session_id": 3}',
      "output": {"text": "Output:\nready"}}, ("write_stdin", "", {"chars": "", "session_id": 3}, "Output:\nready")),
    ({}, ("", "", {}, "")),
])
def test_call_inputs_takes_the_four_things_the_rules_were_measured_on(row, expected):
    assert block_inputs.call_inputs(row) == expected


def test_write_stdin_is_the_one_call_whose_output_the_rules_read():
    def answer(output):
        tool, command, args, text = block_inputs.call_inputs(
            {"name": "write_stdin", "target": None, "input": '{"chars": ""}', "output": output})
        return block_rules.explain(tool, command, args=args, output=text)

    assert answer({"text": "Output:\nstep 3 of 9"}) == ("observe", "poll:body")
    assert answer({"text": "Output:\nWall time: 1s"}) == (None, "poll:header-only")
    assert answer(None) == (None, "poll:empty")


# ------------------------------------------------------------------- runs
def dsh_run(tmp_path: Path, commands, name="run") -> Path:
    """A dsh session trace, in the shape dsh writes (tests/test_activity.py), with one bash call per command."""
    records = [{"type": "session", "version": 3, "id": "s", "createdAt": int(T0 * 1000), "cwd": "/workspace"}]
    for index, command in enumerate(commands):
        at = int((T0 + 2 * index + 1) * 1000)
        records += [
            {"type": "tool/call", "seq": 2 * index + 1, "time": at, "data": {
                "turn": 1, "step": 1, "callId": "call_%d" % index, "name": "bash",
                "arguments": json.dumps({"command": command})}},
            {"type": "tool/result", "seq": 2 * index + 2, "time": at + 500, "data": {
                "turn": 1, "step": 1, "message": {
                    "source": {"kind": "tool", "callId": "call_%d" % index}, "role": "user", "id": "r%d" % index,
                    "content": [{"type": "tool_result", "toolCallId": "call_%d" % index, "isError": False,
                                 "content": [{"type": "text", "text": "done"}]}]}}},
        ]
    run = tmp_path / name
    path = run / "agent_process/native_trace/session_evidence.tar.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    members = {"native/session.jsonl": "".join(json.dumps(r) + "\n" for r in records).encode()}
    members["manifest.json"] = json.dumps({
        "schema_version": "rsiplat.native_trace.v1", "engine": "dsh", "session_id": "s", "sanitized": False,
        "files": [{"path": "native/session.jsonl", "kind": "native_jsonl", "rows": len(records)}]}).encode()
    with tarfile.open(path, "w:gz") as tar:
        for member, data in members.items():
            info = tarfile.TarInfo(member)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return run


#: A command whose answer depends on its end, past the measured 4000 characters.
LONG = "echo " + "x" * 4100 + " && python train.py"
#: A short command whose answer depends on more than its first ten characters.
SHORT = "cat notes.txt && python train.py"
COMMANDS = ["ls -la /workspace", "frobnicate --fast", SHORT, LONG]


def answers(answer):
    return [(call["block"], call["rule"]) for call in answer["inferred"]["calls"]]


def test_each_tool_call_gets_one_inferred_answer_or_unknown(tmp_path):
    answer = read_run(dsh_run(tmp_path, COMMANDS))
    assert answers(answer) == [("observe", "table:observe"), ("unknown", "no-rule"),
                               ("experiment", "python-file"), ("unknown", "no-rule")]
    tool_seqs = [row["seq"] for row in answer["rows"] if row["kind"] == "tool"]
    assert [call["seq"] for call in answer["inferred"]["calls"]] == tool_seqs
    for call in answer["inferred"]["calls"]:
        assert call["inferred"] is True and call["engine"] == "dsh"
        assert call["rule_version"] == inferred.rule_version() == answer["inferred"]["rule_version"]
    assert answer["summary"]["inferred"] == {"calls": 4, "unknown": 2, "engines_off": []}
    assert answer["inferred"]["schema"] == inferred.SCHEMA
    assert answer["inferred"]["labels"]["unknown"].startswith("unknown")


def test_rows_are_the_same_with_and_without_inference(tmp_path):
    run = dsh_run(tmp_path, COMMANDS)
    on, off = read_run(run), read_run(run, infer=False)
    assert json.dumps(on["rows"], sort_keys=True) == json.dumps(off["rows"], sort_keys=True)
    assert "inferred" not in off and "inferred" not in off["summary"]
    assert {key: value for key, value in on["summary"].items() if key != "inferred"} == off["summary"]
    assert all("inferred" not in row and "block" not in row for row in on["rows"])


@pytest.mark.parametrize("limit", [10, 100_000])
def test_a_display_limit_raised_or_lowered_does_not_change_an_inferred_answer(tmp_path, monkeypatch, limit):
    run = dsh_run(tmp_path, COMMANDS)
    measured = read_run(run)
    for name in ("TARGET_LIMIT", "INPUT_LIMIT", "OUTPUT_HEAD", "OUTPUT_TAIL"):
        monkeypatch.setattr(activity, name, limit)
    shown = read_run(run)
    assert answers(shown) == answers(measured)
    # The rows did change, and fed as they are now the rules would have answered differently: the limit was
    # reached by something the rules read.
    naive = [block_rules.explain(*block_inputs.call_inputs(row)[:2])
             for row in shown["rows"] if row["kind"] == "tool"]
    assert [(block or "unknown", rule) for block, rule in naive] != answers(measured)


# ------------------------------------------------- version and engine switches
def test_with_the_measured_sources_every_measured_engine_is_on():
    assert inferred.SOURCES == inferred.MEASURED["sources"]
    states = inferred.engine_states(set())
    assert sorted(states) == ["claude-code", "codex", "dsh", "opencode", "pi"]
    assert all(state == {"on": True} for state in states.values())


def module_at(name: str, path: Path):
    return types.SimpleNamespace(__name__="rsiplat.activity." + name, __file__=str(path))


def test_one_byte_changed_in_the_rule_table_turns_every_engine_off(tmp_path):
    copy = tmp_path / "block_rules.py"
    data = bytearray(Path(block_rules.__file__).read_bytes())
    data[data.index(b"RULE_ID")] = ord(b"r")
    copy.write_bytes(bytes(data))
    sources = inferred.source_shas((module_at("block_rules", copy), block_inputs))
    assert sources["block_inputs.py"] == inferred.MEASURED["sources"]["block_inputs.py"]
    states = inferred.engine_states({"dsh"}, sources)
    assert all(not state["on"] for state in states.values())
    assert states["dsh"]["why"] == ("inference off for dsh: the rule table changed after it was measured; "
                                    "re-measure before turning it on")
    rows = [{"seq": 1, "kind": "tool", "engine": "dsh", "name": "bash", "target": "ls"}]
    section = inferred.infer(rows, sources=sources)
    assert section["calls"] == [] and "reliability" not in section


def test_a_changed_input_module_turns_every_engine_off_too(tmp_path):
    copy = tmp_path / "block_inputs.py"
    copy.write_bytes(Path(block_inputs.__file__).read_bytes() + b"\n")
    sources = inferred.source_shas((block_rules, module_at("block_inputs", copy)))
    assert all(not state["on"] for state in inferred.engine_states(set(), sources).values())


def compiled_only(tmp_path: Path) -> Path:
    """Where a sourceless install loads the rules from: a real .pyc, with no .py beside it."""
    target = tmp_path / "block_rules.pyc"
    py_compile.compile(block_rules.__file__, cfile=str(target), doraise=True)
    return target


def zipped(tmp_path: Path) -> Path:
    """Where a zip install loads them from: a path inside a real zip file."""
    with zipfile.ZipFile(tmp_path / "lib.zip", "w") as archive:
        archive.write(block_rules.__file__, "block_rules.py")
    return tmp_path / "lib.zip" / "block_rules.py"


@pytest.mark.parametrize("where", [compiled_only, zipped, lambda tmp_path: tmp_path / "missing" / "block_rules.py"],
                         ids=["pyc-only", "zip", "missing"])
def test_a_rule_source_that_cannot_be_read_turns_every_engine_off(tmp_path, where):
    sources = inferred.source_shas((module_at("block_rules", where(tmp_path)), block_inputs))
    assert sources["block_rules.py"] is None
    states = inferred.engine_states({"codex"}, sources)
    assert all(not state["on"] for state in states.values())
    assert states["codex"]["why"] == ("inference off for codex: the rule source files cannot be read, so their "
                                      "version cannot be checked")
    assert inferred.rule_version(sources).endswith("@unreadab+" + sources["block_inputs.py"][:8])


def test_an_engine_switched_off_or_never_measured_gets_no_inferred_call(monkeypatch):
    monkeypatch.setitem(inferred.MEASURED["engines"], "dsh", False)
    rows = [{"seq": 1, "kind": "tool", "engine": "dsh", "name": "bash", "target": "ls"},
            {"seq": 2, "kind": "tool", "engine": "codex", "name": "bash", "target": "ls"},
            {"seq": 3, "kind": "tool", "engine": "newcomer", "name": "bash", "target": "ls"},
            {"seq": 4, "kind": "agent_text", "engine": "codex", "name": "text", "target": None}]
    section = inferred.infer(rows)
    assert [call["seq"] for call in section["calls"]] == [2]
    assert section["engines"]["dsh"] == {"on": False,
                                         "why": "inference off for dsh: switched off in the measurement table"}
    assert section["engines"]["newcomer"] == {"on": False, "why": "inference off for newcomer: not measured"}
    assert inferred.counts(section, rows) == {"calls": 1, "unknown": 0, "engines_off": ["dsh", "newcomer"]}


# --------------------------------------------------------------- the command
def test_the_command_shows_the_inferred_section_prints_its_calls_or_leaves_it_out(tmp_path, capsys):
    run = dsh_run(tmp_path, COMMANDS)
    assert main([str(run)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["inferred"]["calls"] == 4 and summary["inferred"]["unknown"] == 2
    assert summary["inferred"]["engines"]["dsh"] == {"on": True} and "reliability" in summary["inferred"]
    assert main([str(run), "--inferred"]) == 0
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [call["block"] for call in printed] == ["observe", "unknown", "experiment", "unknown"]
    assert main([str(run), "--no-inferred"]) == 0
    assert "inferred" not in json.loads(capsys.readouterr().out)
    assert main([str(run), "--rows"]) == 0
    assert all(json.loads(line)["schema"] == activity.SCHEMA for line in capsys.readouterr().out.splitlines())
    with pytest.raises(SystemExit):
        main([str(run), "--inferred", "--rows"])
