"""Inferred blocks: the measured rules, fed what they were measured on, beside the rows and never in them.

The rules (multivac_rsi.activity.block_rules) and what they read (multivac_rsi.activity.block_inputs) were measured
on 2026-11-21 (round 3). These tests pin the two things that measurement depends on -- the rule table's
bytes and the shape of what it reads -- the input canary (multivac_rsi.activity.block_canary) that guards the
chain in front of them, and the switches that turn inference off when any of it moves.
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

from multivac_rsi import activity
from multivac_rsi.activity import block_canary, block_inputs, block_rules, inferred, read_run
from multivac_rsi.activity.__main__ import main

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
def test_block_inputs_holds_only_what_the_rules_read():
    """Its sha256 binds what the rules read; nothing else may live in the file, so nothing else can move it.

    A file that also held something else would have to change its registered sha256 when that thing changes,
    and the byte comparison that lets a pure move through (docs/ACTIVITY.md) would no longer cover the file.
    """
    import ast

    text = Path(block_inputs.__file__).read_text(encoding="utf-8")
    shape = []
    for index, node in enumerate(ast.parse(text).body):
        if index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            shape.append(("docstring", ""))
        elif isinstance(node, ast.ImportFrom):
            shape.append(("from", "%s import %s" % (node.module, ", ".join(alias.name for alias in node.names))))
        elif isinstance(node, ast.Import):
            shape.append(("import", ", ".join(alias.name for alias in node.names)))
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            shape.append(("assign", ", ".join(item.id for item in getattr(target, "elts", [target]))))
        elif isinstance(node, ast.FunctionDef):
            shape.append(("def", node.name))
        else:
            shape.append((type(node).__name__, ""))
    assert shape == [("docstring", ""), ("from", "__future__ import annotations"), ("import", "json"),
                     ("assign", "INPUT_LIMIT"), ("assign", "OUTPUT_HEAD, OUTPUT_TAIL"),
                     ("def", "arguments"), ("def", "call_inputs")]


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
        "schema_version": "multivac_rsi.native_trace.v1", "engine": "dsh", "session_id": "s", "sanitized": False,
        "files": [{"path": "native/session.jsonl", "kind": "native_jsonl", "rows": len(records)}]}).encode()
    with tarfile.open(path, "w:gz") as tar:
        for member, data in members.items():
            info = tarfile.TarInfo(member)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return run


@pytest.fixture(autouse=True)
def fresh_check():
    """Every test starts and ends with the kept check forgotten, so none passes on another's cache."""
    inferred.reset()
    yield
    inferred.reset()


def reaching_the_check(monkeypatch) -> list:
    """Counts how many times the check's own body runs (not the kept answer)."""
    reached = []
    real = inferred._check

    def counted():
        reached.append(1)
        return real()

    monkeypatch.setattr(inferred, "_check", counted)
    inferred.reset()
    return reached


def answers(answer):
    return [(call["block"], call["rule"]) for call in answer["inferred"]["calls"]]


#: A command whose answer depends on its end, past the measured 4000 characters (4124 long).
LONG = "echo " + "x" * 4100 + " && python train.py"
#: A short command whose answer depends on more than its first ten characters.
SHORT = "cat notes.txt && python train.py"
#: A command with a credential in it, so redaction has something to count.
KEYED = "API_TOKEN=" + "madeUpRun" + "Token88 python eval.py"
COMMANDS = ["ls -la /workspace", "frobnicate --fast", SHORT, LONG]


def test_each_tool_call_gets_one_inferred_answer_or_unknown(tmp_path):
    answer = read_run(dsh_run(tmp_path, COMMANDS))
    assert answers(answer) == [("observe", "table:observe"), ("unknown", "no-rule"),
                               ("experiment", "python-file"), ("unknown", "no-rule")]
    tool_seqs = [row["seq"] for row in answer["rows"] if row["kind"] == "tool"]
    assert [call["seq"] for call in answer["inferred"]["calls"]] == tool_seqs
    for call in answer["inferred"]["calls"]:
        assert set(call) == {"seq", "inferred", "block", "rule", "rule_version", "engine"}
        assert call["inferred"] is True and call["engine"] == "dsh"
        assert call["rule_version"] == inferred.rule_version() == answer["inferred"]["rule_version"]
    assert answer["summary"]["inferred"] == {"calls": 4, "unknown": 2, "engines_off": []}
    assert answer["inferred"]["schema"] == inferred.SCHEMA


def test_the_words_shown_count_this_run_and_never_give_an_agreement_rate(tmp_path):
    labels = read_run(dsh_run(tmp_path, COMMANDS))["inferred"]["labels"]
    assert "In this run, 2 of 4 calls were left unknown" in labels["overall"]
    assert "In this run, 2 of its 4 calls were left unknown" in labels["engines"]["dsh"]
    shown = json.dumps(labels)
    assert "%" not in shown and "agree" not in shown and "quarter" not in shown


def test_reliability_is_raw_counts_of_the_measurement():
    reliability = inferred.infer([{"seq": 1, "kind": "tool", "engine": "pi", "name": "bash", "target": "ls"}])[
        "reliability"]
    assert reliability["measured"] == "round3-20261121"
    assert reliability["engines"]["pi"] == {"sampling_frame": 280, "d1": 76, "wrong": 0, "agreed_block": 115,
                                            "agreed_block_unknown": 39}

    def leaves(value):
        if isinstance(value, dict):
            for item in value.values():
                yield from leaves(item)
        else:
            yield value

    numbers = [value for value in leaves(reliability) if not isinstance(value, str)]
    assert numbers and all(type(value) is int for value in numbers)  # counts: no rate, no float


def test_rows_are_the_same_with_and_without_inference(tmp_path):
    run = dsh_run(tmp_path, COMMANDS + [KEYED])
    on, off = read_run(run), read_run(run, infer=False)
    assert json.dumps(on["rows"], sort_keys=True) == json.dumps(off["rows"], sort_keys=True)
    assert "inferred" not in off and "inferred" not in off["summary"]
    assert {key: value for key, value in on["summary"].items() if key != "inferred"} == off["summary"]
    assert all("inferred" not in row and "block" not in row for row in on["rows"])


@pytest.mark.parametrize("limit", [10, 100_000])
def test_a_display_limit_raised_or_lowered_does_not_change_an_inferred_answer(tmp_path, monkeypatch, limit):
    run = dsh_run(tmp_path, COMMANDS + [KEYED])
    measured = read_run(run)
    for name in ("TARGET_LIMIT", "INPUT_LIMIT", "OUTPUT_HEAD", "OUTPUT_TAIL"):
        monkeypatch.setattr(activity, name, limit)
    shown, plain = read_run(run), read_run(run, infer=False)
    assert answers(shown) == answers(measured)
    assert inferred.canary_changed() == []  # the canary reads at the measured shape too, not the display's
    # The limit was reached by something the rules read: fed the rows as they are now, the rules would have
    # answered differently.
    naive = [block_rules.explain(*block_inputs.call_inputs(row)[:2])
             for row in shown["rows"] if row["kind"] == "tool"]
    assert [(block or "unknown", rule) for block, rule in naive] != answers(measured)
    # The copy made for the rules at the measured shape is put out nowhere, and what redaction removed from it
    # is not counted: the summary's masked counts are those of the rows alone.
    printed = json.dumps(shown, ensure_ascii=False)
    copy_only = SHORT if limit == 10 else "x… (+124 chars)"
    assert copy_only not in printed
    assert shown["summary"]["masked"] == plain["summary"]["masked"]
    assert shown["summary"]["masked"]["by_name"]  # there was something to count


# --------------------------------------------------------------- the canary
def test_the_canary_still_renders_as_it_did_when_the_rules_were_measured():
    assert [label for label, *_ in block_canary.CANARY] == list(block_canary.CANARY_EXPECTED)
    assert 6 <= len(block_canary.CANARY) <= 11
    assert inferred.canary_renders() == block_canary.CANARY_EXPECTED


#: block_inputs.py's one pointer to the canary's module, in its line-17 prose.
CANARY_REFERENCE = ":mod:`rsiplat.activity.block_canary`"


def test_the_canary_lives_apart_from_what_the_rules_read():
    """Updating the expected strings moves block_canary.py's sha256 and never block_inputs.py's.

    The canary's data and expected values do not live in block_inputs.py: no name in the module holds
    ``canary`` in any case, so a lower-case ``canary_rows`` is caught as surely as ``CANARY_EXPECTED``. Its
    text names the canary exactly twice, both in the line-17 sentence: once in the module pointer, once as the
    prose word. With the pointer taken out exactly one remains, so a pointer here that no longer matches the
    bound bytes (a rename that rewrote one and not the other) leaves two, and this fails.
    """
    names = [name for name in vars(block_inputs) if "canary" in name.lower()]
    assert names == [], names
    text = Path(block_inputs.__file__).read_text(encoding="utf-8")
    assert text.replace(CANARY_REFERENCE, "").lower().count("canary") == 1
    assert text.count(CANARY_REFERENCE) == 1
    assert set(inferred.MEASURED["sources"]) == {"block_rules.py", "block_inputs.py", "block_canary.py"}
    assert [module.__name__ for module in inferred.SOURCE_MODULES] == [
        "multivac_rsi.activity.block_rules", "multivac_rsi.activity.block_inputs", "multivac_rsi.activity.block_canary"]


def test_the_canary_reaches_every_redaction_family_and_both_cuts_on_its_own_terms():
    """Written without the expected strings: pasting new expected values cannot satisfy these."""
    from collections import Counter

    from multivac_rsi.redaction import SiteAddresses

    renders = inferred.canary_renders()
    for label, _tool, arguments, _output in block_canary.CANARY:
        assert "madeUp" not in renders[label], label  # no made-up secret survives the chain
        assert not any(value in renders[label] for value in block_canary.CANARY_SITE), label  # nor a site value
        if "--verbose" in json.dumps(arguments):  # an ordinary flag survives, unless it lies past the cut
            assert ("--verbose" in renders[label]) == (label != "command over 4000"), label
    assert len(json.loads(renders["command over 4000"])[1]) == 4000 + len("… (+134 chars)")
    output = json.loads(renders["output head and tail"])[3]
    assert output.startswith("Output:\nstep 1 begins\n") and output.endswith("\nstep 9 ends")
    head, tail = output.split("\n… (1035 characters not shown) …\n")
    assert (len(head), len(tail)) == (3000, 1000)  # the measured head and tail
    tally = Counter()
    for label, tool, arguments, output_text in block_canary.CANARY:
        reading = activity._Reading(Path("canary"), None, {block_canary.CANARY_SECRET},
                                    SiteAddresses(block_canary.CANARY_SITE, "t"), True)
        target, kind, more = activity.aim(arguments)
        reading.add(activity.TOOL, tool, at=0.0, engine="canary", target=target, target_kind=kind, input=more,
                    output=(output_text, len(output_text)))
        found = sum(reading.masked.values(), Counter())
        assert bool(found) == (label not in ("command over 4000", "output head and tail")), label
        tally.update(found)
    assert set(tally) == {("value",), ("credential", "API_TOKEN"), ("credential", "AUTHORIZATION"),
                          ("credential", "PASSWORD"), ("credential", "DB.PASSWORD"), ("token_shape", "sk"),
                          ("credential", "NETRC_PASSWORD"), ("credential", "API_KEY"),
                          ("address", "site:egress_proxy")}


# ------------------------------------------------- version, canary and engine switches
def test_with_the_measured_sources_and_canary_every_measured_engine_is_on(tmp_path, monkeypatch):
    reached = reaching_the_check(monkeypatch)
    assert inferred.check()["sources"] == inferred.MEASURED["sources"]
    assert inferred.check() == {"sources": inferred.MEASURED["sources"], "off": None, "files": [], "canary_changed": []}
    states = inferred.engine_states(set())
    assert sorted(states) == ["claude-code", "codex", "dsh", "opencode", "pi"]
    assert all(state == {"on": True} for state in states.values())
    assert len(read_run(dsh_run(tmp_path, COMMANDS))["inferred"]["calls"]) == 4
    assert reached == [1]  # checked once, then kept


def module_at(name: str, path: Path):
    return types.SimpleNamespace(__name__="multivac_rsi.activity." + name, __file__=str(path))


def off_everywhere(tmp_path, why_for_dsh):
    answer = read_run(dsh_run(tmp_path, COMMANDS))
    assert answer["inferred"]["calls"] == []  # not one inferred call
    assert answer["summary"]["inferred"] == {"calls": 0, "unknown": 0, "engines_off": ["dsh"]}
    assert all(not state["on"] for state in answer["inferred"]["engines"].values())
    assert answer["inferred"]["engines"]["dsh"]["why"] == why_for_dsh
    assert "reliability" not in answer["inferred"] and "overall" not in answer["inferred"]["labels"]


def test_one_byte_changed_in_the_rule_table_turns_every_engine_off(tmp_path, monkeypatch):
    copy = tmp_path / "block_rules.py"
    data = bytearray(Path(block_rules.__file__).read_bytes())
    data[data.index(b"RULE_ID")] = ord(b"r")
    copy.write_bytes(bytes(data))
    monkeypatch.setattr(inferred, "SOURCE_MODULES", (module_at("block_rules", copy), block_inputs, block_canary))
    reached = reaching_the_check(monkeypatch)
    off_everywhere(tmp_path, "inference off for dsh: block_rules.py changed after the rules were measured; "
                             "re-measure before turning it on")
    assert reached == [1]


def test_a_changed_input_module_turns_every_engine_off_too(tmp_path, monkeypatch):
    copy = tmp_path / "block_inputs.py"
    copy.write_bytes(Path(block_inputs.__file__).read_bytes() + b"\n")
    monkeypatch.setattr(inferred, "SOURCE_MODULES", (block_rules, module_at("block_inputs", copy), block_canary))
    reached = reaching_the_check(monkeypatch)
    # The reason names the file that changed, so nobody is sent to read the rule table for it.
    off_everywhere(tmp_path, "inference off for dsh: block_inputs.py changed after the rules were measured; "
                             "re-measure before turning it on")
    assert reached == [1]


def test_a_changed_canary_file_turns_every_engine_off_and_names_only_itself(tmp_path, monkeypatch):
    copy = tmp_path / "block_canary.py"
    copy.write_bytes(Path(block_canary.__file__).read_bytes() + b"\n")
    monkeypatch.setattr(inferred, "SOURCE_MODULES", (block_rules, block_inputs, module_at("block_canary", copy)))
    reached = reaching_the_check(monkeypatch)
    off_everywhere(tmp_path, "inference off for dsh: block_canary.py changed after the rules were measured; "
                             "re-measure before turning it on")
    assert reached == [1]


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
def test_a_rule_source_that_cannot_be_read_turns_every_engine_off(tmp_path, monkeypatch, where):
    monkeypatch.setattr(inferred, "SOURCE_MODULES",
                        (module_at("block_rules", where(tmp_path)), block_inputs, block_canary))
    reached = reaching_the_check(monkeypatch)
    assert inferred.check()["sources"]["block_rules.py"] is None
    off_everywhere(tmp_path, "inference off for dsh: cannot read block_rules.py, so the rules' version cannot be checked")
    assert reached == [1]
    assert inferred.rule_version().endswith("@unreadab+" + inferred.check()["sources"]["block_inputs.py"][:8])


def test_every_reason_is_filled_in_one_step_and_leaves_no_brace():
    """Each reason is a template filled once with ``engine`` and ``files``; a stray brace would raise there."""
    for template in (inferred.CHANGED, inferred.PIPELINE, inferred.UNREADABLE, inferred.NOT_MEASURED,
                     inferred.SWITCHED_OFF):
        text = template.format(engine="dsh", files="block_inputs.py")
        assert "{" not in text and "}" not in text and text.startswith("inference off for dsh: ")
    checked = {"sources": {}, "off": inferred.CHANGED, "files": ["block_canary.py", "block_inputs.py"],
               "canary_changed": []}
    assert inferred.engine_states({"dsh"}, checked)["dsh"]["why"] == (
        "inference off for dsh: block_canary.py and block_inputs.py changed after the rules were measured; "
        "re-measure before turning it on")


def test_a_canary_that_renders_differently_turns_every_engine_off(tmp_path, monkeypatch):
    monkeypatch.setitem(block_canary.CANARY_EXPECTED, "netrc", block_canary.CANARY_EXPECTED["netrc"] + " ")
    reached = reaching_the_check(monkeypatch)
    off_everywhere(tmp_path, "inference off for dsh: the input pipeline changed after the rules were measured")
    assert inferred.check()["canary_changed"] == ["netrc"]
    assert reached == [1]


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


def test_a_rule_id_is_put_out_escaped_and_capped(monkeypatch):
    monkeypatch.setattr(block_rules, "explain", lambda *a, **k: ("observe", "tool:\x1b[2Joddé" + "z" * 200))
    rule = inferred.infer([{"seq": 1, "kind": "tool", "engine": "dsh", "name": "x", "target": "y"}])["calls"][0]["rule"]
    assert rule.startswith("tool:\\x1b[2Jodd\\xe9") and rule.isascii() and rule.isprintable()
    assert len(rule) <= inferred.RULE_LIMIT + len("...(+999)") and rule.endswith(")")
    assert inferred.safe_rule("outrank:skipped:echo") == "outrank:skipped:echo"


# --------------------------------------------------------------- the command
def test_the_command_shows_the_inferred_section_prints_its_calls_or_leaves_it_out(tmp_path, capsys):
    run = dsh_run(tmp_path, COMMANDS)
    assert main([str(run)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["inferred"]["calls"] == 4 and summary["inferred"]["unknown"] == 2
    assert summary["inferred"]["engines"]["dsh"] == {"on": True} and "reliability" in summary["inferred"]
    assert "2 of 4 calls" in summary["inferred"]["labels"]["overall"]
    assert main([str(run), "--inferred"]) == 0
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [call["block"] for call in printed] == ["observe", "unknown", "experiment", "unknown"]
    assert main([str(run), "--no-inferred"]) == 0
    assert "inferred" not in json.loads(capsys.readouterr().out)
    assert main([str(run), "--rows"]) == 0
    assert all(json.loads(line)["schema"] == activity.SCHEMA for line in capsys.readouterr().out.splitlines())
    with pytest.raises(SystemExit):
        main([str(run), "--inferred", "--rows"])
