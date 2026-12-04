"""A gate row's block comes from what the operation is, and never contradicts the frozen rule table.

``block_rules.PLATFORM`` names platform commands by their CLI words. Which gate operation a command sends is
found here by running the command through the platform CLI's own parser and catching the request it would
send -- not by a table written by hand, and not by turning hyphens into underscores (``lease state`` is the
command; ``PLATFORM``'s ``lease status`` is not one).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import pytest

from multivac_rsi import agent_cli, agent_gate, gate_ops
from multivac_rsi.activity import DEFINED, DENIED, GATE, UNKNOWN, block_rules, gate_places, read_run

FIXTURES = Path(__file__).resolve().parent / "fixtures/activity"


class _Sent(Exception):
    pass


def _subcommands(parser: argparse.ArgumentParser) -> dict:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action.choices
    return {}


def _value(action: argparse.Action) -> list[str]:
    return [action.option_strings[-1]] + ([] if action.nargs == 0 else ["x"])


def gate_op_of(words: tuple[str, ...], monkeypatch, workdir: Path) -> str | None:
    """The gate operation the platform CLI sends for command ``words``, or None when it has no such command.

    Required arguments are filled with a placeholder; ``x`` is also a file holding ``{}`` for commands that read
    one. For a group of which one option is required, each choice is tried until one reaches the gate.
    """
    parser = agent_cli.build_parser()
    for word in words:
        choices = _subcommands(parser)
        if word not in choices:
            return None
        parser = choices[word]
    sent: list[str] = []

    def call_gate(_endpoint, request, **_kwargs):
        sent.append(request["op"])
        raise _Sent

    monkeypatch.setattr(agent_cli, "call_gate", call_gate)
    monkeypatch.setattr(agent_cli, "gate_endpoint_from_env", lambda: None)
    monkeypatch.chdir(workdir)
    (workdir / "x").write_text("{}", encoding="utf-8")
    base = list(words)
    for action in parser._actions:
        if action.option_strings and action.required:
            base += _value(action)
    base += ["x" for action in parser._actions if not action.option_strings
             and not isinstance(action, (argparse._HelpAction, argparse._SubParsersAction))
             and action.nargs not in ("?", "*")]
    groups = [group._group_actions for group in parser._mutually_exclusive_groups if group.required]
    for picks in itertools.product(*groups) if groups else [()]:
        argv = base[:len(words)] + [part for action in picks for part in _value(action)] + base[len(words):]
        try:
            agent_cli.main(argv)
        except _Sent:
            pass
        if sent:
            return sent[0]
    raise AssertionError(f"{' '.join(words)}: the CLI has the command but no filling of it reached the gate")


@pytest.fixture
def converted(monkeypatch, tmp_path):
    """``PLATFORM`` key -> the gate operation its command sends, or None for a command the CLI does not have."""
    return {key: gate_op_of(key, monkeypatch, tmp_path) for key in block_rules.PLATFORM}


def test_the_conversion_reads_the_cli_and_knows_a_command_it_does_not_have(converted):
    assert converted[("eval", "last-result")] == "eval.last_result"
    assert converted[("layer", "commit-loop")] == "layer.commit_loop"
    # The CLI's command is lease state; PLATFORM's lease status is not a command, so it converts to nothing.
    assert converted[("lease", "status")] is None


def test_a_copied_place_is_the_one_platform_gives_and_names_the_command_the_cli_sends_it_as(converted):
    for op, key in gate_places.COPIED.items():
        assert key in block_rules.PLATFORM, (op, key)
        assert converted[key] == op, (op, key, converted[key])
        assert gate_places.block(op) == (block_rules.PLATFORM[key]
                                         if block_rules.PLATFORM[key] != block_rules.SKIP else None)


def test_no_operation_platform_places_is_defined_again(converted):
    """Every PLATFORM command the CLI has is copied, never defined anew or declared placeless."""
    for key, op in converted.items():
        if op is None:
            continue
        assert gate_places.COPIED.get(op) == key, (key, op)
        assert op not in gate_places.DEFINED and op not in gate_places.NO_PLACE, (key, op)


def test_platform_commands_the_cli_does_not_have_are_reported_not_failed(converted, capsys):
    """``PLATFORM`` is frozen; an entry naming a command the CLI no longer has is reported here, and listed in
    docs/ACTIVITY.md's known list for the rules' next measurement. It does not turn this file red."""
    dead = sorted(" ".join(key) for key, op in converted.items() if op is None)
    with capsys.disabled():
        print("\nPLATFORM entries with no CLI command:", ", ".join(dead) or "none")
    assert all(op is None or op in gate_ops.every() for op in converted.values())


def test_the_docs_name_the_dead_entries_known_today(converted):
    docs = (Path(__file__).resolve().parents[1] / "docs/ACTIVITY.md").read_text(encoding="utf-8")
    for key in (("train", "start"), ("infer", "start"), ("lease", "status"), ("lease", "list")):
        assert converted[key] is None, key
        assert "`%s`" % " ".join(key) in docs, key


def test_every_operation_has_a_place_or_says_it_has_none_and_nothing_else_is_listed():
    every = set(gate_ops.every())
    copied, defined, none = set(gate_places.COPIED), set(gate_places.DEFINED), set(gate_places.NO_PLACE)
    assert not (copied & defined) and not (copied & none) and not (defined & none)
    assert copied | defined | none == every, {"missing": sorted(every - (copied | defined | none)),
                                              "extra": sorted((copied | defined | none) - every)}
    assert (len(copied), len(defined), len(none)) == (25, 23, 25)


def test_the_operations_refused_to_the_agent_are_the_ones_the_gate_refuses():
    refused = {op for op in gate_ops.every() if gate_ops.is_sealed(op.replace("*", "x"))}
    assert refused == {op for op, (place, _) in gate_places.DEFINED.items() if place == gate_places.REFUSED}
    for op in ("eval.score", "heval", "heval.anything"):
        answer = agent_gate.AgentGateHandler(None).handle({"op": op})
        assert answer["ok"] is False and "Host-only" in answer["error"]["message"], answer
        assert gate_places.refused(op)


def _run(tmp_path: Path, lines: list[dict]) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "gate_audit.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return run


def test_the_0610_gate_audit_replays_observe_experiment_observe_by_definition(tmp_path):
    """The real run's 44 gate calls (``iea37-uiverify-202611220610``, fields cut to time, op, ok and error)."""
    lines = [json.loads(line) for line in (FIXTURES / "gate_audit_iea37_0610.jsonl").read_text().splitlines()]
    rows = [row for row in read_run(_run(tmp_path, lines))["rows"] if row["kind"] == GATE]
    assert len(rows) == 44
    places = [(row["name"], row["where"].get("position"), row["where"]["how_known"]) for row in rows]
    assert places[:4] == [("loop.describe", None, UNKNOWN), ("layer.describe", None, UNKNOWN),
                          ("eval.task_view", "observe", DEFINED), ("eval.submit_reference", "experiment", DEFINED)]
    assert all(known == DEFINED for name, _, known in places if name not in ("loop.describe", "layer.describe",
                                                                                "describe"))
    blocks = [position for _, position, _ in places if position]
    runs = [block for block, _ in itertools.groupby(blocks)]
    # task view, the reference, its waits, the attempt, its waits, the final request, then the last looks.
    assert runs == ["observe", "experiment", "observe", "experiment", "observe", "experiment", "observe"]


def test_a_refused_operation_is_a_refusal_in_the_gate_s_own_words_with_no_block(tmp_path):
    lines = []
    for op in ("eval.score", "heval.run"):
        answer = agent_gate.AgentGateHandler(None).handle({"op": op})
        # As the gate's audit writes it: the error type and the message, cut at 240.
        lines.append({"ts": "2026-11-22T06:03:14Z", "op": op, "ok": False,
                      "error_type": answer["error"]["type"], "error": answer["error"]["message"][:240]})
    rows = [row for row in read_run(_run(tmp_path, lines))["rows"] if row["kind"] == GATE]
    for row, line in zip(rows, lines):
        assert row["status"] == DENIED and row["where"].get("position") is None, row
        assert line["error"] in row["error"] and "Host-only" in row["error"], row["error"]


DEFINED_PROBE = r"""
const UI = globalThis.MultivacRsiUI, out = {};
const big = new El("svg", "svg-namespace"), small = new El("svg", "svg-namespace");
const place = { block: "observe", how_known: "defined", position: "observe" };
UI.ring(big, { ring: place, lap: 1, laps: [] });
UI.miniRing(small, place, 1);
const stream = new El("div"), conv = new UI.Conversation(stream);
conv.apply({ gen: 1, full: true, removed: [], inferred: {}, rows_upsert: [
  { id: "g1", row: { kind: "gate", name: "eval.wait", started_at: "2026-11-22T06:04:10Z", status: "ok",
                     where: { position: "observe", how_known: "defined" } } },
  { id: "g2", row: { kind: "gate", name: "eval.score", started_at: "2026-11-22T06:04:11Z", status: "denied",
                     outcome: "failed", outcome_word: "refused",
                     error: "LeaseRejected: agent gate refuses sealed eval op 'eval.score'; Host-only (multivac_rsi.heval)",
                     where: {} } }] });
const row = id => stream.children.find(e => e.dataset.id === id);
const dot = svg => svg.all().filter(e => e.tagName === "circle").map(e => e.getAttribute("stroke-dasharray"));
out.ring = dot(big); out.mini = dot(small);
out.words = big.all().map(e => e.textContent).filter(Boolean);
out.g1 = { title: row("g1").title, text: row("g1").all().map(e => e.textContent).join(" ") };
out.g2 = { text: row("g2").all().map(e => e.textContent).join(" "), block: row("g2").dataset.block };
out.last = conv.lastPlace();
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(__import__("shutil").which("node") is None, reason="no node on this machine")
def test_a_defined_place_is_drawn_solid_and_named_and_a_refusal_shows_the_gate_s_words(tmp_path):
    import subprocess

    from multivac_rsi.runs_web import RING_COMPONENTS
    from tests.test_runs_web_ring import DOM_SHIM
    script = tmp_path / "probe.js"
    script.write_text(DOM_SHIM + RING_COMPONENTS + DEFINED_PROBE, encoding="utf-8")
    done = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    drawn = json.loads(done.stdout)
    assert drawn["ring"] == [None] and drawn["mini"] == [None], drawn          # solid, as recorded
    assert "platform operation · by definition" in drawn["words"]
    assert drawn["g1"]["title"] == "platform operation · by definition"
    assert "observe (by definition)" in drawn["g1"]["text"]
    assert "refused: LeaseRejected: agent gate refuses sealed eval op" in drawn["g2"]["text"]
    assert "Host-only" in drawn["g2"]["text"] and "denied" not in drawn["g2"]["text"] and drawn["g2"]["block"] == ""
    assert drawn["last"] == {"block": "observe", "how_known": "defined"}


def test_a_card_s_place_is_the_latest_gate_operation_by_definition_when_no_call_was_inferred(tmp_path):
    from multivac_rsi.activity import feed as feeds
    lines = [json.loads(line) for line in (FIXTURES / "gate_audit_iea37_0610.jsonl").read_text().splitlines()]
    feed = feeds.Feed(_run(tmp_path, lines[:4]))
    assert feed.refresh()
    assert feed.last_place() == {"block": "experiment", "how_known": "defined", "at": "2026-11-22T06:03:25.000Z"}
    assert feed.last_inferred() is None
