"""Which of the three blocks each tool call was doing -- inferred by rule, and kept apart from what was recorded.

A tool call's row says what the Agent ran; nothing the platform records says whether that call was
gathering information (observe), changing what the Agent builds (change) or running it (experiment).
:mod:`rsiplat.activity.block_rules` answers that by rule, or answers unknown. Its answers are not records,
so they are never written into a row: :func:`rsiplat.activity.read_run` puts them beside the rows, in a
section of their own (:data:`SCHEMA`)::

    {"schema", "rule_version", "measured", "engines": {engine: {"on": true} | {"on": false, "why": ...}},
     "labels": {...}, "reliability": {...},   # reliability only while the rules are the ones measured
     "calls": [{"seq", "inferred": true, "block", "rule", "rule_version", "engine"}, ...]}

``block`` is ``observe``, ``change``, ``experiment`` or ``unknown`` -- unknown when the rules cannot tell,
never a guess and never another rule's answer. ``rule`` is the id of the rule that decided.

A call's ``seq`` is the ``seq`` of its row **in the same read_run answer** and means nothing outside it:
rows are numbered afresh on every read, so a section is only ever matched to the rows it came with.

The rules are on for an engine only when two things hold. The engine is one the rules were measured on
(:data:`MEASURED`; the engine is the row's ``engine``, the field the measurement's sampling frame used),
and the two source files the measurement ran -- the rule table and :mod:`rsiplat.activity.block_inputs`,
which says what the rules read -- are byte for byte the ones measured (sha256, read once at import). A
change to either file turns every engine off until it is measured again; so does a file that cannot be
read, since then its version cannot be checked.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from rsiplat.activity import block_inputs, block_rules

SCHEMA = "multivac_rsi.activity.inferred.v1"
UNKNOWN = "unknown"
#: A tool row whose ``engine`` is empty is reported under this name.
NO_ENGINE = "(no engine)"

#: What was measured (round 3, 2026-11-21): the sha256 of the two source files the measurement ran, the
#: engines it qualified, and what it found. The numbers are the measurement's own, not recomputed here.
#: The rule table measured was the frozen rules_v3.py (sha256 3c0c57ccb112f744...); block_rules.py is that
#: file with one docstring changed (tests/test_activity_inferred.py turns it back and checks the bytes).
MEASURED = {
    "measured": "round3-20261121",
    "sources": {
        "block_rules.py": "47290b7222238ea6d41de5f457b273249707288929c2ca958cdc08b840d8dabb",
        "block_inputs.py": "cd177d79315c67040bc8b3219f8dea917e759b7132a352b1540a38659b6ac8d3",
    },
    "engines": {"claude-code": True, "codex": True, "dsh": True, "opencode": True, "pi": True},
    "reliability": {
        "compared_with": "a labelling model's judgement under the same written guide (agreement, not correctness)",
        "overall": {"agree_pct": 96.8, "interval_pct": [93.3, 98.5],
                    "weighted_by": {"dsh": 61.7, "codex": 27.0, "claude-code": 9.9, "pi": 0.9, "opencode": 0.5},
                    "unknown": {"calls": 160, "of": 600}},
        "engines": {
            "claude-code": {"inferred_checked": 93, "agreed": 88, "unknown_of_clear_pct": 23.1},
            "codex": {"inferred_checked": 88, "agreed": 86, "unknown_of_clear_pct": 11.1},
            "dsh": {"inferred_checked": 89, "agreed": 86, "unknown_of_clear_pct": 27.0},
            "opencode": {"inferred_checked": 91, "agreed": 90, "unknown_of_clear_pct": 21.6},
            "pi": {"inferred_checked": 76, "agreed": 76, "unknown_of_clear_pct": 33.9},
        },
    },
}

LABELS = {
    "inferred": "inferred (rule action-block v3, not recorded)",
    "unknown": "unknown — the rules could not tell which block this call is",
}
CHANGED = "inference off for {engine}: the rule table changed after it was measured; re-measure before turning it on"
NOT_MEASURED = "inference off for {engine}: not measured"
SWITCHED_OFF = "inference off for {engine}: switched off in the measurement table"
UNREADABLE = ("inference off for {engine}: the rule source files cannot be read, so their version cannot be "
              "checked")


def source_shas(modules=(block_rules, block_inputs)) -> dict[str, str | None]:
    """``{file name: sha256 of its bytes}`` for each module's source file; None for one that cannot be read.

    A module loaded from a ``.pyc`` alone, or from inside a zip, has no ``.py`` file to read: None.
    """
    found: dict[str, str | None] = {}
    for module in modules:
        name = module.__name__.rsplit(".", 1)[-1] + ".py"
        path = getattr(module, "__file__", None) or ""
        try:
            if not path.endswith(".py"):
                raise OSError(path)
            found[name] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            found[name] = None
    return found


#: The sources this process runs, read once.
SOURCES = source_shas()


def rule_version(sources: dict[str, str | None] | None = None) -> str:
    """``action-block/3@<rules sha8>+<inputs sha8>``: the rules and what they read, as this process runs them."""
    sources = SOURCES if sources is None else sources

    def short(name):
        return (sources.get(name) or "unreadable")[:8]

    return "%s/%d@%s+%s" % (block_rules.RULE_ID, block_rules.VERSION, short("block_rules.py"),
                            short("block_inputs.py"))


def engine_states(engines, sources: dict[str, str | None] | None = None) -> dict[str, dict]:
    """``{engine: {"on": True} | {"on": False, "why": ...}}`` for every measured engine and every one in ``engines``."""
    sources = SOURCES if sources is None else sources
    measured = MEASURED["sources"]
    unreadable = any(sources.get(name) is None for name in measured)
    changed = any(sources.get(name) != sha for name, sha in measured.items())
    states = {}
    for engine in sorted(set(MEASURED["engines"]) | set(engines)):
        if engine not in MEASURED["engines"]:
            why = NOT_MEASURED
        elif not MEASURED["engines"][engine]:
            why = SWITCHED_OFF
        elif unreadable:
            why = UNREADABLE
        elif changed:
            why = CHANGED
        else:
            states[engine] = {"on": True}
            continue
        states[engine] = {"on": False, "why": why.format(engine=engine)}
    return states


def infer(rows: list[dict], for_rules: dict | None = None, *, sources: dict[str, str | None] | None = None) -> dict:
    """The inferred section for the rows of one read_run answer.

    ``for_rules`` maps a row's ``seq`` to the fields the rules read when they differ from the row's own
    (read_run gives them when its display limits are not the shape the rules were measured at).
    """
    sources = SOURCES if sources is None else sources
    tools = [row for row in rows if row.get("kind") == "tool"]
    states = engine_states({row.get("engine") or NO_ENGINE for row in tools}, sources)
    version = rule_version(sources)
    calls = []
    for row in tools:
        engine = row.get("engine") or NO_ENGINE
        if not states[engine]["on"]:
            continue
        view = (for_rules or {}).get(row["seq"])
        tool, command, args, output = block_inputs.call_inputs(row if view is None else {**row, **view})
        # block_rules keeps a module-level list (_FIRED) that explain() clears and refills on every call: a trace
        # for explain_full, which nothing here calls. The answer explain() returns does not read it.
        block, rule = block_rules.explain(tool, command, args=args, output=output)
        calls.append({"seq": row["seq"], "inferred": True, "block": block or UNKNOWN, "rule": rule,
                      "rule_version": version, "engine": engine})
    section = {"schema": SCHEMA, "rule_version": version, "measured": MEASURED["measured"], "engines": states,
               "labels": dict(LABELS)}
    if any(state["on"] for state in states.values()):
        section["reliability"] = MEASURED["reliability"]
    section["calls"] = calls
    return section


def counts(section: dict, rows: list[dict]) -> dict:
    """What a summary says about a section: calls inferred, how many unknown, which engines with calls were off."""
    with_calls = {row.get("engine") or NO_ENGINE for row in rows if row.get("kind") == "tool"}
    return {"calls": len(section["calls"]),
            "unknown": sum(1 for call in section["calls"] if call["block"] == UNKNOWN),
            "engines_off": sorted(engine for engine in with_calls if not section["engines"][engine]["on"])}
