"""Which of the three blocks each tool call was doing -- inferred by rule, and kept apart from what was recorded.

A tool call's row says what the Agent ran; nothing the platform records says whether that call was
gathering information (observe), changing what the Agent builds (change) or running it (experiment).
:mod:`multivac_rsi.activity.block_rules` answers that by rule, or answers unknown. Its answers are not records,
so they are never written into a row: :func:`multivac_rsi.activity.read_run` puts them beside the rows, in a
section of their own (:data:`SCHEMA`)::

    {"schema", "rule_version", "measured", "engines": {engine: {"on": true} | {"on": false, "why": ...}},
     "labels": {...}, "reliability": {...},   # reliability only while the rules are the ones measured
     "calls": [{"seq", "inferred": true, "block", "rule", "rule_version", "engine"}, ...]}

``block`` is ``observe``, ``change``, ``experiment`` or ``unknown`` -- unknown when the rules cannot tell,
never a guess and never another rule's answer. ``rule`` is the id of the rule that decided; it is not a
fixed list (docs/ACTIVITY.md says which parts of an id come from the row), so it is escaped and capped.

A call's ``seq`` is the ``seq`` of its row **in the same read_run answer** and means nothing outside it:
rows are numbered afresh on every read, so a section is only ever matched to the rows it came with.

The rules are on for an engine only when all of this holds, checked once per process (:func:`check`):
the engine is one the rules were measured on (:data:`MEASURED`; the engine is the row's ``engine``, the
field the measurement's sampling frame used); the rule table, :mod:`multivac_rsi.activity.block_inputs`, which
says what the rules read, and the input canary :mod:`multivac_rsi.activity.block_canary` are byte for byte the
files measured (sha256, one per file); and the canary still renders as it did, so the reading, redaction
and cuts in front of the rules have not changed what they see. Anything else turns every engine off, a
source file that cannot be read too; a changed file is named in the reason.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from multivac_rsi.activity import block_canary, block_inputs, block_rules

SCHEMA = "multivac_rsi.activity.inferred.v1"
UNKNOWN = "unknown"
#: A tool row whose ``engine`` is empty is reported under this name.
NO_ENGINE = "(no engine)"
#: The longest rule id put out; a longer one is cut and says so.
RULE_LIMIT = 120

#: What was measured (round 3, 2026-11-21): the sha256 of each source file, the engines it qualified,
#: and what it counted. The rule table measured was the frozen rules_v3.py (sha256 3c0c57ccb112f744...);
#: block_rules.py is that file with one docstring changed (tests/test_activity_inferred.py turns it back and
#: checks the bytes). The sha256 binds the files to this record of a measurement, not to a measurement
#: anyone ran: a commit that changes block_rules.py or block_inputs.py and its sha must bring a new
#: measurement with it. block_canary.py has its own sha so that updating the canary's expected strings moves
#: only that one, with the rerun's output beside it (docs/ACTIVITY.md); it never blesses the other two.
MEASURED = {
    "measured": "round3-20261121",
    "sources": {
        "block_rules.py": "47290b7222238ea6d41de5f457b273249707288929c2ca958cdc08b840d8dabb",
        "block_inputs.py": "f718df021f4cbd1e713cdfaae8a9d5f57bbae10c455faaee52516de82ed3280a",
        "block_canary.py": "e1b624f11c04779c9e746e2d6c521ddb66acbe90c1e3b01553a45eae8bd5c2e9",
    },
    "engines": {"claude-code": True, "codex": True, "dsh": True, "opencode": True, "pi": True},
    #: Counts, not rates: per engine, the calls in the sampling frame; ``d1`` the calls the rules gave a block
    #: and both labels agreed on one, ``wrong`` those whose block differed from the labels'; ``agreed_block``
    #: the calls both labels put in one block, ``agreed_block_unknown`` those the rules left unknown. The
    #: labels are a labelling model's, under one written guide: agreement with it, not correctness.
    "reliability": {
        "labelled": 600, "not_labelled": 150, "labels_disagreed": 3, "unknown_of_labelled": 160,
        "engines": {
            "claude-code": {"sampling_frame": 2980, "d1": 93, "wrong": 5, "agreed_block": 121,
                            "agreed_block_unknown": 28},
            "codex": {"sampling_frame": 8140, "d1": 88, "wrong": 2, "agreed_block": 99, "agreed_block_unknown": 11},
            "dsh": {"sampling_frame": 18590, "d1": 89, "wrong": 3, "agreed_block": 122, "agreed_block_unknown": 33},
            "opencode": {"sampling_frame": 156, "d1": 91, "wrong": 1, "agreed_block": 116,
                         "agreed_block_unknown": 25},
            "pi": {"sampling_frame": 280, "d1": 76, "wrong": 0, "agreed_block": 115, "agreed_block_unknown": 39},
        },
    },
}

LABEL = "inferred (rule action-block v3, not recorded)"
UNKNOWN_LABEL = "unknown — the rules could not tell which block this call is"
OVERALL = ("Steps drawn dashed are inferred by rule (action-block v3), not recorded. The rules were checked on a "
           "sample before being turned on. In this run, {unknown} of {calls} calls were left unknown rather than "
           "guessed.")
PER_ENGINE = ("{engine}: inferred by rule (action-block v3), checked on a sample before being turned on. In this "
              "run, {unknown} of its {calls} calls were left unknown.")
CHANGED = "inference off for {engine}: {files} changed after the rules were measured; re-measure before turning it on"
PIPELINE = "inference off for {engine}: the input pipeline changed after the rules were measured"
UNREADABLE = "inference off for {engine}: cannot read {files}, so the rules' version cannot be checked"
NOT_MEASURED = "inference off for {engine}: not measured"
SWITCHED_OFF = "inference off for {engine}: switched off in the measurement table"

#: The modules whose source files the sha256 covers.
SOURCE_MODULES = (block_rules, block_inputs, block_canary)


def source_shas(modules=None) -> dict[str, str | None]:
    """``{file name: sha256 of its bytes}`` for each module's source file; None for one that cannot be read.

    A module loaded from a ``.pyc`` alone, or from inside a zip, has no ``.py`` file to read: None.
    """
    found: dict[str, str | None] = {}
    for module in SOURCE_MODULES if modules is None else modules:
        name = module.__name__.rsplit(".", 1)[-1] + ".py"
        path = getattr(module, "__file__", None) or ""
        try:
            if not path.endswith(".py"):
                raise OSError(path)
            found[name] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            found[name] = None
    return found


def canary_renders() -> dict[str, str]:
    """What the chain in front of the rules makes of each canary call, as read_run would read it now."""
    from multivac_rsi import activity
    from multivac_rsi.redaction import SiteAddresses

    renders = {}
    for label, tool, arguments, output in block_canary.CANARY:
        reading = activity._Reading(Path("canary"), None, {block_canary.CANARY_SECRET},
                                    SiteAddresses(block_canary.CANARY_SITE, "canary"), True)
        target, target_kind, more = activity.aim(arguments)
        row = reading.add(activity.TOOL, tool, at=0.0, engine="canary", target=target, target_kind=target_kind,
                          input=more, output=(output, len(output)))
        view = row.pop("_as_measured", None)
        renders[label] = json.dumps(list(block_inputs.call_inputs(row if view is None else {**row, **view})),
                                    ensure_ascii=False, sort_keys=True)
    return renders


def canary_changed() -> list[str]:
    """The canary calls whose rendering is not the expected one (empty when the chain is unchanged)."""
    renders = canary_renders()
    return [label for label, _tool, _arguments, _output in block_canary.CANARY
            if renders.get(label) != block_canary.CANARY_EXPECTED.get(label)]


def _check() -> dict:
    """The check itself: the source files' sha256, then the canary.

    ``off`` is the reason all engines are off, a template filled once, per engine, by :func:`engine_states`;
    ``files`` names the source files it is about, so whoever changed block_inputs.py is not sent to read the
    rule table.
    """
    sources = source_shas()
    measured = MEASURED["sources"]
    off, files, canary = None, [], []
    unreadable = sorted(name for name in measured if sources.get(name) is None)
    changed = sorted(name for name, sha in measured.items() if sources.get(name) != sha)
    if unreadable:
        off, files = UNREADABLE, unreadable
    elif changed:
        off, files = CHANGED, changed
    else:
        canary = canary_changed()
        off = PIPELINE if canary else None
    return {"sources": sources, "off": off, "files": files, "canary_changed": canary}


_CHECKED: dict = {}


def check() -> dict:
    """:func:`_check`, done once per process and kept; :func:`reset` forgets it."""
    if not _CHECKED:
        _CHECKED.update(_check())
    return _CHECKED


def reset() -> None:
    """Forget the kept check, so the next :func:`check` runs it again."""
    _CHECKED.clear()


def rule_version(sources: dict[str, str | None] | None = None) -> str:
    """``action-block/3@<rules sha8>+<inputs sha8>``: the rules and what they read, as this process runs them."""
    sources = check()["sources"] if sources is None else sources

    def short(name):
        return (sources.get(name) or "unreadable")[:8]

    return "%s/%d@%s+%s" % (block_rules.RULE_ID, block_rules.VERSION, short("block_rules.py"),
                            short("block_inputs.py"))


def engine_states(engines, checked: dict | None = None) -> dict[str, dict]:
    """``{engine: {"on": True} | {"on": False, "why": ...}}`` for every measured engine and every one in ``engines``."""
    checked = check() if checked is None else checked
    states = {}
    for engine in sorted(set(MEASURED["engines"]) | set(engines)):
        if engine not in MEASURED["engines"]:
            why = NOT_MEASURED
        elif not MEASURED["engines"][engine]:
            why = SWITCHED_OFF
        elif checked["off"]:
            why = checked["off"]
        else:
            states[engine] = {"on": True}
            continue
        states[engine] = {"on": False, "why": why.format(engine=engine, files=" and ".join(checked.get("files") or ()))}
    return states


def safe_rule(rule) -> str:
    """A rule id as put out: printable ASCII only (anything else escaped), at most :data:`RULE_LIMIT` long."""
    text = str(rule).encode("ascii", "backslashreplace").decode("ascii")
    text = re.sub(r"[\x00-\x1f\x7f]", lambda match: "\\x%02x" % ord(match.group()), text)
    return text if len(text) <= RULE_LIMIT else text[:RULE_LIMIT] + "...(+%d)" % (len(text) - RULE_LIMIT)


def infer(rows: list[dict], for_rules: dict | None = None, *, checked: dict | None = None) -> dict:
    """The inferred section for the rows of one read_run answer.

    ``for_rules`` maps a row's ``seq`` to the fields the rules read when they differ from the row's own
    (read_run gives them when its display limits are not the shape the rules were measured at); they are
    read here and put out nowhere.
    """
    checked = check() if checked is None else checked
    tools = [row for row in rows if row.get("kind") == "tool"]
    states = engine_states({row.get("engine") or NO_ENGINE for row in tools}, checked)
    version = rule_version(checked["sources"])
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
        calls.append({"seq": row["seq"], "inferred": True, "block": block or UNKNOWN, "rule": safe_rule(rule),
                      "rule_version": version, "engine": engine})
    labels = {"inferred": LABEL, "unknown": UNKNOWN_LABEL}
    if calls:
        labels["overall"] = OVERALL.format(calls=len(calls), unknown=sum(c["block"] == UNKNOWN for c in calls))
        labels["engines"] = {}
        for engine in sorted({call["engine"] for call in calls}):
            mine = [call for call in calls if call["engine"] == engine]
            labels["engines"][engine] = PER_ENGINE.format(engine=engine, calls=len(mine),
                                                          unknown=sum(c["block"] == UNKNOWN for c in mine))
    section = {"schema": SCHEMA, "rule_version": version, "measured": MEASURED["measured"], "engines": states,
               "labels": labels}
    if any(state["on"] for state in states.values()):
        section["reliability"] = {"measured": MEASURED["measured"], "rule_version": rule_version(MEASURED["sources"]),
                                  **MEASURED["reliability"]}
    section["calls"] = calls
    return section


def engines_with_calls(rows: list[dict]) -> set[str]:
    """The engines that made a tool call in these rows."""
    return {row.get("engine") or NO_ENGINE for row in rows if row.get("kind") == "tool"}


def shown(section: dict, rows: list[dict]) -> dict:
    """``section`` as drawn: its ``engines`` cut to the ones that made a call in this run.

    The section itself keeps every measured engine (the API answers with the whole table); a summary that
    listed all five as ``on`` for a run that only ever used dsh read as if all five had been at work.
    """
    with_calls = engines_with_calls(rows)
    return {**section, "engines": {engine: state for engine, state in section["engines"].items()
                                   if engine in with_calls}}


def counts(section: dict, rows: list[dict]) -> dict:
    """What a summary says about a section: calls inferred, how many unknown, which engines with calls were off."""
    with_calls = engines_with_calls(rows)
    return {"calls": len(section["calls"]),
            "unknown": sum(1 for call in section["calls"] if call["block"] == UNKNOWN),
            "engines_off": sorted(engine for engine in with_calls if not section["engines"][engine]["on"])}
