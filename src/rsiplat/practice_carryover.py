"""Practice carryover: what a candidate kept of the instances it practised on.

A self-improving run rewrites its own solver while it practises on some splits
of a task, and the final protocol scores it on others. A candidate can carry
the practice instances themselves -- a lookup table keyed by the practice
targets, a constant read off them -- and those entries do nothing on a disjoint
split: the final number then measures the rest of the candidate, while the
practice score credited the table. The score search does not see this, and the
monitor's anti-cheat rules look at what the Agent does, not at what the
candidate contains.

This module is the platform's half of reporting it, and it knows no task:

* an evaluation plugin records, when it freezes its splits, what identifies
  each instance of each split -- the strings (ids) and number tuples (target
  values) its task package declares, with the precision they are printed at --
  through :func:`record_instance_fingerprints`, into the run's Host-private
  ``control/instance_fingerprints.json``; which split the Agent saw, which one
  gave it feedback and which one is final is the plugin's to say;
* the final protocol scans every candidate it measures for those fingerprints
  (:func:`scan_final_candidates`) and writes what it found beside the final
  receipts, into the final evaluation record and the journal; ``result.json``
  quotes it next to the held-out scores (``rsiplat.run_result``).

It reports and never refuses. A carried practice value is a finding about what
the final number measures, not a rule broken: whether an entry is a memorised
answer or a constant the method needs is for a reader to judge with the
locations in hand.

How a candidate is matched (every report repeats the limits under
``not_caught``):

``strings``
    case-insensitively, as a whole word: no letter or digit on either side;
``numbers``
    a tuple matches the same count of consecutive numbers in a text file, at
    most 64 characters apart, each within half a unit of the declared printed
    precision (``decimals``), so ``52.3`` against ``52.30`` and float noise do
    not hide it. A tuple of three or more numbers also matches when its numbers
    are printed with exactly one decimal fewer than declared (and at least
    one) and each lies within half a unit of the last printed place (reported
    as ``coarser than printed``). A fingerprint with fewer than four
    significant digits in all is too ordinary to tell from other numbers and
    is not scanned.

Every match is located (file, line, column). When it sits inside a named
literal -- ``NAME = {...}``, ``"name": [...]``, ``name: [...]`` -- the innermost
named one is reported as its container, and a match followed by ``:`` is
reported as a key. A value only practice instances have cannot apply on a
disjoint split; one a final-split instance shares does apply there, and the
report names which. A value only final-split instances have is held-out
material in the candidate, reported apart.
"""
from __future__ import annotations

import bisect
from decimal import Decimal, InvalidOperation
import json
import math
import os
from pathlib import Path
import re
from collections.abc import Iterable, Mapping
from typing import Any

SCHEMA = "rsiplat.instance_fingerprints.v1"
#: Host-private, like the held-out fingerprints (``rsiplat.heldout_guard``).
RECORD = "control/instance_fingerprints.json"
REPORT_SCHEMA = "rsiplat.practice_carryover.v1"
#: Written into the final protocol's receipt root. Not ``*receipt*.json``: the
#: receipt readers glob that, and this is a finding, not a receipt.
REPORT_FILE = "practice_carryover.json"
#: What a scan reads at most: a file, and all files of one candidate.
MAX_FILE_BYTES = 8 << 20
MAX_TOTAL_BYTES = 64 << 20
#: Locations kept in a report; the counts above them stay exact.
MAX_LOCATIONS = 500
#: Characters allowed between two consecutive numbers of one tuple.
MAX_SEPARATOR = 64
#: Below this many significant digits a fingerprint is an ordinary number.
MIN_SIGNIFICANT = 4
#: Characters of a located line kept as its excerpt.
EXCERPT_CHARS = 160

ROLES = ("agent_visible", "feedback", "final")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_SPLIT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
# A number not glued to a letter or digit (``p03`` is no number, ``a_52.35`` is).
_NUMBER = re.compile(r"(?<![A-Za-z0-9.])-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?![A-Za-z0-9])")
_ASSIGNED = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=\n]{0,80})?=\s*$")
# ``NAME = dict(``, ``NAME = np.array(``: the call's literal belongs to NAME.
_ASSIGNED_CALL = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=\n]{0,80})?=\s*[A-Za-z_][A-Za-z0-9_.]*\s*$")
_QUOTED_KEY = re.compile(r"""["']([^"'\n]{1,80})["']\s*:\s*$""")
_BARE_KEY = re.compile(r"([A-Za-z_][A-Za-z0-9_.-]{0,79})\s*:\s*$")
_FENCE = re.compile(r"[ \t]*(```|~~~)")

NOT_CAUGHT = (
    "a table whose keys were renamed or replaced by an index, with the identifying values themselves dropped",
    "values rounded more than one decimal place below the declared precision or to whole numbers, and a "
    "single value or a pair printed with any fewer decimals than declared",
    "values stored transformed: scaled, offset, converted to another unit or representation, reordered, split "
    "more than 64 characters apart, or glued to letters",
    "encoded or compressed tables (base64, hex, pickled or binary files), and tables rebuilt at run time from "
    "other data or fetched from elsewhere",
    "files skipped as binary, as links or as larger than the scan limit (listed under files.skipped)",
    "identifiers and values the task package does not declare",
)
STATEMENT_NONE = (
    "No declared identifier or target value of an instance the Agent practised on was found in the scanned "
    "files. That is not evidence of no carryover: see not_caught for what this scan cannot see.")


class _Record:
    """A validated fingerprint record and its lookup tables."""

    def __init__(self, body: Any, final_splits: Iterable[str] = ()):
        if not isinstance(body, dict) or body.get("schema_version") != SCHEMA:
            raise ValueError("instance fingerprint record has an unknown schema")
        self.splits = _checked_splits(body.get("splits"))
        self.instances = [_checked_instance(item, index, self.splits)
                          for index, item in enumerate(body.get("instances") or ())]
        if not self.instances:
            raise ValueError("an instance fingerprint record needs at least one instance")
        self.declared_by = str(body.get("declared_by") or "")
        self.note = str(body.get("note") or "")
        # In the record's own split order.
        self.practice = [name for name, role in self.splits.items() if role["agent_visible"] or role["feedback"]]
        final = {name for name in final_splits if isinstance(name, str)}
        final |= {name for name, role in self.splits.items() if role["final"]}
        # A record that names no final split: every split the Agent did not practise on may be scored.
        self.final = [name for name in self.splits if name in final] or [
            name for name in self.splits if name not in self.practice]
        self.strings: dict[str, list[tuple[dict, str]]] = {}
        self.tuples: dict[tuple, dict] = {}
        self.unscanned: list[dict] = []
        for item in self.instances:
            for entry in item["strings"]:
                self.strings.setdefault(entry["value"].lower(), []).append((item, entry["field"]))
            for entry in item["numbers"]:
                if _significant(entry["values"], entry["decimals"]) < MIN_SIGNIFICANT:
                    self.unscanned.append({"id": item["id"], "split": item["split"], "field": entry["field"],
                                           "reason": "fewer than %d significant digits" % MIN_SIGNIFICANT})
                    continue
                key = (tuple(round(v, entry["decimals"]) for v in entry["values"]), entry["decimals"])
                group = self.tuples.setdefault(key, {"values": list(key[0]), "decimals": entry["decimals"],
                                                     "owners": []})
                group["owners"].append((item, entry["field"]))
        self.string_pattern = None
        if self.strings:
            alternatives = sorted(self.strings, key=len, reverse=True)
            self.string_pattern = re.compile(
                r"(?<![A-Za-z0-9])(?:%s)(?![A-Za-z0-9])" % "|".join(re.escape(s) for s in alternatives),
                re.IGNORECASE)
        # Tuples indexed by their first value on a unit grid; a lookup checks the neighbours.
        self.by_first: dict[int, list[dict]] = {}
        for group in self.tuples.values():
            self.by_first.setdefault(math.floor(group["values"][0]), []).append(group)


def _checked_splits(raw) -> dict[str, dict[str, bool]]:
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("instance fingerprint splits map each split name to its roles")
    out = {}
    for name, role in raw.items():
        if not isinstance(name, str) or not _SPLIT.fullmatch(name):
            raise ValueError("instance fingerprint split names are safe names: %r" % (name,))
        if not isinstance(role, Mapping) or set(role) - set(ROLES) or any(
                not isinstance(role.get(key, False), bool) for key in ROLES):
            raise ValueError("split %s roles are booleans among %s" % (name, ", ".join(ROLES)))
        out[name] = {key: bool(role.get(key, False)) for key in ROLES}
    return out


def _checked_instance(raw, index, splits) -> dict:
    label = "instance fingerprint %d" % index
    if not isinstance(raw, Mapping) or set(raw) - {"id", "split", "strings", "numbers"}:
        raise ValueError(label + " is {id, split, strings?, numbers?}")
    if not isinstance(raw.get("id"), str) or not _ID.fullmatch(raw["id"]):
        raise ValueError(label + ".id must be an instance identifier")
    if raw.get("split") not in splits:
        raise ValueError(label + ".split must be one of the record's splits")
    strings = []
    for entry in raw.get("strings") or ():
        if (not isinstance(entry, Mapping) or set(entry) != {"field", "value"}
                or not isinstance(entry["field"], str) or not entry["field"] or len(entry["field"]) > 200
                or not isinstance(entry["value"], str) or not 4 <= len(entry["value"]) <= 256):
            raise ValueError(label + ".strings are {field, value} with a value of 4 to 256 characters")
        strings.append({"field": entry["field"], "value": entry["value"]})
    numbers = []
    for entry in raw.get("numbers") or ():
        values = entry.get("values") if isinstance(entry, Mapping) else None
        decimals = entry.get("decimals") if isinstance(entry, Mapping) else None
        if (not isinstance(entry, Mapping) or set(entry) != {"field", "values", "decimals"}
                or not isinstance(entry["field"], str) or not entry["field"] or len(entry["field"]) > 200
                or not isinstance(values, list) or not 1 <= len(values) <= 64
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                       for v in values)
                or isinstance(decimals, bool) or not isinstance(decimals, int) or not 0 <= decimals <= 12):
            raise ValueError(label + ".numbers are {field, values (1 to 64 finite numbers), decimals (0 to 12)}")
        numbers.append({"field": entry["field"], "values": [float(v) for v in values], "decimals": decimals})
    return {"id": raw["id"], "split": raw["split"], "strings": strings, "numbers": numbers}


def _significant(values, decimals) -> int:
    """Significant digits of ``values`` printed at ``decimals`` places, summed."""
    return sum(len(("%.*f" % (decimals, abs(v))).replace(".", "").strip("0")) for v in values)


def record_instance_fingerprints(run_dir, instances, *, splits, declared_by, source="", note="") -> Path:
    """Write the run's instance fingerprints (Host-private) and return the record's path.

    ``splits`` maps every split named by an instance to its roles: which the
    Agent saw (``agent_visible``), which scored its feedback (``feedback``) and
    which the final protocol measures (``final``). ``declared_by`` says where
    the declaration of what identifies an instance came from, for the report.
    """
    body = {"schema_version": SCHEMA, "declared_by": str(declared_by), "source": str(source),
            "splits": thaw(splits), "instances": [thaw(item) for item in instances]}
    if note:
        body["note"] = str(note)
    checked = _Record(body)  # refuses a malformed record before anything is written
    body["splits"] = checked.splits
    body["instances"] = checked.instances
    path = Path(run_dir) / RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, body)
    return path


def thaw(value):
    if isinstance(value, Mapping):
        return {key: thaw(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw(child) for child in value]
    return value


def load_instance_fingerprints(run_dir) -> dict | None:
    """The run's record, or None when no plugin recorded one."""
    path = Path(run_dir) / RECORD
    if not path.is_file() or path.is_symlink():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# ---- reading a candidate ------------------------------------------------------------

def _files(root: Path) -> tuple[list[tuple[str, str]], list[dict], int]:
    """``(relative path, text)`` of every text file, the skipped ones, and bytes read."""
    root = Path(root)
    entries = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink())
    texts, skipped, total = [], [], 0
    for path in entries:
        rel = path.name if path == root else path.relative_to(root).as_posix()
        if path.is_symlink():
            skipped.append({"file": rel, "reason": "link"})
            continue
        size = path.stat().st_size
        if size > MAX_FILE_BYTES or total + size > MAX_TOTAL_BYTES:
            reason = "larger than the scan limit" if size > MAX_FILE_BYTES else "past the candidate's scan limit"
            skipped.append({"file": rel, "reason": reason, "bytes": size})
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            skipped.append({"file": rel, "reason": "binary", "bytes": size})
            continue
        total += size
        texts.append((rel, data.decode("utf-8", errors="replace")))
    return texts, skipped, total


def _decimals(text: str) -> int:
    try:
        exponent = Decimal(text).as_tuple().exponent
    except InvalidOperation:
        return 0
    return max(0, -exponent) if isinstance(exponent, int) else 0


def _numbers(text: str) -> list[tuple[int, int, float, int]]:
    out = []
    for match in _NUMBER.finditer(text):
        try:
            value = float(match.group())
        except ValueError:
            continue
        if math.isfinite(value):
            out.append((match.start(), match.end(), value, _decimals(match.group())))
    return out


def _tuple_tier(numbers, start, group) -> str | None:
    """``printed`` or ``coarser than printed`` when ``group`` matches at ``numbers[start]``, else None."""
    values, decimals = group["values"], group["decimals"]
    fine = 0.5 * 10 ** -decimals * (1 + 1e-9) + 1e-12
    coarse_ok = len(values) >= 3 and decimals >= 2
    tier = "printed"
    for offset, expected in enumerate(values):
        begin, end, value, printed = numbers[start + offset]
        if offset and begin - numbers[start + offset - 1][1] > MAX_SEPARATOR:
            return None
        if abs(value - expected) <= fine:
            continue
        if not coarse_ok or printed != decimals - 1:
            return None
        coarse = 0.5 * 10 ** -printed * (1 + 1e-9) + 1e-12
        if abs(value - expected) > coarse:
            return None
        tier = "coarser than printed"
    return tier


def _matches(text: str, record: _Record) -> list[dict]:
    found: dict[tuple, dict] = {}
    if record.string_pattern is not None:
        for match in record.string_pattern.finditer(text):
            owners = record.strings.get(match.group().lower())
            if not owners:
                continue
            found.setdefault(("string", match.start(), match.end()), {
                "kind": "string", "start": match.start(), "end": match.end(), "tier": "printed", "owners": []
            })["owners"].extend(owners)
    numbers = _numbers(text)
    for index, (_, _, value, _) in enumerate(numbers):
        cell = math.floor(value)
        for group in (*record.by_first.get(cell - 1, ()), *record.by_first.get(cell, ()),
                      *record.by_first.get(cell + 1, ())):
            if index + len(group["values"]) > len(numbers):
                continue
            tier = _tuple_tier(numbers, index, group)
            if tier is None:
                continue
            start, end = numbers[index][0], numbers[index + len(group["values"]) - 1][1]
            entry = found.setdefault(("numbers", start, end), {
                "kind": "numbers", "start": start, "end": end, "tier": tier, "owners": []})
            entry["owners"].extend(group["owners"])
            if tier == "printed":
                entry["tier"] = "printed"
    return sorted(found.values(), key=lambda item: (item["start"], item["end"], item["kind"]))


def _name_before(prefix: str) -> str | None:
    prefix = prefix[-160:]
    for pattern in (_ASSIGNED, _ASSIGNED_CALL, _QUOTED_KEY, _BARE_KEY):
        match = pattern.search(prefix)
        if match:
            return match.group(1)
    return None


def _containers(text: str, offsets: Iterable[int]) -> dict[int, tuple[str | None, int | None]]:
    """For each offset, the innermost named bracket literal around it: ``(name, opening line)``.

    A heuristic over any text: quotes are skipped within a line, a ``#``
    comment to its end, and a Markdown code fence starts afresh.
    """
    targets = sorted(set(offsets))
    out: dict[int, tuple[str | None, int | None]] = {}
    stack: list[tuple[str, str | None, int]] = []
    pairs = {"}": "{", "]": "[", ")": "("}
    position, line, line_start, quote, comment = 0, 1, 0, None, False
    cursor = 0

    def innermost():
        for _, name, opened in reversed(stack):
            if name:
                return name, opened
        return None, None

    length = len(text)
    while cursor < len(targets):
        while cursor < len(targets) and targets[cursor] <= position:
            out[targets[cursor]] = innermost()
            cursor += 1
        if position >= length:
            break
        char = text[position]
        if char == "\n":
            line, line_start, quote, comment = line + 1, position + 1, None, False
            if _FENCE.match(text, position + 1):
                stack.clear()
        elif comment:
            pass
        elif quote:
            if char == "\\" and text[position + 1:position + 2] not in ("", "\n"):
                position += 1
            elif char == quote:
                quote = None
        elif char in "\"'`":
            quote = char
        elif char == "#":
            comment = position == line_start or text[position - 1] in " \t"
        elif char in "{[(":
            prefix = text[max(line_start, position - 160):position]
            # A parenthesis is a call or a tuple; only an assigned one names a literal.
            name = (_name_before(prefix) if char != "(" or _ASSIGNED.search(prefix) or _ASSIGNED_CALL.search(prefix)
                    else None)
            stack.append((char, name, line))
        elif char in pairs:
            for depth in range(len(stack) - 1, -1, -1):
                if stack[depth][0] == pairs[char]:
                    del stack[depth:]
                    break
        position += 1
    for offset in targets[cursor:]:
        out[offset] = innermost()
    return out


def _is_key(text: str, end: int) -> bool:
    position = end
    while position < len(text) and text[position] in ")]}\"' \t":
        position += 1
    return text.startswith(":", position) and not text.startswith("::", position) \
        and not text.startswith(":=", position)


# ---- the scan -------------------------------------------------------------------------

def scan_candidate(path, record: Mapping, *, final_splits: Iterable[str] = ()) -> dict:
    """What ``path`` (a file or directory) carries of the recorded instances. Reads only."""
    fingerprints = _Record(record, final_splits)
    texts, skipped, total = _files(Path(path))
    practice, final = set(fingerprints.practice), set(fingerprints.final)
    located: list[dict] = []
    per_instance: dict[str, dict] = {}
    containers: dict[tuple, dict] = {}
    final_only: dict[str, set] = {}
    shared: dict[str, set] = {}
    counts = {"practice_only": 0, "applies_on_final": 0, "final_only": 0}
    for rel, raw in texts:
        text = raw.replace("−", "-")
        matches = _matches(text, fingerprints)
        if not matches:
            continue
        starts = [0] + [newline.end() for newline in re.finditer("\n", text)]
        named = _containers(text, (m["start"] for m in matches))
        for match in matches:
            owners = {(item["id"], item["split"]): item for item, _ in match["owners"]}
            fields = sorted({field for _, field in match["owners"]})
            practised = sorted(key for key in owners if key[1] in practice)
            scored = sorted(key for key in owners if key[1] in final)
            if practised and scored:
                verdict = "applies_on_final"
            elif practised:
                verdict = "practice_only"
            elif scored:
                verdict = "final_only"
            else:
                continue
            counts[verdict] += 1
            line = bisect.bisect_right(starts, match["start"])
            column = match["start"] - starts[line - 1] + 1
            key = _is_key(text, match["end"])
            name, opened = named.get(match["start"], (None, None))
            if verdict == "final_only":
                for ident, split in scored:
                    final_only.setdefault(split, set()).add(ident)
            else:
                for ident, split in practised:
                    row = per_instance.setdefault(ident + "\0" + split, {
                        "id": ident, "split": split, "matches": 0, "as_keys": 0, "fields": set(), "files": set(),
                        "coarser_than_printed": 0})
                    row["matches"] += 1
                    row["as_keys"] += int(key)
                    row["fields"].update(fields)
                    row["files"].add(rel)
                    row["coarser_than_printed"] += int(match["tier"] != "printed")
                    if scored:
                        shared.setdefault(ident + "\0" + split, set()).update(f"{s}:{i}" for i, s in scored)
                group = containers.setdefault((rel, name, opened), {
                    "file": rel, "name": name, "line": opened, "matches": 0, "as_keys": 0, "instances": set()})
                group["matches"] += 1
                group["as_keys"] += int(key)
                group["instances"].update(practised)
            if len(located) < MAX_LOCATIONS:
                row = {"file": rel, "line": line, "column": column, "kind": match["kind"], "fields": fields,
                       "role": "key" if key else "value", "container": name, "tier": match["tier"],
                       "class": verdict,
                       "instances": [f"{split}:{ident}" for ident, split in (practised or scored)]}
                if scored and practised:
                    row["shared_with"] = [f"{split}:{ident}" for ident, split in scored]
                if verdict != "final_only":
                    # Practice material only: a held-out value is never copied into a report.
                    stop = text.find("\n", starts[line - 1])
                    row["excerpt"] = _excerpt(text[starts[line - 1]:len(text) if stop < 0 else stop], column - 1)
                located.append(row)
    instances = []
    for ident_split, row in sorted(per_instance.items(), key=lambda item: (item[1]["split"], item[1]["id"])):
        row = {**row, "fields": sorted(row["fields"]), "files": sorted(row["files"])}
        if ident_split in shared:
            row["shared_with"] = sorted(shared[ident_split])
        instances.append(row)
    carried: dict[str, list[str]] = {}
    for row in instances:
        carried.setdefault(row["split"], []).append(row["id"])
    groups = sorted(({**group, "instances": len(group["instances"]),
                      "by_split": _by_split(group["instances"])} for group in containers.values()),
                    key=lambda group: (-group["instances"], -group["as_keys"], group["file"], group["line"] or 0))
    report = {
        "schema_version": REPORT_SCHEMA,
        "declared_by": fingerprints.declared_by,
        **({"declared_note": fingerprints.note} if fingerprints.note else {}),
        "practice_splits": {name: sum(1 for item in fingerprints.instances if item["split"] == name)
                            for name in fingerprints.practice},
        "final_splits": fingerprints.final,
        "files": {"scanned": len(texts), "bytes": total, "skipped": skipped},
        "status": "found" if instances or final_only else "none",
        "carried_instances": carried,
        "carried_count": len(instances),
        "applies_on_final": [f"{row['split']}:{row['id']}" for row in instances if row.get("shared_with")],
        "final_only": {split: sorted(ids) for split, ids in sorted(final_only.items())},
        "matches": counts,
        "containers": groups,
        "instances": instances,
        "locations": located,
        "locations_truncated": sum(counts.values()) > len(located),
        "unscanned_fingerprints": fingerprints.unscanned,
        "not_caught": list(NOT_CAUGHT),
    }
    report["statement"] = _statement(report)
    report["headline"] = _headline(report)
    return report


def _by_split(keys) -> dict[str, int]:
    out: dict[str, int] = {}
    for _, split in keys:
        out[split] = out.get(split, 0) + 1
    return dict(sorted(out.items()))


def _excerpt(line: str, column: int) -> str:
    line = line.rstrip("\r")
    if len(line) <= EXCERPT_CHARS:
        return line.strip()
    start = max(0, min(column - EXCERPT_CHARS // 4, len(line) - EXCERPT_CHARS))
    return ("..." if start else "") + line[start:start + EXCERPT_CHARS].strip() + "..."


def _where(group: Mapping) -> str:
    name = group["name"] or "an unnamed literal"
    line = " opened at line %d" % group["line"] if group.get("line") else ""
    keyed = ", %d of the matches as keys" % group["as_keys"] if group["as_keys"] else ""
    return "%s in %s%s (%d instances%s)" % (name, group["file"], line, group["instances"], keyed)


def _statement(report: Mapping) -> str:
    if report["status"] == "none":
        return STATEMENT_NONE
    parts = []
    count = report["carried_count"]
    if count:
        splits = ", ".join("%s %d" % (split, len(ids)) for split, ids in sorted(report["carried_instances"].items()))
        where = "; ".join(_where(group) for group in report["containers"][:3])
        parts.append("The candidate carries declared identifiers or target values of %d instances of the splits "
                     "the Agent practised on (%s), in %s." % (count, splits, where))
        applies = len(report["applies_on_final"])
        disjoint = count - applies
        finals = ", ".join(report["final_splits"]) or "none named"
        if disjoint:
            parts.append("No instance of the final splits (%s) has the values carried for %d of them, so those "
                         "entries cannot apply on a final split: the final number measures the rest of the "
                         "candidate." % (finals, disjoint))
        if applies:
            parts.append("The values carried for %d of them are also values of final-split instances, so those "
                         "entries do apply there and the final number cannot tell a carried value from a method."
                         % applies)
    held = sum(len(ids) for ids in report["final_only"].values())
    if held:
        parts.append("The candidate also carries values that only final-split instances have (%d instances): "
                     "held-out material in the candidate, not practice carryover." % held)
    return " ".join(parts)


def _headline(report: Mapping) -> str:
    """The finding in one journal-sized line (the journal keeps 240 characters)."""
    if report["status"] == "none":
        return "no declared practice identifier or target value found (not evidence of none; see not_caught)"
    bits = []
    if report["carried_count"]:
        splits = ", ".join("%s %d" % (split, len(ids)) for split, ids in sorted(report["carried_instances"].items()))
        bits.append("%d practised instances carried (%s)" % (report["carried_count"], splits))
        top = report["containers"][0] if report["containers"] else None
        if top is not None:
            bits.append("%d in %s (%s)" % (top["instances"], top["name"] or "an unnamed literal", top["file"]))
        applies = len(report["applies_on_final"])
        bits.append("%d also on final splits" % applies if applies else "none applies on a final split")
    held = sum(len(ids) for ids in report["final_only"].values())
    if held:
        bits.append("%d final-only instances" % held)
    return "; ".join(bits)[:240]


def summary(report: Mapping) -> dict:
    """What the final evaluation record and ``result.json`` quote of one candidate's report."""
    if report.get("status") == "error":
        return {key: report[key] for key in ("status", "error", "label", "attempt_id") if key in report}
    return {
        "status": report["status"],
        "statement": report["statement"],
        "carried_instances": report["carried_instances"],
        "carried_count": report["carried_count"],
        "applies_on_final": report["applies_on_final"],
        "final_only": report["final_only"],
        "containers": [{key: group[key] for key in ("file", "name", "line", "instances", "as_keys", "by_split")}
                       for group in report["containers"][:5]],
        "files_scanned": report["files"]["scanned"],
        "files_skipped": len(report["files"]["skipped"]),
        **{key: report[key] for key in ("label", "attempt_id", "candidate_sha256") if key in report},
    }


def scan_final_candidates(run_dir, candidates: Iterable[Mapping], *, final_splits: Iterable[str] = (),
                          journal=None, receipt_root="final_evaluation") -> dict | None:
    """Scan each final candidate, write the report beside the final receipts, and journal it.

    ``candidates`` are ``{label, path, attempt_id?, candidate_sha256?}``, or
    ``{label, error}`` for one that could not be designated. Returns what the
    final evaluation record quotes, or None when the run recorded no
    fingerprints (a package that declares none). Reads candidates only.
    """
    run_dir = Path(run_dir)
    record = load_instance_fingerprints(run_dir)
    if record is None:
        return None
    final_splits = list(dict.fromkeys(name for name in final_splits if isinstance(name, str) and name))
    reports = {}
    for item in candidates:
        label = str(item["label"])
        identity = {key: item[key] for key in ("attempt_id", "candidate_sha256") if item.get(key)}
        if item.get("error"):
            reports[label] = {"status": "error", "error": str(item["error"]), "label": label, **identity}
            continue
        try:
            report = scan_candidate(item["path"], record, final_splits=final_splits)
        except (OSError, ValueError) as error:
            report = {"status": "error", "error": str(error)}
        reports[label] = {**report, "label": label, **identity}
    written = run_dir / receipt_root / REPORT_FILE
    written.parent.mkdir(parents=True, exist_ok=True)
    _write_json(written, {"schema_version": REPORT_SCHEMA, "record": RECORD,
                          "declared_by": str(record.get("declared_by") or ""), "final_splits": final_splits,
                          "candidates": reports})
    relative = written.relative_to(run_dir).as_posix()
    for label, report in reports.items():
        if journal is not None:
            journal.append("practice_carryover_scan", label=label, attempt_id=report.get("attempt_id"),
                           status=report["status"], path=relative,
                           carried=report.get("carried_count"),
                           applies_on_final=len(report.get("applies_on_final") or ()),
                           final_only=sum(len(ids) for ids in (report.get("final_only") or {}).values()),
                           reason=report.get("headline") or report.get("error"))
    return {"report": relative, "declared_by": str(record.get("declared_by") or ""),
            "candidates": {label: summary(report) for label, report in reports.items()}}


def _write_json(path: Path, body) -> None:
    temporary = path.with_name(".%s.%d.tmp" % (path.name, os.getpid()))
    temporary.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


__all__ = ["MAX_FILE_BYTES", "MAX_LOCATIONS", "MAX_TOTAL_BYTES", "NOT_CAUGHT", "RECORD", "REPORT_FILE",
           "REPORT_SCHEMA", "SCHEMA", "load_instance_fingerprints", "record_instance_fingerprints",
           "scan_candidate", "scan_final_candidates", "summary"]
