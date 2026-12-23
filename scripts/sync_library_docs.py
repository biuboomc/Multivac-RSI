"""Regenerate the tables in the two library documents from the catalog.

``docs/LIBRARY_SUPPORT.md`` and ``docs/DELIVERY_STATE.md`` both restate what
``src/multivac_rsi/library_catalog.py`` holds, and both are checked row by row and
number by number by ``tests/test_library_catalog.py`` and
``tests/test_delivery_state.py``. Editing them by hand means adjusting counts
by a delta, which is how a count goes wrong while every id still looks right --
and when two people touch the documents at once, two deltas land on one number.

So nothing here is edited by hand: the tables, the per-role heading counts, the
grouping counts, the per-contract totals and the two numbers
``DELIVERY_STATE.md`` has to state about the pushed-images receipt's blanket
``no platform adapter`` line are all recomputed at the moment this runs.

That last one was prose until 2026-11-04, guarded by a test that re-derives the
numbers so the sentence "cannot go stale again" -- and it went stale inside one
merge anyway. A re-deriving test makes a wrong number *detectable*; it does not
make it *correct*, and it still leaves a human editing a sentence in one file
every time a status changes in another. Worse, a number living in prose loses a
conflict resolution silently, because prose is what a merge picks a side of.
Generating it removes the hand-edit, and the test then does the job it is
actually good at: catching a document that was edited without running this. Group *membership* is not derivable from the catalog --
why a library waits is a judgement, not a status -- so the prose groups keep
their own id lists; this only drops ids that have since settled, recomputes
each group's count, and drops a group that has emptied. If an unfinished
library ends up in no group at all it refuses to write, because that is the one
thing the documents cannot say honestly on their own.

    python3 scripts/sync_library_docs.py [--check]

``--check`` writes nothing and exits 1 if either document is out of date.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from multivac_rsi import library_catalog  # noqa: E402

ROOT = Path(__file__).parents[1]
SUPPORT = ROOT / "docs/LIBRARY_SUPPORT.md"
DELIVERY = ROOT / "docs/DELIVERY_STATE.md"
#: The pushed-images receipt. Read, never written: a receipt is evidence, so
#: the blanket line in it stays and the document states how far it has gone
#: stale instead.
IMAGES = ROOT / "docs/evidence/2026-10-31-framework-images-pushed.json"

#: The heading each role's table lives under, in the order the document uses.
ROLE_TITLES = (("train", "Training"), ("infer", "Inference"), ("eval", "Evaluation"),
               ("perf", "Performance Benchmarking"), ("base", "Base Components"),
               ("algorithm", "Improvement Algorithms"))
#: What ``DELIVERY_STATE.md`` counts. ``base`` is not a contract and has no
#: adapters. ``perf`` is not a contract either -- there is no perf entry in
#: ``adapters.ADAPTER_METHODS`` -- but since 2026-11-04 one perf row is driven
#: through the evaluation contract, so leaving it out would make the total
#: smaller than the number of adapters that exist. Its label says how it is
#: driven rather than pretending it is a contract of its own.
CONTRACTS = (("train", "Training"), ("infer", "Inference"), ("eval", "Evaluation"),
             ("perf", "Performance (via evaluation contract)"))
#: The labels the locked table in ``DELIVERY_STATE.md`` uses, which covers all
#: five roles. ``perf`` is "Performance" there and "Performance Benchmarking" in the support document's
#: own heading, so the two cannot share one map.
LOCKED_TITLES = (("train", "Training"), ("infer", "Inference"), ("eval", "Evaluation"),
                 ("perf", "Performance"), ("base", "Base components"))
#: A status that means the library has been taken as far as this machine can,
#: and so is not waiting for anything. Mirrors ``tests/test_library_catalog``.
SETTLED = ("implemented", "smoke_verified", "image_prepared")

HEADER = "| id | project | purpose | status | notes |\n| --- | --- | --- | --- | --- |\n"


def row(item: library_catalog.LibraryEntry) -> str:
    return "| `%s` | %s | %s | `%s` | %s |\n" % (
        item.id, item.project, item.purpose, item.status, (item.notes or "").strip())


def claims_code(role: str) -> int:
    return sum(1 for item in library_catalog.catalog(role)
               if item.status in library_catalog.CLAIMS_CODE)


def role_section(role: str, title: str) -> str:
    entries = library_catalog.catalog(role)
    heading = "## %s (%d entries, %d with adapter code)\n\n" % (title, len(entries), claims_code(role))
    return heading + HEADER + "".join(row(item) for item in entries)


def unfinished_ids() -> set[str]:
    return {item.id for item in library_catalog.CATALOG if item.status not in SETTLED}


def catalog_ids() -> set[str]:
    return {item.id for item in library_catalog.CATALOG}


def rewrite_role_tables(text: str) -> str:
    """Replace each role's heading and table with one built from the catalog."""
    for role, title in ROLE_TITLES:
        pattern = re.compile(
            r"^## " + re.escape(title) + r" \(\d+ entries, \d+ with adapter code\)\n\n"
            r"\| id \| project \| purpose \| status \| notes \|\n"
            r"\| --- \| --- \| --- \| --- \| --- \|\n"
            r"(?:\|[^\n]*\n)+", re.MULTILINE)
        found = pattern.search(text)
        if not found:
            raise SystemExit("no %s table in %s" % (title, SUPPORT.name))
        text = text[:found.start()] + role_section(role, title) + text[found.end():]
    return text


def rewrite_waiting_groups(text: str) -> str:
    """Drop settled ids from each group, recompute its count, drop empty groups."""
    start = text.index("## What the remaining entries are waiting for")
    end = text.index("## Status definitions")
    section = text[start:end]
    waiting = unfinished_ids()
    known = catalog_ids()

    groups = list(re.finditer(r"^### (.+?) \(\d+ entries?\)\n(.*?)(?=^### |\Z)",
                              section, flags=re.MULTILINE | re.DOTALL))
    if not groups:
        raise SystemExit("no waiting groups in %s" % SUPPORT.name)

    rebuilt = section[:groups[0].start()]
    covered: set[str] = set()
    for group in groups:
        title, body = group.group(1), group.group(2)
        listing = None
        for line in body.splitlines():
            stripped = line.strip()
            if stripped and re.fullmatch(r"(?:`[a-z0-9_]+`,\s*)*`[a-z0-9_]+`", stripped):
                listing = line
        if listing is None:
            raise SystemExit("group %r lists no ids" % title)
        ids = [name for name in re.findall(r"`([a-z0-9_]+)`", listing)
               if name in known and name in waiting]
        if not ids:
            # The whole group has settled; it is no longer waiting for anything.
            continue
        if set(ids) & covered:
            raise SystemExit("ids listed in two groups: %s" % sorted(set(ids) & covered))
        covered |= set(ids)
        body = body.replace(listing, ", ".join("`%s`" % name for name in sorted(ids)))
        unit = "entry" if len(ids) == 1 else "entries"
        rebuilt += "### %s (%d %s)\n%s" % (title, len(ids), unit, body)

    rebuilt_groups = list(re.finditer(r"^### (.+?) \((\d+) entries?\)\n(.*?)(?=^### |\Z)",
                                      rebuilt, flags=re.MULTILINE | re.DOTALL))
    for group in rebuilt_groups:
        title, body = group.group(1), group.group(3)
        in_body = set(re.findall(r"`([a-z0-9_]+)`", body)) & known
        listing = [line for line in body.splitlines()
                   if re.fullmatch(r"(?:`[a-z0-9_]+`,\s*)*`[a-z0-9_]+`", line.strip())]
        in_list = set(re.findall(r"`([a-z0-9_]+)`", listing[-1])) if listing else set()
        stray = sorted(in_body - in_list)
        if stray:
            raise SystemExit(
                "group %r names %s in its prose but not in its own list, so its heading"
                " count cannot be right. Either move the sentence to the group that now"
                " lists it, or drop the backticks: %s"
                % (title, ", ".join(stray), ", ".join(stray)))

    missing = waiting - covered
    if missing:
        raise SystemExit(
            "these libraries are unfinished and in no group, so the document cannot say what"
            " they wait for -- add them to a group in %s by hand: %s"
            % (SUPPORT.name, ", ".join(sorted(missing))))
    return text[:start] + rebuilt + text[end:]


def rewrite_contract_table(text: str) -> str:
    """Section one: how many libraries in each contract have adapter code."""
    rows = ""
    total_adapted = total_all = 0
    for role, title in CONTRACTS:
        entries = library_catalog.catalog(role)
        adapted = claims_code(role)
        rows += "| %s | **%d** | %d |\n" % (title, adapted, len(entries))
        total_adapted += adapted
        total_all += len(entries)
    rows += "| Total | **%d** | %d |\n" % (total_adapted, total_all)
    pattern = re.compile(
        r"(\| Contract \| Adapted \| Registered in contract \|\n\| --- \| --- \| --- \|\n)(?:\|[^\n]*\n)+")
    found = pattern.search(text)
    if not found:
        raise SystemExit("no contract table in %s" % DELIVERY.name)
    return text[:found.start()] + found.group(1) + rows + text[found.end():]


def rewrite_locked_table(text: str) -> str:
    """Section two: which libraries are locked but have no image yet."""
    locked = {role: sorted(item.id for item in library_catalog.catalog(role)
                           if item.status == "library_locked")
              for role, _title in LOCKED_TITLES}
    total = sum(len(ids) for ids in locked.values())

    heading = re.compile(r"^## 2\. Another \d+ libraries(.*)$", re.MULTILINE)
    found = heading.search(text)
    if not found:
        raise SystemExit("no locked section heading in %s" % DELIVERY.name)
    text = text[:found.start()] + "## 2. Another %d libraries%s" % (total, found.group(1)) + text[found.end():]

    rows = ""
    for role, title in LOCKED_TITLES:
        if not locked[role]:
            continue
        rows += "| %s | %d (%s) |\n" % (
            title, len(locked[role]), ", ".join("`%s`" % name for name in locked[role]))
    rows += "| Total | **%d** |\n" % total
    pattern = re.compile(r"(\| Contract \| `library_locked` \|\n\| --- \| --- \|\n)(?:\|[^\n]*\n)+")
    found = pattern.search(text)
    if not found:
        raise SystemExit("no locked table in %s" % DELIVERY.name)
    return text[:found.start()] + found.group(1) + rows + text[found.end():]


def blanket_claim_ids() -> tuple[list[str], list[str]]:
    """The receipt rows carrying the blanket line, split by whether they now
    claim adapter code.

    Mirrors
    ``tests/test_library_catalog.py::test_the_document_does_not_repeat_the_receipts_blanket_adapter_claim``
    on purpose: the test derives these from the receipt and the catalog, so the
    document's sentence has to be derived from the same two places rather than
    typed next to them.
    """
    record = json.loads(IMAGES.read_text(encoding="utf-8"))
    blanket = [item["id"] for item in record["images"]
               if any("no platform adapter" in line for line in item.get("not_yet", ()))]
    if not blanket:
        raise SystemExit(
            "%s no longer carries a blanket 'no platform adapter' line, so the sentence in"
            " %s has lost its subject -- remove it rather than generating a zero"
            % (IMAGES.name, DELIVERY.name))
    with_code = [name for name in blanket
                 if library_catalog.entry(name).status in library_catalog.CLAIMS_CODE]
    return sorted(blanket), sorted(with_code)


def rewrite_blanket_claim(text: str) -> str:
    """Section four: how far the receipt's blanket adapter line has gone stale."""
    if not IMAGES.exists():
        return text
    blanket, with_code = blanket_claim_ids()
    stale_line = "  It is now superseded for **%d** entries: %s—all of which now expose entry points selectable by name in run configurations." % (
        len(with_code), ", ".join("`%s`" % name for name in with_code))
    counts = "Of those %d receipt entries, **%d** now have adapter code and **%d** do not yet" % (
        len(blanket), len(with_code), len(blanket) - len(with_code))

    pattern = re.compile(r"^  It is now superseded for \*\*\d+\*\* entries:.*$", re.MULTILINE)
    if not pattern.search(text):
        raise SystemExit("no stale-count sentence in %s" % DELIVERY.name)
    text = pattern.sub(lambda _match: stale_line, text, count=1)

    pattern = re.compile(r"Of those \d+ receipt entries, \*\*\d+\*\* now have adapter code and \*\*\d+\*\* do not yet")
    if not pattern.search(text):
        raise SystemExit("no blanket-claim counts in %s" % DELIVERY.name)
    return pattern.sub(lambda _match: counts, text, count=1)


def main(argv: list[str]) -> int:
    check = "--check" in argv
    support = SUPPORT.read_text(encoding="utf-8")
    delivery = DELIVERY.read_text(encoding="utf-8")
    wanted_support = rewrite_waiting_groups(rewrite_role_tables(support))
    wanted_delivery = rewrite_blanket_claim(
        rewrite_locked_table(rewrite_contract_table(delivery)))

    stale = []
    for path, before, after in ((SUPPORT, support, wanted_support),
                                (DELIVERY, delivery, wanted_delivery)):
        if before == after:
            continue
        stale.append(path)
        if not check:
            path.write_text(after, encoding="utf-8")

    if not stale:
        print("both documents already match the catalog")
        return 0
    names = ", ".join(path.relative_to(ROOT).as_posix() for path in stale)
    if check:
        print("out of date with the catalog: " + names)
        return 1
    print("rewrote " + names + " from the catalog")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
