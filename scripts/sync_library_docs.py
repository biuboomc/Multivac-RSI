"""Regenerate the tables in the two library documents from the catalog.

``docs/LIBRARY_SUPPORT.md`` and ``docs/DELIVERY_STATE.md`` both restate what
``src/rsiplat/library_catalog.py`` holds, and both are checked row by row and
number by number by ``tests/test_library_catalog.py`` and
``tests/test_delivery_state.py``. Editing them by hand means adjusting counts
by a delta, which is how a count goes wrong while every id still looks right --
and when two people touch the documents at once, two deltas land on one number.

So nothing here is edited by hand: the tables, the per-role heading counts, the
grouping counts and the per-contract totals are all recomputed from the catalog
at the moment this runs. Group *membership* is not derivable from the catalog --
why a library waits is a judgement, not a status -- so the prose groups keep
their own id lists; this only drops ids that have since settled, recomputes
each group's count, and drops a group that has emptied. If an unfinished
library ends up in no group at all it refuses to write, because that is the one
thing the documents cannot say honestly on their own.

    python3 scripts/sync_library_docs.py [--check]

``--check`` writes nothing and exits 1 if either document is out of date.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from rsiplat import library_catalog  # noqa: E402

ROOT = Path(__file__).parents[1]
SUPPORT = ROOT / "docs/LIBRARY_SUPPORT.md"
DELIVERY = ROOT / "docs/DELIVERY_STATE.md"

#: The heading each role's table lives under, in the order the document uses.
ROLE_TITLES = (("train", "训练"), ("infer", "推理"), ("eval", "评测"),
               ("perf", "性能测试"), ("base", "基础组件"),
               ("algorithm", "改进算法"))
#: What ``DELIVERY_STATE.md`` counts. ``base`` is not a contract and has no
#: adapters. ``perf`` is not a contract either -- there is no perf entry in
#: ``adapters.ADAPTER_METHODS`` -- but since 2026-11-04 one perf row is driven
#: through the evaluation contract, so leaving it out would make the total
#: smaller than the number of adapters that exist. Its label says how it is
#: driven rather than pretending it is a contract of its own.
CONTRACTS = (("train", "训练"), ("infer", "推理"), ("eval", "评测"),
             ("perf", "性能（走评测契约）"))
#: The labels the locked table in ``DELIVERY_STATE.md`` uses, which covers all
#: five roles. ``perf`` is "性能" there and "性能测试" in the support document's
#: own heading, so the two cannot share one map.
LOCKED_TITLES = (("train", "训练"), ("infer", "推理"), ("eval", "评测"),
                 ("perf", "性能"), ("base", "基础组件"))
#: A status that means the library has been taken as far as this machine can,
#: and so is not waiting for anything. Mirrors ``tests/test_library_catalog``.
SETTLED = ("implemented", "smoke_verified", "image_prepared")

HEADER = "| id | 项目 | 定位 | 状态 | 备注 |\n| --- | --- | --- | --- | --- |\n"


def row(item: library_catalog.LibraryEntry) -> str:
    return "| `%s` | %s | %s | `%s` | %s |\n" % (
        item.id, item.project, item.purpose, item.status, (item.notes or "").strip())


def claims_code(role: str) -> int:
    return sum(1 for item in library_catalog.catalog(role)
               if item.status in library_catalog.CLAIMS_CODE)


def role_section(role: str, title: str) -> str:
    entries = library_catalog.catalog(role)
    heading = "## %s（%d 项，其中 %d 项有代码）\n\n" % (title, len(entries), claims_code(role))
    return heading + HEADER + "".join(row(item) for item in entries)


def unfinished_ids() -> set[str]:
    return {item.id for item in library_catalog.CATALOG if item.status not in SETTLED}


def catalog_ids() -> set[str]:
    return {item.id for item in library_catalog.CATALOG}


def rewrite_role_tables(text: str) -> str:
    """Replace each role's heading and table with one built from the catalog."""
    for role, title in ROLE_TITLES:
        pattern = re.compile(
            r"^## " + re.escape(title) + r"（\d+ 项，其中 \d+ 项有代码）\n\n"
            r"\| id \| 项目 \| 定位 \| 状态 \| 备注 \|\n"
            r"\| --- \| --- \| --- \| --- \| --- \|\n"
            r"(?:\|[^\n]*\n)+", re.MULTILINE)
        found = pattern.search(text)
        if not found:
            raise SystemExit("no %s table in %s" % (title, SUPPORT.name))
        text = text[:found.start()] + role_section(role, title) + text[found.end():]
    return text


def rewrite_waiting_groups(text: str) -> str:
    """Drop settled ids from each group, recompute its count, drop empty groups."""
    start = text.index("## 剩下的在等什么")
    end = text.index("## 状态的含义")
    section = text[start:end]
    waiting = unfinished_ids()
    known = catalog_ids()

    groups = list(re.finditer(r"^### (.+?)（\d+ 项）\n(.*?)(?=^### |\Z)",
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
            if stripped and re.fullmatch(r"(?:`[a-z0-9_]+`、)*`[a-z0-9_]+`", stripped):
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
        body = body.replace(listing, "、".join("`%s`" % name for name in sorted(ids)))
        rebuilt += "### %s（%d 项）\n%s" % (title, len(ids), body)

    # The id list is not the only place a group names a library: the prose above
    # it does too, and tests/test_library_catalog.py counts every backticked id
    # in the whole group body. So a library whose id was moved between groups
    # while its explanatory sentence stayed behind leaves the body disagreeing
    # with its own heading, which once took a while to find. Check it here, with
    # a message that says which group and which library rather than a count.
    rebuilt_groups = list(re.finditer(r"^### (.+?)（(\d+) 项）\n(.*?)(?=^### |\Z)",
                                      rebuilt, flags=re.MULTILINE | re.DOTALL))
    for group in rebuilt_groups:
        title, body = group.group(1), group.group(3)
        in_body = set(re.findall(r"`([a-z0-9_]+)`", body)) & known
        listing = [line for line in body.splitlines()
                   if re.fullmatch(r"(?:`[a-z0-9_]+`、)*`[a-z0-9_]+`", line.strip())]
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
    rows += "| 合计 | **%d** | %d |\n" % (total_adapted, total_all)
    pattern = re.compile(
        r"(\| 契约 \| 有适配器 \| 该契约登记的库 \|\n\| --- \| --- \| --- \|\n)(?:\|[^\n]*\n)+")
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

    heading = re.compile(r"^## 二、另外 \d+ 个库(.*)$", re.MULTILINE)
    found = heading.search(text)
    if not found:
        raise SystemExit("no locked section heading in %s" % DELIVERY.name)
    text = text[:found.start()] + "## 二、另外 %d 个库%s" % (total, found.group(1)) + text[found.end():]

    rows = ""
    for role, title in LOCKED_TITLES:
        if not locked[role]:
            continue
        rows += "| %s | %d（%s） |\n" % (
            title, len(locked[role]), "、".join("`%s`" % name for name in locked[role]))
    rows += "| 合计 | **%d** |\n" % total
    pattern = re.compile(r"(\| 契约 \| `library_locked` \|\n\| --- \| --- \|\n)(?:\|[^\n]*\n)+")
    found = pattern.search(text)
    if not found:
        raise SystemExit("no locked table in %s" % DELIVERY.name)
    return text[:found.start()] + found.group(1) + rows + text[found.end():]


def main(argv: list[str]) -> int:
    check = "--check" in argv
    support = SUPPORT.read_text(encoding="utf-8")
    delivery = DELIVERY.read_text(encoding="utf-8")
    wanted_support = rewrite_waiting_groups(rewrite_role_tables(support))
    wanted_delivery = rewrite_locked_table(rewrite_contract_table(delivery))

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
