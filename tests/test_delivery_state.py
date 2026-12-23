"""The delivery report states numbers; the catalog holds them.

A report nobody checks is a report that quietly goes wrong, and this one exists
to answer one question -- how many libraries are adapted in the three contracts
-- so the answer is read back out of the code here.
"""
import collections
import re
from pathlib import Path

from multivac_rsi import library_catalog

DOC = Path(__file__).parents[1] / "docs/DELIVERY_STATE.md"
#: What the report counts. Neither `perf` nor `base` is a contract, but one
#: `perf` row is driven through the evaluation contract, so the report counts it
#: and this holds it to that.
CONTRACTS = ("train", "infer", "eval", "perf")
#: What the report means by "adapted": a run configuration can select it.
ADAPTED = library_catalog.CLAIMS_CODE


def counts():
    by_role = collections.defaultdict(collections.Counter)
    for item in library_catalog.CATALOG:
        by_role[item.role][item.status] += 1
    return by_role


def table_rows(heading: str) -> list[list[str]]:
    """The rows of the first markdown table after this heading."""
    text = DOC.read_text(encoding="utf-8")
    section = text.partition(heading)[2].partition("\n## ")[0]
    rows = []
    for line in section.splitlines():
        line = line.strip()
        if not line.startswith("|") or set(line) <= set("|- :"):
            continue
        cells = [cell.strip().strip("*") for cell in line.strip("|").split("|")]
        rows.append(cells)
    return rows[1:] if rows else rows


def test_the_adapted_count_per_contract_matches_the_catalog():
    by_role = counts()
    stated = {}
    for cells in table_rows("## 1. Adapted libraries per contract"):
        label, adapted, total = cells[0], cells[1], cells[2]
        stated[label] = (int(adapted), int(total))
    names = {"train": "Training", "infer": "Inference", "eval": "Evaluation",
             "perf": "Performance (via evaluation contract)"}
    expected_adapted = expected_total = 0
    for role in CONTRACTS:
        adapted = sum(count for status, count in by_role[role].items() if status in ADAPTED)
        total = sum(by_role[role].values())
        assert stated[names[role]] == (adapted, total), (role, stated[names[role]], adapted, total)
        expected_adapted += adapted
        expected_total += total
    assert stated["Total"] == (expected_adapted, expected_total), stated["Total"]


def test_the_locked_count_and_names_match_the_catalog():
    by_role = collections.defaultdict(set)
    for item in library_catalog.CATALOG:
        if item.status == "library_locked":
            by_role[item.role].add(item.id)
    names = {"Training": "train", "Inference": "infer", "Evaluation": "eval",
             "Performance": "perf", "Base components": "base"}
    total = 0
    locked_heading = "## 2. Another %d libraries" % sum(
        1 for item in library_catalog.CATALOG if item.status == "library_locked")
    for cells in table_rows(locked_heading):
        if cells[0] == "Total":
            assert int(cells[1]) == sum(len(ids) for ids in by_role.values()), cells
            continue
        role = names[cells[0]]
        stated = int(re.match(r"(\d+)", cells[1]).group(1))
        listed = set(re.findall(r"`([a-z0-9_]+)`", cells[1]))
        assert stated == len(by_role[role]) == len(listed), (role, cells, by_role[role])
        assert listed == by_role[role], (role, sorted(listed ^ by_role[role]))
        total += stated
    assert total == sum(len(ids) for ids in by_role.values())


def test_the_report_names_the_adapters_it_credits():
    """The prose names the twelve; a renamed entry must not leave it stale."""
    text = DOC.read_text(encoding="utf-8")
    for item in library_catalog.CATALOG:
        if item.role in CONTRACTS and item.status in ADAPTED:
            assert "`" + item.id + "`" in text, item.id


def test_the_report_points_at_the_evidence_it_rests_on():
    text = DOC.read_text(encoding="utf-8")
    for target in ("PLUGIN_REFERENCES.md", "LIBRARY_SUPPORT.md", "scripts/report_benchmark_code.py"):
        assert target in text, target
    for relative in ("docs/PLUGIN_REFERENCES.md", "docs/LIBRARY_SUPPORT.md",
                     "scripts/report_benchmark_code.py"):
        assert (DOC.parents[1] / relative).exists(), relative
    assert not (DOC.parents[1] / "docs/evidence").exists()
