"""A run's ledger read entry by entry, and the leases it is recorded as holding.

A lease is only ever in the ledger. ``control/compute_leases`` is an empty
directory once a run has ended, and what a running run holds is in its host's
gateway rather than in any file, so a reader of files answers the first
question and cannot answer the second.
"""

from __future__ import annotations

import json

from rsiplat.run_facts import SPENT, leases, spend


def ledger(run, rows):
    run.mkdir(parents=True, exist_ok=True)
    (run / "ledger.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return run


def entry(kind, ts, ref="", *, charged=True, note="", data=None, **rest):
    return {"ts": ts, "kind": kind, "ref": ref, "note": note, "charged": charged,
            "wall_s": 0.0, "gpu_s": 0.0, "tokens": 0, "data": data or {}, **rest}


def test_an_entry_says_which_budget_it_was_charged_against(tmp_path):
    run = ledger(tmp_path / "r", [
        entry("llm", 1000.0, "driver-request:abc", tokens=129762,
              data={"state": "settled"})])
    row = spend(run)[0]
    assert row["kind"] == "llm"
    assert row["ref"] == "driver-request:abc"
    assert row["tokens"] == 129762
    assert row["charged"] is True
    assert row["about"] == [("state", "settled")]


def test_a_reserved_request_is_shown_as_not_charged(tmp_path):
    """The request reserves, the answer settles; only one of them is a charge."""
    run = ledger(tmp_path / "r", [
        entry("llm_request", 1000.0, "driver-request:abc", charged=False,
              data={"state": "reserved"}),
        entry("llm", 1002.0, "driver-request:abc", charged=True, tokens=12,
              data={"state": "settled"})])
    assert [row["charged"] for row in spend(run)] == [False, True]


def test_only_the_named_fields_of_an_entrys_data_are_reported(tmp_path):
    run = ledger(tmp_path / "r", [
        entry("note", 1000.0, "budget.start", data={"started_at_wall": 1793934420.4,
                                                    "state": "open"})])
    assert dict(spend(run)[0]["about"]) == {"state": "open"}
    assert "started_at_wall" not in dict(spend(run)[0]["about"])
    assert "started_at_wall" not in SPENT


def test_an_entry_carries_the_time_the_consoles_share(tmp_path):
    run = ledger(tmp_path / "r", [entry("note", 1000.0, "budget.start")])
    row = spend(run)[0]
    assert row["ts"] == 1000.0
    assert row["when"] and row["when"] != "-"


def test_a_lease_is_read_from_the_whole_journal_and_not_from_its_tail(tmp_path):
    """The lease is granted at the top of a run whose ledger can be megabytes.

    tail_lines reads the last 256 KiB only, so a tail-only reader would report
    that a long run never held a lease.
    """
    rows = [entry("lease", 1000.0, "lease-9e2d201ad062", note="role=agent state=RELEASED",
                  wall_s=8264.2, data={"role": "agent", "state": "RELEASED",
                                       "provisioning_s": 42.36})]
    filler = {"state": "settled", "reason": "x" * 400}
    rows += [entry("llm", 1000.0 + n, f"driver-request:{n:064d}", tokens=10, data=filler)
             for n in range(900)]
    run = ledger(tmp_path / "r", rows)
    assert (run / "ledger.jsonl").stat().st_size > 256 * 1024
    held = leases(run)
    assert len(held) == 1
    assert held[0]["ref"] == "lease-9e2d201ad062"
    assert held[0]["wall_s"] == 8264.2
    assert dict(held[0]["about"])["state"] == "RELEASED"


def test_a_run_that_never_held_a_lease_reports_none(tmp_path):
    run = ledger(tmp_path / "r", [entry("llm", 1000.0, "driver-request:abc", tokens=1)])
    assert leases(run) == []


def test_a_run_with_no_ledger_at_all_reads_as_nothing(tmp_path):
    run = tmp_path / "empty"
    run.mkdir()
    assert spend(run) == [] and leases(run) == []


def test_the_newest_entries_are_the_ones_a_limit_keeps(tmp_path):
    run = ledger(tmp_path / "r", [
        entry("llm", 1000.0 + n, f"driver-request:{n}", tokens=n) for n in range(10)])
    assert [row["tokens"] for row in spend(run, 3)] == [7, 8, 9]
    assert len(spend(run, 0)) == 10
