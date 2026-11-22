"""A run's ledger read entry by entry, and the leases it is recorded as holding.

A lease is only ever in the ledger. ``control/compute_leases`` is an empty
directory once a run has ended, and what a running run holds is in its host's
gateway rather than in any file, so a reader of files answers the first
question and cannot answer the second.
"""

from __future__ import annotations

import json

from multivac_rsi.run_facts import LEASE_KINDS, SPENT, leases, spend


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


def test_a_lease_that_never_became_ready_is_still_a_lease(tmp_path):
    """Measured from layered2-loop-epfl6-20261108a, which never got a machine.

    The gateway writes a failed lease under ``infra_failure``, not ``lease``.
    A reader that knew only the second reported that this run had held no lease
    at all, which is the one case an operator most needs to see.
    """
    run = ledger(tmp_path / "r", [
        entry("note", 1000.0, "budget.start", charged=False),
        entry("infra_failure", 4606.0, "lease-5eba9eb2fa64",
              note="role=agent state=FAILED",
              data={"role": "agent", "state": "FAILED", "queued_s": 1.953914761543274e-06,
                    "provisioning_s": 3606.055515859043}),
        entry("note", 4606.0, "lease-5eba9eb2fa64", charged=False,
              note="lease provisioning phases", data={"provisioning_s": 3606.056}),
        entry("infra_failure", 4606.0, "lease-5eba9eb2fa64",
              note="role=agent never became ready: 3600s coming up is up"),
    ])
    held = leases(run)
    assert [row["kind"] for row in held] == ["infra_failure", "infra_failure"]
    about = dict(held[0]["about"])
    assert about["state"] == "FAILED"
    assert about["provisioning_s"] == "3606.055515859043"
    assert "never became ready" in held[1]["note"]


def test_the_phases_note_is_detail_and_not_counted_as_an_outcome(tmp_path):
    run = ledger(tmp_path / "r", [
        entry("note", 1000.0, "lease-abc", charged=False, note="lease provisioning phases",
              data={"provisioning_s": 12.0})])
    assert leases(run) == []


def test_an_entry_that_is_not_about_a_lease_is_not_reported_as_one(tmp_path):
    run = ledger(tmp_path / "r", [
        entry("infra_failure", 1000.0, "driver-request:abc", note="upstream refused")])
    assert leases(run) == []
    assert LEASE_KINDS == ("lease", "infra_failure")


def test_the_phase_split_that_says_which_deadline_fired_is_reported(tmp_path):
    """Measured from lease-5eba9eb2fa64: queue 5s, "coming up" 3600s.

    The aggregate pair reads as a machine that failed to boot. The split says
    the cluster never placed the job, which is a different problem with a
    different fix, so both travel.
    """
    run = ledger(tmp_path / "r", [
        entry("note", 4606.0, "lease-5eba9eb2fa64", charged=False,
              note="lease provisioning phases",
              data={"scheduler_queue_s": 5.001, "boot_s": 3599.985,
                    "provisioning_s": 3606.056})])
    about = dict(spend(run)[0]["about"])
    assert about["scheduler_queue_s"] == "5.001"
    assert about["boot_s"] == "3599.985"
    assert about["provisioning_s"] == "3606.056"


def test_a_failed_lease_reports_the_aggregate_pair_as_well(tmp_path):
    run = ledger(tmp_path / "r", [
        entry("infra_failure", 4606.0, "lease-5eba9eb2fa64",
              note="role=agent state=FAILED",
              data={"queued_s": 1.953914761543274e-06,
                    "provisioning_s": 3606.055515859043})])
    about = dict(leases(run)[0]["about"])
    assert about["queued_s"] == "1.953914761543274e-06"
    assert about["provisioning_s"] == "3606.055515859043"

