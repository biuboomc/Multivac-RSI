"""A gain's two numbers can be measured over different units; the record says so.

``promotion.json`` reports ``selected_value``, ``reference_value`` and the
``gain`` between them, and said nothing about what either number was measured
over. In the acceptance runs #9, #10 and #13 the reference arm scored 7 of its
8 instances while the selected arm scored 8 of 8: a difference between a mean
over eight units and a mean over seven, readable only by opening both
receipts. The counts the evaluator already reports per arm
(``multivac_rsi.outcome_classes``) now travel from each final measurement
through the final protocol into that record, side by side.

This is the record, not a rule. A comparison between arms that scored
different instance sets is **not** refused: the user decided on 2026-11-26
that #9, #10 and #13 are annotated in the acceptance document rather than
re-run or held to a stricter rule. What changes here is that a reader sees the
two denominators without leaving the file.
"""
from __future__ import annotations

import json

from multivac_rsi import outcome_classes
from multivac_rsi.task_setups import configured
from test_invalid_final_round_stops_promotion import REFERENCE, promote
from test_configured_task_setup import plugin  # noqa: F401  (fixture)


def _record(classes: dict) -> dict:
    return outcome_classes.summarize(classes)


#: pkasmoke08-20261125zc's own sealed reference arm: two held-out instances,
#: one answer rejected and one scored.
ONE_OF_TWO = _record({"aisle-pka-4ul": outcome_classes.REJECTED,
                      "aisle-pka-5ul": outcome_classes.SCORED})
#: The same two instances with both answers scored -- the comparison that run
#: would have made had its answers landed. Its selected arm scored neither.
TWO_OF_TWO = _record({"aisle-pka-4ul": outcome_classes.SCORED,
                      "aisle-pka-5ul": outcome_classes.SCORED})


def _counted(record: dict) -> dict:
    return {"items": record["items"], "counts": dict(record["counts"])}


def test_the_promotion_record_shows_each_arms_counts_side_by_side(tmp_path):
    finalization = {"ok": True, "selected_attempt_id": "round-30",
                    "metrics": {"selected": {"overall_score_gain": 0.5},
                                REFERENCE: {"overall_score_gain": 0.0}},
                    "round_outcomes": {"selected": [_counted(TWO_OF_TWO)],
                                       REFERENCE: [_counted(ONE_OF_TWO)]}}
    record = promote(tmp_path, finalization)
    assert record["promoted"] is True
    assert record["outcomes"] == {"selected": [{"items": 2, "counts": TWO_OF_TWO["counts"]}],
                                  REFERENCE: [{"items": 2, "counts": ONE_OF_TWO["counts"]}]}
    # The denominators are beside the values they belong to, in one file.
    assert record["selected_value"] == 0.5 and record["reference_value"] == 0.0
    assert record["outcomes"]["selected"][0]["counts"]["scored"] == 2
    assert record["outcomes"][REFERENCE][0]["counts"]["scored"] == 1


def test_a_finalization_that_carries_no_counts_records_none(tmp_path):
    """Every run before this reported no counts; their records are unchanged."""
    finalization = {"ok": True, "selected_attempt_id": "round-30",
                    "metrics": {"selected": {"overall_score_gain": 0.5},
                                REFERENCE: {"overall_score_gain": 0.0}}}
    record = promote(tmp_path, finalization)
    assert record["promoted"] is True and "outcomes" not in record


#: An evaluator that classifies its units: the reference arm scores one of its
#: two, the candidate arm both. The numbers are the fixture's; the shape is
#: what makes the two arms' denominators differ.
COUNTING_EVALUATOR = """
import json
from pathlib import Path

target = json.loads(Path("evaluation_target.json").read_text())
reference = (target.get("execution_context") or {}).get("purpose") == "reference"
classes = ({"i-1": "rejected", "i-2": "scored"} if reference
           else {"i-1": "scored", "i-2": "scored"})
counts = {name: 0 for name in ("scored", "rejected", "no_submission", "timeout", "error")}
for value in classes.values():
    counts[value] += 1
record = {"schema": "multivac_rsi.outcome_classes.v1", "items": len(classes),
          "counts": counts, "classes": classes}
Path("receipt.json").write_text(json.dumps(
    {"metrics": {"score": 0.4 if reference else 0.9}, "metadata": {"outcomes": record}}))
"""


def test_the_final_protocol_hands_promotion_each_arms_counts(tmp_path, plugin):
    from test_final_report_targets import _run
    final, _host = _run(tmp_path, {"candidates": ["initial", "selected"]},
                        evaluator=COUNTING_EVALUATOR)
    assert final["ok"] is True
    assert final["round_outcomes"] == {
        "initial": [{"items": 2, "counts": {"scored": 1, "rejected": 1, "no_submission": 0,
                                            "timeout": 0, "error": 0}}],
        "selected": [{"items": 2, "counts": {"scored": 2, "rejected": 0, "no_submission": 0,
                                             "timeout": 0, "error": 0}}]}
