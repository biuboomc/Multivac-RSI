"""A command evaluator's own metadata reaches the Broker, not just its metrics.

``CommandEvaluationAdapter`` runs a user's evaluator and reads its
``receipt.json``. It kept the metrics and built the in-memory receipt's
metadata itself -- ``{"returncode": ...}`` -- so everything the evaluator said
about its own measurement was dropped on the way to the Broker. The two rules
that read a receipt's metadata (the in-round refusal of a round that measured
nothing, and the final protocol's same judgement) could therefore never fire
for a user-source evaluator: not because the evaluator said nothing, but
because nobody carried it. ``configured.receipt_round_validity`` reads the file
from disk for this reason, and that is the shape of the workaround, not of the
rule.

Found by fix-v's end-to-end test: the final protocol handed promotion no
counts at all, through an evaluator that wrote them.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

from multivac_rsi import outcome_classes
from multivac_rsi.evaluation_runtime import CommandEvaluationAdapter

#: An evaluator that classifies its two units: one scored, one rejected.
EVALUATOR = """
import json, sys
from pathlib import Path

receipt = Path(sys.argv[1])
record = {"schema": "multivac_rsi.outcome_classes.v1", "items": 2,
          "counts": {"scored": 1, "rejected": 1, "no_submission": 0, "timeout": 0, "error": 0},
          "classes": {"i-1": "scored", "i-2": "rejected"}}
receipt.write_text(json.dumps({"metrics": {"score": 0.5},
                               "metadata": {"outcomes": record, "note": "kept"}}))
"""


def _adapter(tmp_path) -> CommandEvaluationAdapter:
    script = tmp_path / "evaluate.py"
    script.write_text(EVALUATOR, encoding="utf-8")
    return CommandEvaluationAdapter(
        name="command-double", command=(sys.executable, str(script), "{receipt}"),
        evaluator_fingerprint="fixed-protocol")


def _target():
    return {"adapter": "command-double", "candidate_kind": "code", "feedback": "none",
            "metrics": [{"id": "score", "direction": "maximize"}],
            "evaluator_runtime": {"fingerprint": "fixed-protocol"},
            "execution_context": {"candidate_sha256": "a" * 64}}


def test_the_record_the_evaluator_wrote_is_in_the_receipt_the_broker_reads(tmp_path):
    run = tmp_path / "run"
    adapter = _adapter(tmp_path)
    adapter.prepare(_target(), run_dir=run)
    receipt = adapter.score(tmp_path / "candidate", _target(), run_dir=run)
    record = outcome_classes.read(receipt.metadata)
    assert record is not None, "the outcome record did not survive the adapter"
    assert record["counts"] == {"scored": 1, "rejected": 1, "no_submission": 0,
                                "timeout": 0, "error": 0}
    # Everything else the evaluator said about its measurement, too.
    assert receipt.metadata["note"] == "kept"
    # And the adapter's own fact, which an evaluator may not overwrite.
    assert receipt.metadata["returncode"] == 0


def test_an_evaluator_that_claims_its_own_returncode_does_not_get_it(tmp_path):
    script = tmp_path / "evaluate.py"
    script.write_text(
        "import json,sys\n"
        "from pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps({'metrics': {'score': 0.5},\n"
        "    'metadata': {'returncode': 137}}))\n", encoding="utf-8")
    adapter = CommandEvaluationAdapter(
        name="command-double", command=(sys.executable, str(script), "{receipt}"),
        evaluator_fingerprint="fixed-protocol")
    run = tmp_path / "run"
    adapter.prepare(_target(), run_dir=run)
    receipt = adapter.score(tmp_path / "candidate", _target(), run_dir=run)
    assert receipt.metadata["returncode"] == 0
