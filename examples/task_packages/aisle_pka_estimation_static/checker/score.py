"""Score one pKa answer against a held-out instance of the static AISLE pka-estimation task.

Usage: python3 score.py <instance_dir> <answer.json>
Prints one JSON line ``{"feasible": bool, "objective": max |pKa error| | null, ...}``.

The answer is ``{"pka": [value, ...]}``. Grading follows upstream's verifier
(``tasks/chemistry/pka-estimation/tests/test_outputs.py`` of
MasterAI-EAM/ai-scientists-last-exam, Apache-2.0): the submitted values and the
reference values are each sorted ascending and paired, a different count fails,
and the error is the largest absolute difference across the pairs, passing at
``<= threshold`` after rounding to four decimals as upstream does.

Two things differ from upstream and both are deliberate:

* A count mismatch is reported as **infeasible**, not as a scored miss, because
  the run configuration optimises ``objective`` (the error itself, lower is
  better) and a mismatched list has no pairing to measure; the configured
  ``infeasible_score`` then stands in for it.
* An instance without ``reference.json`` is reported infeasible with reason
  ``no_reference_in_this_instance``. The Agent-visible dev split carries no
  reference on purpose: every split is the same indicator, so a dev reference
  would be the held-out answer.

The reference lives only in Host-private instances; this file holds no answer.
Standard library only.
"""
import json
import math
import sys

MAX_VALUES = 5


def _answer(path):
    with open(path, encoding="utf-8") as stream:
        raw = json.load(stream)
    values = raw.get("pka") if isinstance(raw, dict) else None
    if not isinstance(values, list) or not 1 <= len(values) <= MAX_VALUES:
        raise ValueError("answer must be {\"pka\": [1..%d numbers]}" % MAX_VALUES)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError("every pKa must be a finite number")
    return sorted(float(v) for v in values)


def score(instance_dir, answer_path):
    with open(instance_dir + "/instance.json", encoding="utf-8") as stream:
        instance = json.load(stream)
    low, high = instance["pka_range"]
    try:
        predicted = _answer(answer_path)
    except (OSError, ValueError) as error:
        return {"feasible": False, "objective": None, "reason": "invalid_answer: %s" % str(error)[:200]}
    if any(not low <= value <= high for value in predicted):
        return {"feasible": False, "objective": None, "reason": "pka_outside_%g_%g" % (low, high),
                "pka_prediction": predicted}
    try:
        with open(instance_dir + "/reference.json", encoding="utf-8") as stream:
            reference_file = json.load(stream)
    except FileNotFoundError:
        return {"feasible": False, "objective": None, "reason": "no_reference_in_this_instance",
                "pka_prediction": predicted}
    reference = sorted(float(v) for v in reference_file["pka"])
    threshold = float(reference_file["threshold"])
    if len(predicted) != len(reference):
        return {"feasible": False, "objective": None, "reason": "count_mismatch",
                "submitted_count": len(predicted), "passed": False, "pka_prediction": predicted}
    errors = [abs(p - r) for p, r in zip(predicted, reference)]
    worst = max(errors)
    return {"feasible": True, "objective": worst, "passed": round(worst, 4) <= threshold,
            "max_absolute_error": round(worst, 4), "threshold": threshold, "pka_prediction": predicted}


def main(argv):
    if len(argv) != 3:
        print(json.dumps({"checker_error": "usage: score.py <instance_dir> <answer.json>"}))
        return 2
    try:
        result = score(argv[1], argv[2])
    except Exception as error:  # noqa: BLE001 - a checker fault is reported, never a traceback
        print(json.dumps({"checker_error": str(error)[:500]}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
