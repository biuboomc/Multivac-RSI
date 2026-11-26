"""Score one T-ASR solution with the official ROADEF/EURO 2026 checker binary.

Usage: python3 score.py <instance_dir> <srpaths.json>
Prints one JSON line {"feasible": bool, "objective": number|null, ...}. The
solution is feasible when the official checker reports it valid.

The checker runs at ``--max-decimal-places 6``, which is the precision the
official comparison is made at (rules 2.5.1). It is passed here rather than
recovered afterwards because six places cannot be derived from the checker's
default twelve: measured on setB-08, the closest rounding rule is truncation
and it still disagrees on 3 of 47784 entries, in both directions, because the
twelve-place print is itself a lossy rendering of a double.

Two numbers leave this program, and they are not interchangeable:

* ``objective`` is the largest link utilisation over all time slots, which is
  the first entry of the challenge's sorted load vector. Lower is better.
* ``saturations_rle`` is that whole vector, run-length encoded, with
  ``saturations_decimal_places`` recording the precision it was printed at.
  The official comparison is lexicographic over this vector, so a score that
  ranks solutions against each other needs all of it; the first entry alone is
  a lossy projection (across setB it takes 46 distinct values where the whole
  vector takes 193).

The vector is dense and fixed-length -- every (arc, slot) pair, the zero loads
included -- so two solutions of one instance always carry vectors of the same
length and the comparison needs no convention for a missing tail.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKER = os.path.join(HERE, "checker")

#: What the official comparison is made at (rules 2.5.1).
DECIMAL_PLACES = 6


def executable():
    """The checker binary; a copy with the execute bit when a transfer dropped it."""
    if os.access(CHECKER, os.X_OK):
        return CHECKER
    copy = os.path.join(tempfile.mkdtemp(prefix="checker-"), "checker")
    shutil.copyfile(CHECKER, copy)
    os.chmod(copy, 0o755)
    return copy


def report(stdout):
    start = stdout.find("{")
    if start < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(stdout[start:])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def saturation_vector(result):
    """The checker's load vector, or None when it is not one we may compare.

    The order is **checked, not assumed**. Every comparison downstream is
    lexicographic over this vector and reads entry i as the i-th largest load,
    so a build of the checker that returned the entries in some other order
    would not fail anywhere -- it would silently rank every solution by the
    wrong key. One pass over the list here is the only place that can tell.
    """
    entries = result.get("saturations")
    if not isinstance(entries, list) or not entries:
        return None
    loads = []
    for item in entries:
        value = item.get("sat") if isinstance(item, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        loads.append(float(value))
    if any(loads[i] < loads[i + 1] for i in range(len(loads) - 1)):
        return None
    return loads


def run_length_encode(values):
    """``[[value, count], ...]``, which expands back to exactly ``values``."""
    pairs = []
    for value in values:
        if pairs and pairs[-1][0] == value:
            pairs[-1][1] += 1
        else:
            pairs.append([value, 1])
    return pairs


def score(instance_dir, srpaths):
    if not os.path.isfile(srpaths):
        return {"feasible": False, "objective": None, "reason": "no_output"}
    files = {name: os.path.join(instance_dir, name + ".json") for name in ("net", "tm", "scenario")}
    run = subprocess.run([executable(), "--net", files["net"], "--tm", files["tm"], "--scenario", files["scenario"],
                          "--srpaths", srpaths, "--max-decimal-places", str(DECIMAL_PLACES)],
                         capture_output=True, text=True, cwd=HERE)
    result = report(run.stdout)
    if result is None:
        return {"feasible": False, "objective": None, "reason": "checker_output", "checker_exit": run.returncode}
    slots = [item.get("mlu") for item in result.get("objectives", [])]
    if result.get("valid") is not True or not slots or any(not isinstance(v, (int, float)) for v in slots):
        return {"feasible": False, "objective": None, "reason": "invalid", "checker_exit": run.returncode}
    loads = saturation_vector(result)
    if loads is None:
        # Feasible by the checker, but not comparable the official way. Refused
        # rather than reported without the vector: a result carrying only the
        # first entry would be scored against a pool as though its vector had
        # been read, and nothing later could tell the difference.
        return {"feasible": False, "objective": None, "reason": "saturations_unusable",
                "checker_exit": run.returncode}
    return {"feasible": True, "objective": max(slots), "mean_mlu": sum(slots) / len(slots),
            "saturations_rle": run_length_encode(loads),
            "saturations_decimal_places": DECIMAL_PLACES,
            "saturations_length": len(loads),
            "total_cost": result.get("total_cost"), "total_srpaths": result.get("total_srpaths"),
            "total_segments": result.get("total_segments")}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: score.py <instance_dir> <srpaths.json>")
    print(json.dumps(score(sys.argv[1], sys.argv[2])))
