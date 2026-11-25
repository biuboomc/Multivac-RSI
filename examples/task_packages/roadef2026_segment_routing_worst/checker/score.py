"""Score one T-ASR solution with the official ROADEF/EURO 2026 checker binary.

Usage: python3 score.py <instance_dir> <srpaths.json>
Prints one JSON line {"feasible": bool, "objective": number|null, ...}. The
solution is feasible when the official checker reports it valid; the objective
is the largest link utilisation over all time slots (the first entry of the
challenge's sorted load vector), lower is better.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKER = os.path.join(HERE, "checker")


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


def score(instance_dir, srpaths):
    if not os.path.isfile(srpaths):
        return {"feasible": False, "objective": None, "reason": "no_output"}
    files = {name: os.path.join(instance_dir, name + ".json") for name in ("net", "tm", "scenario")}
    run = subprocess.run([executable(), "--net", files["net"], "--tm", files["tm"], "--scenario", files["scenario"],
                          "--srpaths", srpaths], capture_output=True, text=True, cwd=HERE)
    result = report(run.stdout)
    if result is None:
        return {"feasible": False, "objective": None, "reason": "checker_output", "checker_exit": run.returncode}
    slots = [item.get("mlu") for item in result.get("objectives", [])]
    if result.get("valid") is not True or not slots or any(not isinstance(v, (int, float)) for v in slots):
        return {"feasible": False, "objective": None, "reason": "invalid", "checker_exit": run.returncode}
    return {"feasible": True, "objective": max(slots), "mean_mlu": sum(slots) / len(slots),
            "total_cost": result.get("total_cost"), "total_srpaths": result.get("total_srpaths"),
            "total_segments": result.get("total_segments")}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: score.py <instance_dir> <srpaths.json>")
    print(json.dumps(score(sys.argv[1], sys.argv[2])))
