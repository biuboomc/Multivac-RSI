"""Score one RTE 2020 solution with the official checker.

Usage: python3 score.py <instance_dir> <solution.txt>
Prints one JSON line {"feasible": bool, "objective": number|null, ...}. Any
"ERROR" line from the official checker, a crash or a missing objective makes
the solution infeasible; the objective is the official total
alpha * mean_risk + (1 - alpha) * expected_excess (lower is better).
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKER = os.path.join(HERE, "RTE_ChallengeROADEF2020_checker.py")
TOTAL = re.compile(r"Total objective \(alpha\*mean_risk \+ \(1-alpha\)\*expected_excess\):\s*(\S+)")


def score(instance_dir, solution):
    if not os.path.isfile(solution):
        return {"feasible": False, "objective": None, "reason": "no_solution"}
    run = subprocess.run([sys.executable, "-I", CHECKER, os.path.join(instance_dir, "instance.json"), solution],
                         capture_output=True, text=True, cwd=HERE)
    errors = [line for line in run.stdout.splitlines() if line.strip().startswith("ERROR")]
    match = TOTAL.search(run.stdout)
    result = {"feasible": False, "objective": None, "checker_exit": run.returncode, "errors": len(errors)}
    if errors:
        result["first_error"] = errors[0].strip()[:300]
    if run.returncode == 0 and not errors and match is not None:
        try:
            result.update(feasible=True, objective=float(match.group(1)))
        except ValueError:
            result["reason"] = "unparsed_objective"
    return result


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: score.py <instance_dir> <solution.txt>")
    print(json.dumps(score(sys.argv[1], sys.argv[2])))
