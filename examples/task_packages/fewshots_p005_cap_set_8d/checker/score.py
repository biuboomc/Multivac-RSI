"""Score one Few Shots certificate with that problem's own official verifier.

argv: score.py <instance_dir> <output_file>

The instance directory is the Host's frozen copy of one problem:

    problem.toml          official metadata, read by the verifier itself
    verify/verify.py      the official verifier, unmodified
    baseline/certificate.json
    record.json           written by prepare_source.py: the record this is scored against

The output file is the candidate's certificate.json. The verifier takes the
directory holding it, reads only `certificate.json` from there (refusing
symbolic links and anything that is not a regular file), and prints one JSON
line. Nothing else in that directory reaches it, so a candidate cannot change
how it is judged.

Scores are exact rationals and are reported as the problem's own value, with
``objective_direction`` saying which way it points. The ten problems mix
minimised and maximised metrics, so the direction belongs to the problem rather
than to the task; the Host turns the pair into a lower-is-better score, and
references.json holds each record as published.
"""
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys


def emit(payload):
    print(json.dumps(payload))
    return 0


def rational(text):
    """The verifier's exact score string: "123", "-7", "22/7" or "0.125"."""
    text = text.strip()
    if "/" in text:
        return Fraction(text)
    return Fraction(text) if text else None


def beats(score, record, direction, epsilon, mode):
    margin = abs(record) * epsilon if mode == "relative" else epsilon
    return score <= record - margin if direction == "min" else score >= record + margin


def main(argv):
    if len(argv) != 3:
        return emit({"feasible": False, "reason": "usage: score.py <instance_dir> <output_file>"})
    instance, output = Path(argv[1]), Path(argv[2])
    try:
        meta = json.loads((instance / "record.json").read_text(encoding="utf-8"))
        record = rational(str(meta["record"]))
        direction, epsilon = meta["direction"], rational(str(meta["epsilon"]))
        mode, timeout = meta.get("epsilon_mode", "absolute"), int(meta["verifier_timeout_sec"])
    except Exception as error:
        return emit({"feasible": False, "reason": "instance metadata unreadable: " + type(error).__name__})
    if not output.is_file():
        return emit({"feasible": False, "reason": "no_certificate"})
    verifier = instance / "verify" / "verify.py"
    if not verifier.is_file():
        return emit({"feasible": False, "reason": "instance has no verifier"})
    # -I so the verifier's own directory and the environment cannot change what it imports.
    try:
        done = subprocess.run([sys.executable, "-I", str(verifier), str(output.parent)],
                              capture_output=True, text=True, timeout=timeout + 30)
    except subprocess.TimeoutExpired:
        return emit({"feasible": False, "reason": "verifier_timeout"})
    except Exception as error:
        return emit({"feasible": False, "reason": "verifier_failed: " + type(error).__name__})
    report = None
    for line in reversed(done.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                report = json.loads(line)
            except ValueError:
                report = None
            if isinstance(report, dict):
                break
            report = None
    if report is None:
        return emit({"feasible": False, "reason": "verifier_output", "verifier_exit": done.returncode,
                     "stderr_tail": done.stderr[-400:]})
    if report.get("valid") is not True:
        return emit({"feasible": False, "reason": "invalid", "message": str(report.get("message"))[:400]})
    try:
        score = rational(str(report["score"]))
    except Exception:
        return emit({"feasible": False, "reason": "verifier_score"})
    if score is None:
        return emit({"feasible": False, "reason": "verifier_score"})
    return emit({"feasible": True, "objective": float(score), "score_exact": str(report["score"]),
                 "objective_direction": "minimize" if direction == "min" else "maximize",
                 "record": str(meta["record"]),
                 "beats_record": beats(score, record, direction, epsilon, mode),
                 "canonical_hash": report.get("canonical_hash")})


if __name__ == "__main__":
    sys.exit(main(sys.argv))
