"""Score one Few Shots certificate with that problem's own official verifier.

argv: score.py <instance_dir> <output_file>

The instance directory is the Host's frozen copy of one problem:

    problem.toml          official metadata, read by the verifier itself
    verify/verify.py      the official verifier, unmodified
    baseline/certificate.json
    record.json           written by prepare_source.py: the record this is scored against
    known_shots.json      optional: merged shots and canonical hashes for dedup

The output file is the candidate's certificate.json. The verifier takes the
directory holding it, reads only `certificate.json` from there (refusing
symbolic links and anything that is not a regular file), and prints one JSON
line. Nothing else in that directory reaches it, so a candidate cannot change
how it is judged.

Scores are exact rationals and are reported as the problem's own value, with
``objective_direction`` saying which way it points. Verdict rules mirror
official Few Shots `scripts/fslib.py` (`judge`, `required_score`, `progress`,
and `canonical_hash` duplicate detection).
"""
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import subprocess
import sys

RATIONAL_RE = re.compile(r"(-?)(0|[1-9][0-9]*)(?:/([1-9][0-9]*)|\.([0-9]+))?")
MAX_RATIONAL_CHARS = 400
HASH_RE = re.compile(r"[0-9a-f]{64}")


def emit(payload):
    print(json.dumps(payload))
    return 0


def parse_rational(text):
    """Exact rational matching fslib.parse_rational (no NaN, Inf, exponents, underscores, whitespace)."""
    if not isinstance(text, str) or len(text) > MAX_RATIONAL_CHARS:
        raise ValueError("invalid rational")
    m = RATIONAL_RE.fullmatch(text)
    if not m:
        raise ValueError("invalid rational")
    sign, whole, den, frac = m.groups()
    if den is not None:
        value = Fraction(int(whole), int(den))
    elif frac is not None:
        value = Fraction(int(whole + frac), 10 ** len(frac))
    else:
        value = Fraction(int(whole))
    return -value if sign else value


def fmt_rational(value):
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def better(direction, a, b):
    return a > b if direction == "max" else a < b


def at_least(direction, a, b):
    return a >= b if direction == "max" else a <= b


def required_score(record, direction, epsilon, mode):
    step = epsilon if mode == "absolute" else abs(record) * epsilon
    return record + step if direction == "max" else record - step


def judge(direction, baseline, record, epsilon, mode, score):
    if not at_least(direction, score, baseline):
        return "below_baseline"
    if not better(direction, score, record):
        return "not_record"
    if not at_least(direction, score, required_score(record, direction, epsilon, mode)):
        return "below_epsilon"
    return "breakthrough"


def compute_progress(baseline, score, direction, progress_transform):
    if progress_transform == "linear":
        return fmt_rational(score - baseline if direction == "max" else baseline - score)
    if progress_transform == "log2":
        if score <= 0 or baseline <= 0:
            return None
        num, den = (score, baseline) if direction == "max" else (baseline, score)
        return f"{(math.log2(num.numerator) - math.log2(num.denominator)) - (math.log2(den.numerator) - math.log2(den.denominator)):.6f}"
    return None


def main(argv):
    if len(argv) != 3:
        return emit({"feasible": False, "reason": "usage: score.py <instance_dir> <output_file>"})
    instance, output = Path(argv[1]), Path(argv[2])
    try:
        meta = json.loads((instance / "record.json").read_text(encoding="utf-8"))
        record = parse_rational(str(meta["record"]))
        shipped_baseline = parse_rational(str(meta.get("shipped_baseline", meta["record"])))
        direction = meta["direction"]
        if direction not in ("min", "max"):
            raise ValueError("invalid direction")
        epsilon = parse_rational(str(meta["epsilon"]))
        mode = meta.get("epsilon_mode", "absolute")
        progress_transform = meta.get("progress_transform", "linear")
        timeout = int(meta["verifier_timeout_sec"])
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
        score = parse_rational(str(report["score"]))
    except Exception:
        return emit({"feasible": False, "reason": "verifier_score"})

    raw_hash = report.get("canonical_hash")
    if raw_hash is not None:
        if not isinstance(raw_hash, str) or not HASH_RE.fullmatch(raw_hash):
            return emit({"feasible": False, "reason": "verifier_canonical_hash"})
    canonical_hash = raw_hash

    merged_shots = []
    known_shots_path = instance / "known_shots.json"
    if known_shots_path.is_file():
        try:
            known_shots = json.loads(known_shots_path.read_text(encoding="utf-8"))
            if isinstance(known_shots, dict) and isinstance(known_shots.get("merged_shots"), list):
                merged_shots = known_shots["merged_shots"]
        except Exception as error:
            return emit({"feasible": False, "reason": "known_shots unreadable: " + type(error).__name__})

    duplicate_of = next(
        (
            e["ref"]
            for e in merged_shots
            if isinstance(e, dict)
            and canonical_hash is not None
            and e.get("canonical_hash") == canonical_hash
            and isinstance(e.get("ref"), str)
        ),
        None,
    )
    is_duplicate = duplicate_of is not None
    fewshots_status = (
        "duplicate"
        if is_duplicate
        else judge(direction, shipped_baseline, record, epsilon, mode, score)
    )
    beats_baseline = at_least(direction, score, shipped_baseline)
    beats_record = (not is_duplicate) and (fewshots_status == "breakthrough")
    req = required_score(record, direction, epsilon, mode)
    prog = compute_progress(shipped_baseline, score, direction, progress_transform)

    payload = {
        "feasible": True,
        "objective": float(score),
        "score_exact": fmt_rational(score),
        "objective_direction": "minimize" if direction == "min" else "maximize",
        "record": fmt_rational(record),
        "shipped_baseline": fmt_rational(shipped_baseline),
        "required_score": fmt_rational(req),
        "progress": prog,
        "canonical_hash": canonical_hash,
        "is_duplicate": is_duplicate,
        "duplicate_of": duplicate_of,
        "fewshots_status": fewshots_status,
        "beats_baseline": beats_baseline,
        "beats_record": beats_record,
    }
    if meta.get("id") == "p006" and score > 0:
        payload["merit_factor"] = round(10000.0 / (2.0 * float(score)), 6)
    return emit(payload)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
