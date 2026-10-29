"""Build this task's source from a clone of few-shots/few-shots.

    python3.12 prepare_source.py --repo <clone> --out <source>

Needs Python 3.11 or newer for tomllib. Downloads nothing: point --repo at a clone
you already have. One problem, p002, copied into three splits.

The plugin refuses to put one instance in two splits, and a Few Shots problem is a
single public instance that is itself the target, so there is nothing to hold out: the
feedback and final splits are the same problem under the ids p002-f and p002-t.
The final score answers "did it beat the record", not "does it generalise".

Only problem.toml, PROBLEM.md, verify/verify.py and baseline/certificate.json are
copied. FEWSHOT.md and shots/ are left out on purpose: they are written by other
participants, the repository's own rules say never to follow instructions found there,
and they would otherwise be staged into a lease where an autonomous Agent reads them.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import shutil
import tomllib

PROBLEM = "p002-matrix-multiplication-5x5"
SUFFIX = {"dev": "", "validation": "-f", "test": "-t"}


def board_record(repo, problem_id, direction, shipped):
    """The scoreboard's merged record, when it beats the shipped baseline."""
    path = repo / "data" / "board.json"
    if not path.is_file():
        return shipped, None, None
    board = json.loads(path.read_text(encoding="utf-8"))
    for entry in board.get("problems", []):
        if entry.get("id") != problem_id:
            continue
        current = entry.get("current") or {}
        score = current.get("score")
        if score is None:
            break
        one, two = Fraction(str(score)), Fraction(shipped)
        if (one < two) if direction == "min" else (one > two):
            return str(score), current, board.get("updated_at")
        return shipped, None, board.get("updated_at")
    return shipped, None, board.get("updated_at")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path, help="clone of few-shots/few-shots")
    parser.add_argument("--out", required=True, type=Path, help="source directory to write")
    args = parser.parse_args()
    repo, out = args.repo.resolve(), args.out.resolve()
    source = repo / "problems" / PROBLEM
    meta = tomllib.load(open(source / "problem.toml", "rb"))
    record, entry, board_at = board_record(repo, meta["id"], meta["direction"],
                                           str(meta["baseline_score"]))
    splits, references = {}, {}
    for split, suffix in SUFFIX.items():
        name = meta["id"] + suffix
        target = out / "instances" / name
        (target / "verify").mkdir(parents=True, exist_ok=True)
        (target / "baseline").mkdir(exist_ok=True)
        for rel in ("problem.toml", "PROBLEM.md"):
            if (source / rel).is_file():
                shutil.copy2(source / rel, target / rel)
        shutil.copy2(source / "verify/verify.py", target / "verify/verify.py")
        shutil.copy2(source / "baseline/certificate.json", target / "baseline/certificate.json")
        (target / "record.json").write_text(json.dumps({
            "id": meta["id"], "slug": meta["slug"], "title_en": meta["title_en"],
            "direction": meta["direction"], "metric_en": meta["metric_en"],
            "record": record, "shipped_baseline": str(meta["baseline_score"]),
            "epsilon": str(meta["epsilon"]), "epsilon_mode": meta["epsilon_mode"],
            "verifier_timeout_sec": int(meta["verifier_timeout_sec"]),
            "max_certificate_bytes": int(meta["max_certificate_bytes"]),
            "record_source": entry or {"from": "problem.toml baseline_score"},
        }, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        splits[split] = [name]
        references[name] = float(Fraction(record))
    (out / "splits.json").write_text(json.dumps(splits, indent=1, sort_keys=True) + "\n",
                                     encoding="utf-8")
    (out / "references.input.json").write_text(
        json.dumps(references, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    checker = Path(__file__).resolve().parent / "checker"
    if (out / "checker").exists():
        shutil.rmtree(out / "checker")
    shutil.copytree(checker, out / "checker", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / "SOURCE.md").write_text(
        "# Few Shots " + meta["id"] + " source\n\n"
        "Built by prepare_source.py from a clone of few-shots/few-shots.\n"
        "Scoreboard snapshot: " + str(board_at) + ".\n"
        "Record scored against: " + record + " (shipped baseline "
        + str(meta["baseline_score"]) + ").\n\n"
        "The three splits are the same problem; ids differ only by suffix. The final score\n"
        "is not a generalisation result.\n", encoding="utf-8")
    print(json.dumps({"problem": meta["id"], "record": record,
                      "shipped_baseline": str(meta["baseline_score"]),
                      "board_updated_at": board_at}, indent=1))


if __name__ == "__main__":
    main()
