"""Build this task's source from a clone of few-shots/few-shots.

    python3.12 prepare_source.py --repo <clone> --out <source>

Needs Python 3.11 or newer for tomllib. Downloads nothing: point --repo at a clone
you already have. One problem, p008, copied into three splits.

The plugin refuses to put one instance in two splits, and a Few Shots problem is a
single public instance that is itself the target, so there is nothing to hold out: the
feedback and final splits are the same problem under the ids p008-f and p008-t.
The final score answers "did it beat the record", not "does it generalise".

FEWSHOT.md and third-party shots/*/SHOT.md prose are left out on purpose: they are
written by other participants and must never be staged into a lease where an
autonomous Agent reads them. Only sanitized numeric record_chain.json, official
templates/SHOT.md, and a verifier-checked pure-JSON current_record/certificate.json
(when a merged shot beats baseline_score) are staged.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib

PROBLEM = "p008-aes-sbox-circuit"
SUFFIX = {"dev": "", "validation": "-f", "test": "-t"}


def board_record(repo, problem_id, direction, shipped):
    """Return (record, current_entry, records_list, board_updated_at)."""
    path = repo / "data" / "board.json"
    if not path.is_file():
        return shipped, None, [], None
    board = json.loads(path.read_text(encoding="utf-8"))
    for entry in board.get("problems", []):
        if entry.get("id") != problem_id:
            continue
        records = entry.get("records") or []
        current = entry.get("current") or {}
        score = current.get("score")
        if score is None:
            return shipped, None, records, board.get("updated_at")
        one, two = Fraction(str(score)), Fraction(shipped)
        if (one < two) if direction == "min" else (one > two):
            return str(score), current, records, board.get("updated_at")
        return shipped, None, records, board.get("updated_at")
    return shipped, None, [], board.get("updated_at")


def _validate_segment(value, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f"invalid {label}: empty")
    if "/" in value or "\\" in value or value in (".", "..") or "\x00" in value:
        raise ValueError(f"unsafe {label}: {value!r}")
    return value


def _find_shot_ref(entry, records):
    """Resolve (login, shot) from current entry or matching records entry."""
    login = entry.get("login")
    shot = entry.get("shot")
    if shot:
        return login, shot
    target_score = Fraction(str(entry["score"])) if entry.get("score") is not None else None
    target_pr = entry.get("pr")
    for rec in records:
        if not isinstance(rec, dict) or not rec.get("shot"):
            continue
        if target_pr is not None and rec.get("pr") != target_pr:
            continue
        if login and rec.get("login") and rec.get("login") != login:
            continue
        if target_score is not None and rec.get("score") is not None:
            if Fraction(str(rec["score"])) != target_score:
                continue
        return rec.get("login") or login, rec.get("shot")
    return login, None


def _parse_verifier_output(stdout):
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                return parsed
    raise RuntimeError("verifier emitted no JSON report")


def stage_verified_current_record(source, meta, record, entry, records):
    """Verify and re-serialize current_record/certificate.json when a shot is referenced."""
    if not entry:
        return None
    login, shot = _find_shot_ref(entry, records)
    if not shot:
        # Synthetic board.json without shot directory metadata: skip cleanly.
        return None
    login = _validate_segment(login, "login")
    shot = _validate_segment(shot, "shot")
    shots_root = source / "shots"
    if not shots_root.is_dir() or shots_root.is_symlink():
        raise RuntimeError(f"missing or symlink shots directory: {shots_root}")
    login_dir = shots_root / login
    shot_dir = login_dir / shot
    cert_path = shot_dir / "certificate.json"
    for p in (login_dir, shot_dir, cert_path):
        if p.is_symlink():
            raise RuntimeError(f"refusing symlink in shot path: {p}")
    if not cert_path.is_file():
        raise FileNotFoundError(f"referenced shot certificate not found: {cert_path}")
    if not cert_path.resolve().is_relative_to(shots_root.resolve()):
        raise RuntimeError(f"shot path escapes shots root: {cert_path}")

    cert_obj = json.loads(cert_path.read_text(encoding="utf-8"))
    pure_json = json.dumps(cert_obj, sort_keys=True, separators=(",", ":"))
    verifier = source / "verify" / "verify.py"
    timeout_s = int(meta["verifier_timeout_sec"])
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        (tmp_path / "certificate.json").write_text(pure_json, encoding="utf-8")
        done = subprocess.run(
            [sys.executable, str(verifier), str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    if done.returncode != 0:
        raise RuntimeError(
            f"current_record verifier failed (rc={done.returncode}): {done.stderr.strip()}"
        )
    parsed = _parse_verifier_output(done.stdout)
    if parsed.get("valid") is not True:
        raise RuntimeError(f"current_record certificate invalid: {parsed.get('message')}")
    verified_score = Fraction(str(parsed.get("score")))
    expected_score = Fraction(str(record))
    if verified_score != expected_score:
        raise RuntimeError(
            f"current_record score mismatch: verifier={verified_score} board={expected_score}"
        )
    return pure_json


def sanitized_record_chain(meta, record, records, board_at):
    """Build strictly numeric/timestamp-only record_chain.json without third-party prose."""
    clean_records = []
    for rec in records:
        if not isinstance(rec, dict) or rec.get("score") is None:
            continue
        item = {"score": str(Fraction(str(rec["score"])))}
        if rec.get("pr") is not None:
            item["pr"] = int(rec["pr"])
        if isinstance(rec.get("at"), str):
            item["at"] = rec["at"]
        clean_records.append(item)
    return {
        "id": meta["id"],
        "direction": meta["direction"],
        "shipped_baseline": str(meta["baseline_score"]),
        "current_record": str(record),
        "board_updated_at": board_at if isinstance(board_at, str) else None,
        "records": clean_records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path, help="clone of few-shots/few-shots")
    parser.add_argument("--out", required=True, type=Path, help="source directory to write")
    args = parser.parse_args()
    repo, out = args.repo.resolve(), args.out.resolve()
    source = repo / "problems" / PROBLEM
    meta = tomllib.load(open(source / "problem.toml", "rb"))
    record, entry, records, board_at = board_record(
        repo, meta["id"], meta["direction"], str(meta["baseline_score"])
    )
    verified_cert_json = stage_verified_current_record(source, meta, record, entry, records)
    chain_payload = sanitized_record_chain(meta, record, records, board_at)
    sanitized_source = (
        {
            "score": str(record),
            "pr": int(entry["pr"]) if entry.get("pr") is not None else None,
            "at": entry.get("at") if isinstance(entry.get("at"), str) else None,
        }
        if entry
        else {"from": "problem.toml baseline_score"}
    )
    template_shot = repo / "templates" / "SHOT.md"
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
        if template_shot.is_file() and not template_shot.is_symlink():
            (target / "templates").mkdir(exist_ok=True)
            shutil.copy2(template_shot, target / "templates/SHOT.md")
        if verified_cert_json is not None:
            (target / "current_record").mkdir(exist_ok=True)
            (target / "current_record/certificate.json").write_text(
                verified_cert_json + "\n", encoding="utf-8"
            )
        (target / "record_chain.json").write_text(
            json.dumps(chain_payload, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        (target / "record.json").write_text(json.dumps({
            "id": meta["id"], "slug": meta["slug"], "title_en": meta["title_en"],
            "direction": meta["direction"], "metric_en": meta["metric_en"],
            "record": record, "shipped_baseline": str(meta["baseline_score"]),
            "epsilon": str(meta["epsilon"]), "epsilon_mode": meta["epsilon_mode"],
            "verifier_timeout_sec": int(meta["verifier_timeout_sec"]),
            "max_certificate_bytes": int(meta["max_certificate_bytes"]),
            "record_source": sanitized_source,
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
        "Scoreboard updated_at: " + str(board_at) + "\n"
        "Splits: " + json.dumps(splits, sort_keys=True) + "\n"
        "References: " + json.dumps(references, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"problem": PROBLEM, "record": record, "splits": splits,
                      "current_record_staged": verified_cert_json is not None}))


if __name__ == "__main__":
    main()
