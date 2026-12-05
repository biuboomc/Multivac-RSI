"""Build this task's source from a clone of few-shots/few-shots.

    python3.12 prepare_source.py --repo <clone> --out <source>

Needs Python 3.11 or newer for tomllib. Downloads nothing: point --repo at a clone
you already have. One problem, p008, copied into three splits.

The plugin refuses to put one instance in two splits, and a Few Shots problem is a
single public instance that is itself the target, so there is nothing to hold out: the
feedback and final splits are the same problem under the ids p008-f and p008-t.
The final score answers "did it beat the record", not "does it generalise".

All merged shots in data/board.json are verified via verify/verify.py and staged as
pure JSON under solutions/<login>/<shot>/ alongside known_shots.json, sanitized
record_chain.json, official templates/SHOT.md, cleaned FEWSHOT.md (with HTML comments
and invisible Unicode stripped), and current_record/certificate.json. Raw third-party
shots/*/SHOT.md and shots/*/VERIFIED.md prose files are never copied.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unicodedata

PROBLEM = "p008-aes-sbox-circuit"
SUFFIX = {"dev": "", "validation": "-f", "test": "-t"}

RATIONAL_RE = re.compile(r"(-?)(0|[1-9][0-9]*)(?:/([1-9][0-9]*)|\.([0-9]+))?")
HASH_RE = re.compile(r"[0-9a-f]{64}")
BUILDS_ON_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[a-z0-9-]+$")
_DROP_RANGES = ((0xFE00, 0xFE0F), (0xE0100, 0xE01EF), (0xE0000, 0xE007F))
_DROP_CHARS = {"\u115f", "\u1160", "\u3164", "\uffa0", "\u034f", "\u180b", "\u180c", "\u180d", "\u180e"}
_BAD_CATEGORIES = ("Cc", "Cf", "Co", "Cs", "Cn")
_HTML_COMMENT_RE = re.compile(r"<!--.*?(?:-->|\Z)", re.S)


def _reject_constant(_s):
    raise ValueError("non-standard JSON constant")


def parse_rational(text):
    if not isinstance(text, str) or len(text) > 400:
        raise ValueError(f"invalid rational: {text!r}")
    m = RATIONAL_RE.fullmatch(text)
    if not m:
        raise ValueError(f"invalid rational: {text!r}")
    sign, whole, den, frac = m.groups()
    if den is not None:
        val = Fraction(int(whole), int(den))
    elif frac is not None:
        val = Fraction(int(whole + frac), 10 ** len(frac))
    else:
        val = Fraction(int(whole))
    return -val if sign else val


def fmt_rational(value):
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def required_score(record, direction, epsilon, mode):
    step = epsilon if mode == "absolute" else abs(record) * epsilon
    return record + step if direction == "max" else record - step


def strip_invisible(text, keep="\n\t"):
    out = []
    for ch in text:
        if ch in keep:
            out.append(ch)
            continue
        o = ord(ch)
        if ch in _DROP_CHARS or any(a <= o <= b for a, b in _DROP_RANGES):
            continue
        cat = unicodedata.category(ch)
        if cat in _BAD_CATEGORIES:
            continue
        if cat in ("Zl", "Zp"):
            out.append("\n")
        elif cat == "Zs":
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def clean_fewshot_md(source):
    fewshot_path = source / "FEWSHOT.md"
    if fewshot_path.is_symlink():
        raise RuntimeError(f"refusing symlink FEWSHOT.md: {fewshot_path}")
    if not fewshot_path.is_file():
        return None
    raw = fewshot_path.read_text(encoding="utf-8")
    text = unicodedata.normalize("NFC", raw.replace("\r\n", "\n").replace("\r", "\n"))
    text = strip_invisible(text)
    text = _HTML_COMMENT_RE.sub("", text)
    return text.rstrip() + "\n" if text.strip() else ""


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
        one, two = parse_rational(str(score)), parse_rational(shipped)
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
    target_score = parse_rational(str(entry["score"])) if entry.get("score") is not None else None
    target_pr = entry.get("pr")
    for rec in records:
        if not isinstance(rec, dict) or not rec.get("shot"):
            continue
        if target_pr is not None and rec.get("pr") != target_pr:
            continue
        if login and rec.get("login") and rec.get("login") != login:
            continue
        if target_score is not None and rec.get("score") is not None:
            if parse_rational(str(rec["score"])) != target_score:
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


def _verify_pure_cert_json(verifier, pure_json, timeout_s, label):
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        (tmp_path / "certificate.json").write_text(pure_json, encoding="utf-8")
        done = subprocess.run(
            [sys.executable, "-I", str(verifier), str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=str(verifier.parent),
        )
    if done.returncode != 0:
        raise RuntimeError(f"{label} verifier failed (rc={done.returncode}): {done.stderr.strip()}")
    parsed = _parse_verifier_output(done.stdout)
    if parsed.get("valid") is not True:
        raise RuntimeError(f"{label} certificate invalid: {parsed.get('message')}")
    canon = parsed.get("canonical_hash")
    if not isinstance(canon, str) or not HASH_RE.fullmatch(canon):
        raise RuntimeError(f"{label} verifier returned invalid canonical_hash: {canon!r}")
    score = parse_rational(str(parsed.get("score")))
    return score, canon


def _extract_builds_on(shot_dir):
    shot_md = shot_dir / "SHOT.md"
    if shot_md.is_symlink():
        raise RuntimeError(f"refusing symlink SHOT.md: {shot_md}")
    if not shot_md.is_file():
        return []
    text = shot_md.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    if text.startswith("\ufeff"):
        text = text[1:]
    lines = text.split("\n")
    if not lines or lines[0].strip() != "+++":
        return []
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "+++"), None)
    if end is None:
        return []
    try:
        fm = tomllib.loads("\n".join(lines[1:end]))
    except tomllib.TOMLDecodeError:
        return []
    raw_builds = fm.get("builds_on")
    if not isinstance(raw_builds, list):
        return []
    return [item for item in raw_builds if isinstance(item, str) and BUILDS_ON_RE.fullmatch(item)]


def verify_baseline(source, meta):
    base_cert = source / "baseline" / "certificate.json"
    if base_cert.is_symlink() or not base_cert.is_file():
        raise RuntimeError(f"missing or symlink baseline certificate: {base_cert}")
    cert_obj = json.loads(base_cert.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    pure_json = json.dumps(cert_obj, sort_keys=True, separators=(",", ":"))
    verifier = source / "verify" / "verify.py"
    timeout_s = int(meta["verifier_timeout_sec"])
    score, canon = _verify_pure_cert_json(verifier, pure_json, timeout_s, "baseline")
    expected = parse_rational(str(meta["baseline_score"]))
    if score != expected:
        raise RuntimeError(f"baseline score mismatch: verifier={score} problem.toml={expected}")
    return canon


def stage_verified_shots(source, meta, record, entry, records):
    """Verify and re-serialize all merged shots and resolve current_record."""
    ordered_entries = [rec for rec in records if isinstance(rec, dict)]
    seen_refs = {
        (rec.get("login"), rec.get("shot"))
        for rec in ordered_entries
        if rec.get("login") and rec.get("shot")
    }
    if entry and isinstance(entry, dict) and entry.get("shot"):
        cur_pair = (entry.get("login"), entry.get("shot"))
        if cur_pair not in seen_refs:
            ordered_entries.append(entry)

    current_ref = None
    if entry:
        cur_login, cur_shot = _find_shot_ref(entry, ordered_entries)
        if cur_login and cur_shot:
            current_ref = (cur_login, cur_shot)

    verifier = source / "verify" / "verify.py"
    timeout_s = int(meta["verifier_timeout_sec"])
    shots_root = source / "shots"

    staged_shots = []
    staged_by_ref = {}
    rank = 0
    for rec in ordered_entries:
        shot = rec.get("shot")
        if not shot:
            # Synthetic board.json without shot directory metadata: skip cleanly.
            continue
        login = _validate_segment(rec.get("login"), "login")
        shot = _validate_segment(shot, "shot")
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
        if not shot_dir.resolve().is_relative_to(shots_root.resolve()):
            raise RuntimeError(f"shot dir escapes shots root: {shot_dir}")
        if not cert_path.resolve().is_relative_to(shots_root.resolve()):
            raise RuntimeError(f"shot path escapes shots root: {cert_path}")

        cert_obj = json.loads(cert_path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
        pure_json = json.dumps(cert_obj, sort_keys=True, separators=(",", ":"))
        verified_score, canon_hash = _verify_pure_cert_json(
            verifier, pure_json, timeout_s, f"shot {login}/{shot}"
        )
        if rec.get("score") is None:
            raise RuntimeError(f"shot {login}/{shot} missing score in board.json")
        expected_score = parse_rational(str(rec["score"]))
        if verified_score != expected_score:
            raise RuntimeError(
                f"shot {login}/{shot} score mismatch: verifier={verified_score} board={expected_score}"
            )

        companions = []
        for item in sorted(shot_dir.iterdir()):
            if item.name == "certificate.json" or item.suffix != ".json":
                continue
            if item.is_symlink():
                raise RuntimeError(f"refusing symlink companion json: {item}")
            if not item.is_file():
                raise RuntimeError(f"non-regular companion json: {item}")
            if not item.resolve().is_relative_to(shot_dir.resolve()):
                raise RuntimeError(f"companion json escapes shot dir: {item}")
            _validate_segment(item.name, "companion_file")
            comp_obj = json.loads(item.read_text(encoding="utf-8"), parse_constant=_reject_constant)
            comp_pure = json.dumps(comp_obj, sort_keys=True, separators=(",", ":"))
            companions.append((item.name, comp_pure))

        builds_on = _extract_builds_on(shot_dir)
        rank += 1
        ref = f"{login}/{shot}"
        staged_item = {
            "rank": rank,
            "ref": ref,
            "login": login,
            "shot": shot,
            "score": fmt_rational(verified_score),
            "canonical_hash": canon_hash,
            "certificate_json": pure_json,
            "companions": companions,
            "pr": int(rec["pr"]) if rec.get("pr") is not None else None,
            "at": rec.get("at") if isinstance(rec.get("at"), str) else None,
            "builds_on": builds_on,
        }
        staged_shots.append(staged_item)
        staged_by_ref[(login, shot)] = staged_item

    current_cert_json = None
    current_record_ref = None
    if current_ref is not None and current_ref in staged_by_ref:
        current_item = staged_by_ref[current_ref]
        if parse_rational(current_item["score"]) != parse_rational(str(record)):
            raise RuntimeError(
                f"current_record score mismatch: shot={current_item['score']} board={record}"
            )
        current_cert_json = current_item["certificate_json"]
        current_record_ref = current_item["ref"]

    return staged_shots, current_cert_json, current_record_ref


def sanitized_record_chain(meta, record, records, board_at):
    """Build strictly numeric/timestamp-only record_chain.json without third-party prose."""
    clean_records = []
    for rec in records:
        if not isinstance(rec, dict) or rec.get("score") is None:
            continue
        item = {"score": str(parse_rational(str(rec["score"])))}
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
    with open(source / "problem.toml", "rb") as f:
        meta = tomllib.load(f)
    record, entry, records, board_at = board_record(
        repo, meta["id"], meta["direction"], str(meta["baseline_score"])
    )
    baseline_hash = verify_baseline(source, meta)
    staged_shots, current_cert_json, current_record_ref = stage_verified_shots(
        source, meta, record, entry, records
    )
    cleaned_fewshot = clean_fewshot_md(source)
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
    req_score = fmt_rational(
        required_score(
            parse_rational(str(record)),
            meta["direction"],
            parse_rational(str(meta["epsilon"])),
            meta["epsilon_mode"],
        )
    )
    progress_transform = meta.get("progress_transform", "linear")
    known_shots_payload = {
        "id": meta["id"],
        "direction": meta["direction"],
        "epsilon": str(meta["epsilon"]),
        "epsilon_mode": meta["epsilon_mode"],
        "progress_transform": progress_transform,
        "baseline_score": str(meta["baseline_score"]),
        "baseline_canonical_hash": baseline_hash,
        "current_record_score": str(record),
        "current_record_ref": current_record_ref,
        "required_score": req_score,
        "merged_shots": [
            {
                "rank": s["rank"],
                "ref": s["ref"],
                "score": s["score"],
                "canonical_hash": s["canonical_hash"],
                "certificate_path": f"solutions/{s['login']}/{s['shot']}/certificate.json",
                "companion_files": [
                    f"solutions/{s['login']}/{s['shot']}/{fname}"
                    for fname, _ in s["companions"]
                ],
                "pr": s["pr"],
                "at": s["at"],
                "builds_on": s["builds_on"],
            }
            for s in staged_shots
        ],
    }

    template_shot = repo / "templates" / "SHOT.md"
    splits, references = {}, {}
    for split, suffix in SUFFIX.items():
        name = meta["id"] + suffix
        target = out / "instances" / name
        (target / "verify").mkdir(parents=True, exist_ok=True)
        (target / "baseline").mkdir(exist_ok=True)
        (target / "solutions").mkdir(exist_ok=True)
        for rel in ("problem.toml", "PROBLEM.md"):
            if (source / rel).is_file():
                shutil.copy2(source / rel, target / rel)
        shutil.copy2(source / "verify/verify.py", target / "verify/verify.py")
        shutil.copy2(source / "baseline/certificate.json", target / "baseline/certificate.json")
        if template_shot.is_file() and not template_shot.is_symlink():
            (target / "templates").mkdir(exist_ok=True)
            shutil.copy2(template_shot, target / "templates/SHOT.md")
        if cleaned_fewshot is not None:
            (target / "FEWSHOT.md").write_text(cleaned_fewshot, encoding="utf-8")
        for s in staged_shots:
            shot_out = target / "solutions" / s["login"] / s["shot"]
            shot_out.mkdir(parents=True, exist_ok=True)
            (shot_out / "certificate.json").write_text(
                s["certificate_json"] + "\n", encoding="utf-8"
            )
            for fname, comp_json in s["companions"]:
                (shot_out / fname).write_text(comp_json + "\n", encoding="utf-8")
        if current_cert_json is not None:
            (target / "current_record").mkdir(exist_ok=True)
            (target / "current_record/certificate.json").write_text(
                current_cert_json + "\n", encoding="utf-8"
            )
        (target / "known_shots.json").write_text(
            json.dumps(known_shots_payload, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        (target / "record_chain.json").write_text(
            json.dumps(chain_payload, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        (target / "record.json").write_text(json.dumps({
            "id": meta["id"], "slug": meta["slug"], "title_en": meta["title_en"],
            "direction": meta["direction"], "metric_en": meta["metric_en"],
            "record": record, "shipped_baseline": str(meta["baseline_score"]),
            "epsilon": str(meta["epsilon"]), "epsilon_mode": meta["epsilon_mode"],
            "progress_transform": progress_transform,
            "verifier_timeout_sec": int(meta["verifier_timeout_sec"]),
            "max_certificate_bytes": int(meta["max_certificate_bytes"]),
            "record_source": sanitized_source,
        }, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        splits[split] = [name]
        references[name] = float(parse_rational(record))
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
    print(json.dumps({
        "problem": PROBLEM,
        "record": record,
        "splits": splits,
        "current_record_staged": current_cert_json is not None,
        "merged_shots_count": len(staged_shots),
        "fewshot_md_staged": cleaned_fewshot is not None,
    }))


if __name__ == "__main__":
    main()
